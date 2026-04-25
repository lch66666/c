# -*- coding: UTF-8 -*-
"""
完整的 Flask 后端服务
功能：
1. 用户注册/登录/登出 (Flask-Login)
2. 单个验证码识别 (上传图片)
3. 批量识别 (上传 .docx 文档，提取图片按顺序识别)
4. 历史记录 (每个用户独立保存最近20条)
5. CORS 支持，便于前端跨域
"""
import json
import os
import time
from io import BytesIO
from datetime import datetime

from flask import Flask, request, jsonify, render_template, redirect, url_for, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_cors import CORS
from werkzeug.security import check_password_hash
from PIL import Image

# 引入自定义模块
from cnnlib.recognition_object import Recognizer
from user import User
from history import add_history, get_history
from batch import batch_recognize

from functools import wraps
from flask import abort

# TensorFlow 兼容模式
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

# 初始化 Flask 应用
app = Flask(__name__)
app.secret_key = 'your-secret-key-change-in-production'  # 生产环境请修改
CORS(app)  # 允许跨域

# Flask-Login 初始化
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login_page'  # 未登录时跳转的路由

# 加载配置文件
with open("conf/sample_config.json", "r") as f:
    sample_conf = json.load(f)

# 配置参数
image_height = sample_conf["image_height"]
image_width = sample_conf["image_width"]
max_captcha = sample_conf["max_captcha"]
api_image_dir = sample_conf["api_image_dir"]
model_save_dir = sample_conf["model_save_dir"]
image_suffix = sample_conf["image_suffix"]
use_labels_json_file = sample_conf['use_labels_json_file']

if use_labels_json_file:
    with open("tools/labels.json", "r") as f:
        char_set = f.read().strip()
else:
    char_set = sample_conf["char_set"]

# 确保保存图片的目录存在
os.makedirs(api_image_dir, exist_ok=True)

# 创建识别对象（加载最优模型）
# 注意：这里使用最佳模型路径 best_model.ckpt
best_model_path = os.path.join(model_save_dir, "best_model.ckpt")
if not os.path.exists(best_model_path + ".index"):
    # 如果没有最佳模型，则使用默认模型
    best_model_path = model_save_dir
    print("未找到 best_model.ckpt，将尝试加载默认模型")
R = Recognizer(image_height, image_width, max_captcha, char_set, best_model_path)


# ------------------- 用户认证相关 -------------------
@login_manager.user_loader
def load_user(user_id):
    return User.get(user_id)

def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_admin:
            abort(403)  # 禁止访问
        return f(*args, **kwargs)
    return decorated_function


@app.route('/admin/user/delete/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def admin_delete_user(user_id):
    if user_id == current_user.id:
        return jsonify({'success': False, 'message': '不能删除自己'})
    if User.delete(user_id):
        return jsonify({'success': True})
    return jsonify({'success': False, 'message': '删除失败'})

@app.route('/admin/user/reset_password/<int:user_id>', methods=['POST'])
@login_required
@admin_required
def admin_reset_password(user_id):
    data = request.get_json()
    new_password = data.get('new_password', '123456')
    User.reset_password(user_id, new_password)
    return jsonify({'success': True, 'message': f'密码已重置为 {new_password}'})

@app.route('/admin/user/history/<int:user_id>')
@login_required
@admin_required
def admin_user_history(user_id):
    """查看指定用户的历史记录"""
    from history import get_history
    records = get_history(user_id)
    return jsonify(records)

@app.route('/admin/users')
@login_required
@admin_required
def admin_users():
    users = User.get_all_users()
    return render_template('admin_users.html', users=users)

@app.route('/admin/stats')
@login_required
@admin_required
def admin_stats():
    """系统统计信息"""
    import sqlite3
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute('SELECT COUNT(*) FROM user')
    total_users = cursor.fetchone()[0]
    cursor.execute('SELECT COUNT(*) FROM history')
    total_recognitions = cursor.fetchone()[0]
    conn.close()
    return jsonify({'total_users': total_users, 'total_recognitions': total_recognitions})

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    """登录页面 (GET) 和登录处理 (POST)"""
    if request.method == 'GET':
        return render_template('login.html')
    # POST 处理 JSON 或表单数据
    if request.is_json:
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
    else:
        username = request.form.get('username')
        password = request.form.get('password')
    user = User.find_by_username(username)
    if user and check_password_hash(user.password_hash, password):
        login_user(user)
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'message': '用户名或密码错误'})


@app.route('/register', methods=['GET', 'POST'])
def register_page():
    """注册页面 (GET) 和注册处理 (POST)"""
    if request.method == 'GET':
        return render_template('register.html')
    if request.is_json:
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
    else:
        username = request.form.get('username')
        password = request.form.get('password')
    if User.create(username, password):
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'message': '用户名已存在'})


@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login_page'))


@app.route('/')
@login_required
def index():
    print("访问根路由，当前用户:", current_user.username)
    return render_template('index.html', username=current_user.username, is_admin=current_user.is_admin)


# ------------------- 单个识别 -------------------
@app.route('/single_recognize', methods=['POST'])
@login_required
def single_recognize():
    """单个验证码识别，接收图片文件，返回识别结果"""
    if 'image_file' not in request.files:
        return jsonify({'error': '没有上传图片'}), 400
    file = request.files['image_file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    try:
        img = Image.open(file.stream)
        # 识别
        result = R.rec_image(img)
        # 保存历史记录
        add_history(current_user.id, 'single', file.filename, result)
        # 可选：保存图片到 api_image_dir
        timestamp = str(int(time.time() * 1000))
        saved_name = f"{result}_{timestamp}.{image_suffix}"
        saved_path = os.path.join(api_image_dir, saved_name)
        img.save(saved_path)
        return jsonify({'result': result})
    except Exception as e:
        print("识别异常:", str(e))
        return jsonify({'error': '识别失败：' + str(e)}), 500


# ------------------- 批量识别 -------------------
@app.route('/batch_recognize', methods=['POST'])
@login_required
def batch_recognize_route():
    if 'docx_file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400
    file = request.files['docx_file']
    if file.filename == '':
        return jsonify({'error': '文件名为空'}), 400
    if not file.filename.endswith('.docx'):
        return jsonify({'error': '请上传 .docx 格式文件'}), 400

    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)
    timestamp = int(time.time())
    docx_path = os.path.join(temp_dir, f"batch_{current_user.id}_{timestamp}.docx")
    file.save(docx_path)

    try:
        output_txt = os.path.join(temp_dir, f"result_{current_user.id}_{timestamp}.txt")
        results = batch_recognize(docx_path, R, output_txt)
        from history import add_history
        add_history(current_user.id, 'batch', file.filename, f"批量识别{len(results)}张图片", result_file=output_txt)
        return jsonify({
            'results': results,
            'download_url': f'/download_result?file={output_txt}'
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': '批量识别失败：' + str(e)}), 500
    finally:
        if os.path.exists(docx_path):
            os.remove(docx_path)


@app.route('/download_result')
@login_required
def download_result():
    file_path = request.args.get('file')
    if not file_path:
        return "缺少文件参数", 400
    # 将反斜杠替换为正斜杠
    file_path = file_path.replace('\\', '/')
    # 规范化路径，防止目录遍历
    file_path = os.path.normpath(file_path).replace('\\', '/')
    if not file_path.startswith('temp/') or '..' in file_path:
        return "非法请求", 403
    full_path = os.path.join(os.getcwd(), file_path)
    if not os.path.exists(full_path):
        return "文件不存在", 404
    return send_file(full_path, as_attachment=True, download_name='识别结果.txt')


# ------------------- 历史记录 -------------------
@app.route('/history')
@login_required
def history():
    try:
        records = get_history(current_user.id)
        return jsonify(records)
    except Exception as e:
        print("历史记录加载错误:", str(e))
        return jsonify([])  # 出错时返回空数组

@app.route('/delete_history', methods=['POST'])
@login_required
def delete_history():
    data = request.get_json()
    history_id = data.get('history_id')
    if not history_id:
        return jsonify({'success': False, 'message': '缺少记录ID'}), 400
    from history import delete_history
    if delete_history(history_id, current_user.id):
        return jsonify({'success': True})
    else:
        return jsonify({'success': False, 'message': '删除失败，记录不存在或无权限'}), 404

@app.route('/clear_history', methods=['POST'])
@login_required
def clear_history():
    import sqlite3
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    cursor.execute('DELETE FROM history WHERE user_id = ?', (current_user.id,))
    conn.commit()
    affected = cursor.rowcount
    conn.close()
    return jsonify({'success': True, 'deleted': affected})

# ------------------- 清理临时文件（定期）-------------------
@app.before_request
def cleanup_temp_files():
    """每次请求前清理超过1小时的临时文件（简单实现）"""
    temp_dir = "temp"
    if not os.path.exists(temp_dir):
        return
    now = time.time()
    for filename in os.listdir(temp_dir):
        filepath = os.path.join(temp_dir, filename)
        if os.path.isfile(filepath):
            # 删除1小时前的文件
            if now - os.path.getmtime(filepath) > 3600:
                try:
                    os.remove(filepath)
                except:
                    pass

# ------------------- 启动服务 -------------------
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)   # 将 debug 改为 True