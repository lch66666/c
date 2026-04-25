# -*- coding: utf-8 -*-
import os
import json
import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from cnnlib.network import CNN

def recognize_one_image(image_path, model_dir="model_old", config_path="conf/sample_config.json"):
    """
    识别单张验证码图片
    :param image_path: 图片文件路径
    :param model_dir: 模型文件夹路径（包含 best_model.ckpt）
    :param config_path: 配置文件路径
    :return: 识别出的字符串
    """
    # 1. 加载配置文件
    with open(config_path, "r") as f:
        conf = json.load(f)

    image_height = conf["image_height"]
    image_width = conf["image_width"]
    max_captcha = conf["max_captcha"]
    char_set = conf["char_set"]          # 字符串形式，如 "0123456789..."
    char_set_len = len(char_set)

    # 2. 加载并预处理图片
    try:
        img = Image.open(image_path).convert('L')      # 转为灰度图
    except Exception as e:
        raise ValueError("图片打开失败: {}".format(e))

    # 确保尺寸一致（训练时使用 100x60）
    if img.size != (image_width, image_height):
        img = img.resize((image_width, image_height), Image.LANCZOS)

    # 转换为 numpy 数组，展平，归一化到 [0,1]
    img_array = np.array(img).flatten().astype(np.float32) / 255.0

    # 3. 构建网络（只需一次，用来获取输入占位符和预测张量）
    # 注意：CNN 类的 __init__ 需要图片尺寸、验证码长度、字符集和模型目录
    cnn = CNN(image_height, image_width, max_captcha, char_set, model_dir)
    X = cnn.X
    keep_prob = cnn.keep_prob
    y_predict = cnn.model()

    # 4. 加载最优模型并预测
    saver = tf.train.Saver()
    with tf.Session() as sess:
        model_path = os.path.join(model_dir, "best_model.ckpt")
        try:
            saver.restore(sess, model_path)
        except Exception as e:
            raise RuntimeError("加载模型失败，请确认 {} 存在且有效。错误: {}".format(model_path, e))

        # 预测：将图片 reshape 为 (1, 特征数)
        pred = tf.argmax(tf.reshape(y_predict, [-1, max_captcha, char_set_len]), 2)
        pred_idx = sess.run(pred, feed_dict={X: [img_array], keep_prob: 1.0})[0]

    # 5. 将索引转换为字符串
    result = ''.join([char_set[i] for i in pred_idx])
    return result


if __name__ == "__main__":
    # 使用示例
    # 请修改为你的测试图片路径
    test_image = "sample/local/test.png"

    if not os.path.exists(test_image):
        print("请将测试图片放在 {} 位置，或修改 test_image 变量".format(test_image))
    else:
        try:
            predict_text = recognize_one_image(test_image)
            print("识别结果:", predict_text)
        except Exception as e:
            print("识别出错:", e)