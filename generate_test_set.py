# generate_test_set.py (带权重控制)
import os
import random
import uuid
import json
from captcha.image import ImageCaptcha
from PIL import Image

# 加载字符准确率统计（如果文件不存在，则使用均匀权重）
if os.path.exists("char_accuracy.json"):
    with open("char_accuracy.json", "r") as f:
        char_accuracy = json.load(f)
    print("已加载字符准确率统计")
else:
    print("未找到 char_accuracy.json，将使用均匀权重")
    char_accuracy = None

# 配置参数
with open("conf/captcha_config.json", "r") as f:
    conf = json.load(f)

full_characters = conf["characters"]
char_count = conf["char_count"]
width = conf["width"]
height = conf["height"]
output_dir = "sample/test_new"
os.makedirs(output_dir, exist_ok=True)

# 定义稀有字符集（需要降低占比的字符）
rare_chars = ['o','O','B','T','N','5','L','0','D','8','l','P','R','E','F','r','Y','J','i','V','v','Z','z']

# 构建普通字符列表（非稀有）
normal_chars = [c for c in full_characters if c not in rare_chars]

# 生成采样权重
def build_weights():
    weights = {}
    if char_accuracy is None:
        # 均匀权重
        for ch in full_characters:
            weights[ch] = 1.0
    else:
        # 使用准确率作为权重（准确率越高，权重越大）
        for ch in full_characters:
            acc = char_accuracy.get(ch, 0.5)  # 未出现过的字符默认0.5
            # 可以适当调整权重映射，例如平方放大差异
            weights[ch] = acc ** 8   # 准确率高的字符权重更高
    # 压低稀有字符的权重（额外乘系数0.01）
    for ch in rare_chars:
        weights[ch] *= 0.00
    return weights

weights = build_weights()

# 归一化权重，生成采样列表
chars = list(weights.keys())
probs = [weights[ch] for ch in chars]
total_prob = sum(probs)
probs = [p / total_prob for p in probs]

def generate_weighted_captcha(char_count):
    """按权重采样生成验证码字符串"""
    text = []
    for _ in range(char_count):
        ch = random.choices(chars, weights=probs, k=1)[0]
        text.append(ch)
    return ''.join(text)

# 生成图片
generator = ImageCaptcha(width=width, height=height)
total = 2000
for i in range(total):
    text = generate_weighted_captcha(char_count)
    img = generator.generate_image(text)
    img.save(os.path.join(output_dir, f"{text}_{uuid.uuid4().hex}.png"))
    if (i+1) % 500 == 0:
        print(f"已生成 {i+1} 张")

print("2000 张测试图片生成完毕，保存在 sample/test_new/")