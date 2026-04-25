import os
import json
import numpy as np
from PIL import Image
import tensorflow.compat.v1 as tf

tf.disable_v2_behavior()

from cnnlib.network import CNN
from collections import defaultdict

def load_config():
    with open("conf/sample_config.json", "r") as f:
        return json.load(f)

def get_label_from_filename(filename):
    return filename.split('_')[0]

def analyze(model_dir="model/best_model.ckpt", test_dir="sample/test_new"):
    conf = load_config()
    image_height = conf["image_height"]
    image_width = conf["image_width"]
    max_captcha = conf["max_captcha"]
    char_set = conf["char_set"]
    char_set_len = len(char_set)

    img_files = [f for f in os.listdir(test_dir) if f.endswith('.png')]
    total = len(img_files)
    if total == 0:
        print("测试目录无图片，请先运行 generate_test_set.py")
        return

    print(f"找到 {total} 张测试图片")
    cnn = CNN(image_height, image_width, max_captcha, char_set, model_dir)
    X = cnn.X
    keep_prob = cnn.keep_prob
    y_predict = cnn.model()
    predict = tf.argmax(tf.reshape(y_predict, [-1, max_captcha, char_set_len]), 2)

    saver = tf.train.Saver()
    confusion = defaultdict(int)
    wrong_cases = []

    # 累计统计
    correct_chars = 0
    correct_images = 0
    processed = 0
    thresholds = [500, 1000, 1500, 2000]

    with tf.Session() as sess:
        saver.restore(sess, model_dir)
        print("模型加载成功")
        for idx, filename in enumerate(img_files):
            label_raw = get_label_from_filename(filename)
            label = label_raw.lower()
            img_path = os.path.join(test_dir, filename)
            img = Image.open(img_path).convert('L')
            img = img.resize((image_width, image_height), Image.LANCZOS)
            img_array = np.array(img).flatten() / 255.0
            pred_idx = sess.run(predict, feed_dict={X: [img_array], keep_prob: 1.0})[0]
            pred_raw = ''.join([char_set[i] for i in pred_idx])
            pred = pred_raw.lower()

            # 更新累计统计
            processed += 1
            img_correct = True
            for i in range(max_captcha):
                if label[i] == pred[i]:
                    correct_chars += 1
                else:
                    img_correct = False
            if img_correct:
                correct_images += 1

            # 记录错误信息（可选）
            if label != pred:
                wrong_cases.append((filename, label, pred))
                for i in range(max_captcha):
                    if label[i] != pred[i]:
                        confusion[(label[i], pred[i])] += 1

            # 检查是否需要输出当前准确率
            if processed in thresholds:
                char_acc = correct_chars / (processed * max_captcha) * 100
                img_acc = correct_images / processed * 100
                print(f"前 {processed} 张图片: 字符准确率 = {char_acc:.2f}%, 图片准确率 = {img_acc:.2f}%")

            if (idx + 1) % 500 == 0:
                print(f"已处理 {idx + 1}/{total}")

    # 最后输出整体准确率（可选）
    if total > 0:
        final_char_acc = correct_chars / (total * max_captcha) * 100
        final_img_acc = correct_images / total * 100
        print(f"\n整体（共{total}张）: 字符准确率 = {final_char_acc:.2f}%, 图片准确率 = {final_img_acc:.2f}%")

if __name__ == "__main__":
    analyze()