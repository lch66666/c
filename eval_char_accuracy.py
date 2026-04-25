# eval_char_accuracy.py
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

def evaluate_char_accuracy(model_dir="model/best_model.ckpt", test_dir="sample/test_new"):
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

    cnn = CNN(image_height, image_width, max_captcha, char_set, model_dir)
    X = cnn.X
    keep_prob = cnn.keep_prob
    y_predict = cnn.model()
    predict = tf.argmax(tf.reshape(y_predict, [-1, max_captcha, char_set_len]), 2)

    saver = tf.train.Saver()
    # 统计每个字符的正确次数和总出现次数（忽略大小写？这里区分大小写）
    correct_count = defaultdict(int)
    total_count = defaultdict(int)

    with tf.Session() as sess:
        saver.restore(sess, model_dir)
        print("模型加载成功")
        for idx, filename in enumerate(img_files):
            label_raw = get_label_from_filename(filename)
            # 如果希望忽略大小写，可加 .lower()，但这里区分大小写
            label = label_raw   # 保持原样
            img_path = os.path.join(test_dir, filename)
            img = Image.open(img_path).convert('L')
            img = img.resize((image_width, image_height), Image.LANCZOS)
            img_array = np.array(img).flatten() / 255.0
            pred_idx = sess.run(predict, feed_dict={X: [img_array], keep_prob: 1.0})[0]
            pred_raw = ''.join([char_set[i] for i in pred_idx])
            pred = pred_raw

            for i in range(max_captcha):
                true_char = label[i]
                pred_char = pred[i]
                total_count[true_char] += 1
                if true_char == pred_char:
                    correct_count[true_char] += 1

            if (idx+1) % 500 == 0:
                print(f"已处理 {idx+1}/{total}")

    # 计算每个字符的准确率
    char_accuracy = {}
    for ch in total_count.keys():
        acc = correct_count[ch] / total_count[ch]
        char_accuracy[ch] = acc

    # 输出统计结果
    print("\n字符准确率统计（区分大小写）：")
    sorted_acc = sorted(char_accuracy.items(), key=lambda x: x[1], reverse=True)
    for ch, acc in sorted_acc:
        print(f"'{ch}': {acc*100:.2f}% ({correct_count[ch]}/{total_count[ch]})")

    # 保存到JSON文件
    with open("char_accuracy.json", "w") as f:
        json.dump(char_accuracy, f, indent=2)
    print("准确率统计已保存到 char_accuracy.json")

if __name__ == "__main__":
    evaluate_char_accuracy()