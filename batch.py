import zipfile
import os
from PIL import Image

def extract_images_from_docx(docx_path, output_dir):
    """从 docx 文件中提取所有图片，按顺序保存"""
    with zipfile.ZipFile(docx_path, 'r') as z:
        media_files = sorted([f for f in z.namelist() if f.startswith('word/media/')])
        image_paths = []
        for i, media_file in enumerate(media_files):
            ext = os.path.splitext(media_file)[1].lower()
            if ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']:
                image_path = os.path.join(output_dir, f"img_{i}{ext}")
                with open(image_path, 'wb') as f:
                    f.write(z.read(media_file))
                image_paths.append(image_path)
        return image_paths

def batch_recognize(file_path, recognizer, output_txt):
    """
    批量识别 Word 文档中的验证码图片
    仅支持 .docx 格式
    """
    temp_dir = "temp_images"
    os.makedirs(temp_dir, exist_ok=True)
    image_paths = []
    try:
        if not file_path.endswith('.docx'):
            raise ValueError("不支持的文件类型，请上传 .docx 文件")

        image_paths = extract_images_from_docx(file_path, temp_dir)

        if not image_paths:
            raise ValueError("文档中未提取到任何图片")

        results = []
        for img_path in image_paths:
            img = Image.open(img_path)
            result = recognizer.rec_image(img)
            results.append(result)

        with open(output_txt, 'w', encoding='utf-8') as f:
            for res in results:
                f.write(res + '\n')
        return results
    finally:
        for img in image_paths:
            try:
                os.remove(img)
            except OSError:
                pass
        try:
            os.rmdir(temp_dir)
        except OSError:
            pass