from PIL import Image
from vietocr.tool.predictor import Predictor
from vietocr.tool.config import Cfg

# Load config model nhận dạng chữ
config = Cfg.load_config_from_name('vgg_transformer')
# Bật CPU để chạy cho an toàn, tránh bị treo máy do thiếu driver GPU
config['device'] = 'cpu' 

detector = Predictor(config)

# Mở ảnh cần nhận dạng (đọc file test.jpg cùng thư mục)

img = Image.open('image/Capture.jpg') 

text = detector.predict(img)
print("-----------------------------------")
print("KẾT QUẢ NHẬN DẠNG: ", text)
print("-----------------------------------")