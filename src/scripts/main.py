from paddleocr import PaddleOCR
from PIL import Image

# Inicializa o OCR (use lang='en' pois seu CAPTCHA está em inglês)
ocr = PaddleOCR(use_textline_orientation=False, lang='en')  # lang='en' suficiente

# Caminho para a imagem do CAPTCHA
image_path = './data/processed_captcha.png'

# Executa o OCR
result = ocr.predict(image_path)

# Extrai o texto
for line in result:
    for box in line:
        print("Texto detectado:", box[1][0])
