import os
import cv2
import pytesseract

def preprocessing_image(image_path: str):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Binarização com Otsu + Inversão
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remoção de ruído (opcional)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Inverter novamente para preto no branco
    inverted = cv2.bitwise_not(cleaned)

    # Salvar imagem processada (para inspeção)
    cv2.imwrite("./data/processed.jpg", inverted)

    return inverted

if __name__ == "__main__":
    processed_image = preprocessing_image(image_path="./data/captcha.png")
    
    # Configuração do Tesseract: psm 8 = uma única palavra
    text = pytesseract.image_to_string(processed_image, config='--psm 8')
    
    print("Texto reconhecido:", text.strip())
