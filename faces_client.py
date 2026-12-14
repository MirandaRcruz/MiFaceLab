import json
import sys
import cv2
import numpy as np
from PIL import Image, ImageOps
import requests

# Uso: python faces_client.py foto.jpg [URL]
#   sin URL usa el servidor local; para Render:
#   python faces_client.py foto.jpg https://mifacelab.onrender.com/v1/models/faces-model:predict
SERVER_URL = 'http://localhost:8501/v1/models/faces-model:predict'
classes_labels = ['Miranda', 'Alessandro', 'Marely', 'Mauricio', 'Roberto']

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def recortar_rostro(img_path):
    """Recorta la cara igual que AlmacenarRostros.py (deteccion en la foto en
    buena resolucion, recorte, 150x150, escala de grises). Si la foto ya es
    solo una cara (como las del dataset) se usa completa."""
    rgb = np.array(ImageOps.exif_transpose(Image.open(img_path)).convert('RGB'))
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    escala = 1024 / max(frame.shape[:2])
    if escala < 1:
        frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lado = min(gray.shape)
    min_side = max(40, lado // 8)
    faces = ()
    for sf, mn in ((1.3, 5), (1.1, 4)):
        faces = face_cascade.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(min_side, min_side))
        if len(faces):
            break
    if len(faces) == 0:
        if lado > 250:
            return None
        faces = [(0, 0, gray.shape[1], gray.shape[0])]
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    if w >= 0.6 * lado:
        x, y, w, h = 0, 0, gray.shape[1], gray.shape[0]
    rostro = cv2.resize(frame[y:y + h, x:x + w], (150, 150), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'dataset-face-lab/Miranda/rostro_0.jpg'
    url = sys.argv[2] if len(sys.argv) > 2 else SERVER_URL

    rostro = recortar_rostro(img_path)
    if rostro is None:
        print('No se detecto ninguna cara en la foto. Usa una foto de frente y con buena luz.')
        sys.exit(1)

    img_array = rostro.astype(np.float32) / 255.0
    img_input = img_array.reshape(1, 150, 150, 1).tolist()

    # Formato estandar de TensorFlow Serving: funciona con el contenedor del
    # profe (tensorflow/serving) y con el de este proyecto / Render.
    predict_request = json.dumps({'instances': img_input})

    response = requests.post(url, data=predict_request, timeout=120)
    response.raise_for_status()
    prediction = response.json()['predictions']

    print(prediction[0])
    print(classes_labels)
    idx = np.argmax(prediction[0])
    print(idx)
    print('The predicted class is', classes_labels[idx], f'({prediction[0][idx] * 100:.2f}%)')


if __name__ == '__main__':
    main()
