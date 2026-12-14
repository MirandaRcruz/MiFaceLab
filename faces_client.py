import base64
import io
import json
import sys
import numpy as np
from PIL import Image, ImageOps
import requests

# Uso: python faces_client.py foto.jpg [URL]
#   sin URL usa el servidor local; para Render:
#   python faces_client.py foto.jpg https://mifacelab.onrender.com/v1/models/faces-model:predict
SERVER_URL = 'http://localhost:8501/v1/models/faces-model:predict'
classes_labels = ['Miranda', 'Alessandro', 'Marely', 'Mauricio', 'Roberto']


def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'dataset-face-lab/Miranda/rostro_0.jpg'
    url = sys.argv[2] if len(sys.argv) > 2 else SERVER_URL

    # Se manda la foto completa (bien orientada, max 1024 px); el servidor
    # detecta y recorta la cara igual que AlmacenarRostros.py.
    img = ImageOps.exif_transpose(Image.open(img_path)).convert('RGB')
    img.thumbnail((1024, 1024))
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=90)
    predict_request = json.dumps({'image_b64': base64.b64encode(buf.getvalue()).decode()})

    response = requests.post(url, data=predict_request, timeout=120)
    if response.status_code == 422:
        print('No se detecto ninguna cara en la foto. Usa una foto de frente y con buena luz.')
        sys.exit(1)
    response.raise_for_status()
    prediction = response.json()['predictions']

    print(prediction[0])
    print(classes_labels)
    idx = np.argmax(prediction[0])
    print(idx)
    print('The predicted class is', classes_labels[idx], f'({prediction[0][idx] * 100:.2f}%)')


if __name__ == '__main__':
    main()
