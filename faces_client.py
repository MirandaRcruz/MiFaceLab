import json
import sys
import numpy as np
import requests

from rostros import leer_imagen, recortar_rostro

# Uso: python faces_client.py foto.jpg [URL]
#   sin URL usa el servidor local; para Render:
#   python faces_client.py foto.jpg https://mifacelab.onrender.com/v1/models/faces-model:predict
SERVER_URL = 'http://localhost:8501/v1/models/faces-model:predict'
classes_labels = ['Alessandro', 'Marely', 'Mauricio', 'Miranda', 'Roberto']

def main():
    img_path = sys.argv[1] if len(sys.argv) > 1 else 'dataset-face-lab/Miranda/rostro_0.jpg'
    url = sys.argv[2] if len(sys.argv) > 2 else SERVER_URL

    rostro = recortar_rostro(leer_imagen(img_path))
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
