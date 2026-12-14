import io
import json
import os
import sys

import numpy as np
from PIL import Image
import requests
from numpy import asarray

from rostros import leer_imagen, recortar_rostro, listar, EXT_IMAGENES


listaPersonas = ['Alessandro', 'Marely', 'Mauricio', 'Miranda', 'Roberto']

SERVER_URL = 'http://localhost:8501/v1/models/faces-model:predict'

score = 0


def preparar(ruta):
  # recorta la cara (como AlmacenarRostros.py) y la deja en 150x150 gris
  rostro = recortar_rostro(leer_imagen(ruta))
  if rostro is None:
    return None
  img = Image.fromarray(rostro)
  img = img.resize((150,150))
  img_array = asarray(img) / 255.0
  return img_array.reshape(150, 150, 1)


def main():
  # Foto a probar: deja UNA linea sin comentar (quita el # de la que quieras)
  ruta = 'dataset-face-lab/Alessandro/rostro_0.jpg'
  #ruta = 'dataset-face-lab/Marely/rostro_0.jpg'
  #ruta = 'dataset-face-lab/Mauricio/rostro_0.jpg'
  #ruta = 'dataset-face-lab/Miranda/rostro_0.jpg'
  #ruta = 'dataset-face-lab/Roberto/rostro_100.jpg'
  #ruta = os.path.expanduser('~/Descargas/fotos')        # carpeta completa

  # tambien se puede pasar en la terminal: python prueba.py <foto o carpeta>
  if len(sys.argv) > 1:
    ruta = sys.argv[1]
  if not os.path.exists(ruta):
    print(f'No existe: {ruta}')
    print('Crea la carpeta, pon ahi las fotos y vuelve a correr:  python prueba.py <carpeta o foto>')
    sys.exit(1)
  fotos = listar(ruta, EXT_IMAGENES) if os.path.isdir(ruta) else [ruta]
  if not fotos:
    print(f'No hay fotos (.jpg, .jpeg, .png, .webp) en {ruta}')
    sys.exit(1)

  for foto in fotos:
    img_array = preparar(foto)
    if img_array is None:
      print(f'{foto}: no se detecto ninguna cara')
      continue

    img = np.expand_dims(img_array, 0).tolist()
    predict_request = json.dumps({'instances': img })

    # Send few actual requests and report average latency.
    total_time = 0
    num_requests = 1
    index = 0
    for _ in range(num_requests):
      response = requests.post(SERVER_URL, data=predict_request)
      response.raise_for_status()
      total_time += response.elapsed.total_seconds()
      prediction = response.json()['predictions']
      index = int(np.argmax(prediction[0]))
      score = float(prediction[0][index])

      print(foto)
      print(response.json())
      print(f"Esta persona es {listaPersonas[index]} ({100 * score:.2f}%), latencia {total_time * 1000:.0f} ms\n")


if __name__ == '__main__':
  main()
