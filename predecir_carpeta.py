"""Reconoce a las personas de todas las fotos de una carpeta, en la terminal.

Uso:
    python predecir_carpeta.py /ruta/a/la/carpeta            (modelo local faces-model/1)
    python predecir_carpeta.py /ruta/a/la/carpeta URL        (TensorFlow Serving / Render)

Ejemplo con Render:
    python predecir_carpeta.py fotos https://mifacelab.onrender.com/v1/models/faces-model:predict

Recorta la cara de cada foto igual que AlmacenarRostros.py y muestra el
resultado de cada una. No abre ninguna ventana.
"""
import json
import os
import sys
import warnings
import logging

warnings.filterwarnings('ignore')
logging.disable(logging.WARNING)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import numpy as np

from rostros import EXT_IMAGENES, leer_imagen, listar, recortar_rostro

listaPersonas = ['Alessandro', 'Marely', 'Mauricio', 'Miranda', 'Roberto']


def predictor(url):
    if url:
        import requests

        def pred(x):
            r = requests.post(url, data=json.dumps({'instances': x.tolist()}), timeout=120)
            r.raise_for_status()
            return np.array(r.json()['predictions'])
        return pred, url
    import tensorflow as tf
    modelo = tf.keras.models.load_model('faces-model/1/')
    return (lambda x: modelo.predict(x, verbose=0)), 'modelo local faces-model/1/'


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    carpeta = sys.argv[1]
    url = sys.argv[2] if len(sys.argv) > 2 else None
    if not os.path.isdir(carpeta):
        print(f'No existe la carpeta: {carpeta}')
        sys.exit(1)

    fotos = listar(carpeta, EXT_IMAGENES)
    if not fotos:
        print(f'No hay fotos en {carpeta}')
        sys.exit(1)

    pred, origen = predictor(url)
    print(f'Usando: {origen}')
    print(f'{len(fotos)} fotos en {carpeta}\n')

    conteo = {p: 0 for p in listaPersonas}
    sin_cara = 0
    ancho = min(45, max(len(os.path.relpath(f, carpeta)) for f in fotos))
    for ruta in fotos:
        nombre = os.path.relpath(ruta, carpeta)
        try:
            rostro = recortar_rostro(leer_imagen(ruta))
        except Exception as e:
            print(f'{nombre[:ancho]:<{ancho}}  no se pudo leer ({e})')
            continue
        if rostro is None:
            sin_cara += 1
            print(f'{nombre[:ancho]:<{ancho}}  sin cara detectada')
            continue
        x = (rostro.astype(np.float32) / 255.0).reshape(1, 150, 150, 1)
        p = pred(x)[0]
        idx = int(np.argmax(p))
        conteo[listaPersonas[idx]] += 1
        print(f'{nombre[:ancho]:<{ancho}}  {listaPersonas[idx]:<10} {p[idx] * 100:6.2f}%')

    print('\nResumen:')
    for persona, n in conteo.items():
        if n:
            print(f'  {persona:<10} {n}')
    if sin_cara:
        print(f'  sin cara   {sin_cara}')


if __name__ == '__main__':
    main()
