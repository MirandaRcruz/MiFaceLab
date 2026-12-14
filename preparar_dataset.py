"""Arma la carpeta del dataset de una persona a partir de fotos y/o videos.

Uso:
    python preparar_dataset.py /ruta/a/la/carpeta Nombre [cantidad]

- La carpeta puede tener fotos de celular (.jpg, .png...) y/o videos (.mp4,
  .mov...), tambien en subcarpetas.
- Recorta la cara de cada foto / cuadro de video y guarda hasta `cantidad`
  (500 por defecto) imagenes de 150x150 en dataset-face-lab/Nombre/.
- No abre ninguna ventana: todo en la terminal.
"""
import os
import sys

import cv2

from rostros import EXT_IMAGENES, EXT_VIDEOS, leer_imagen, listar, recortar_rostro


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    origen, nombre = sys.argv[1], sys.argv[2]
    cantidad = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    if not os.path.isdir(origen):
        print(f'No existe la carpeta: {origen}')
        sys.exit(1)

    destino = os.path.join(os.getcwd(), 'dataset-face-lab', nombre)
    if os.path.exists(destino) and os.listdir(destino):
        print(f'La carpeta {destino} ya tiene fotos; borrala o usa otro nombre.')
        sys.exit(1)

    fotos = listar(origen, EXT_IMAGENES)
    videos = listar(origen, EXT_VIDEOS)
    print(f'Encontre {len(fotos)} fotos y {len(videos)} videos en {origen}')

    rostros = []
    sin_cara = 0
    for i, ruta in enumerate(fotos, 1):
        try:
            r = recortar_rostro(leer_imagen(ruta), girar=True)
        except Exception as e:
            print(f'  no se pudo leer {os.path.basename(ruta)}: {e}')
            continue
        if r is None:
            sin_cara += 1
        else:
            rostros.append(r)
        if i % 50 == 0 or i == len(fotos):
            print(f'  fotos: {i}/{len(fotos)}  caras: {len(rostros)}')

    for ruta in videos:
        cap = cv2.VideoCapture(ruta)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        antes = len(rostros)
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            n += 1
            r = recortar_rostro(frame)
            if r is not None:
                rostros.append(r)
        cap.release()
        print(f'  video {os.path.basename(ruta)}: {n} cuadros, {len(rostros) - antes} caras')

    if not rostros:
        print('No encontre ninguna cara. Revisa que las fotos sean de frente y con buena luz.')
        sys.exit(1)

    # si hay mas caras de las necesarias, se toman repartidas en todo el material
    if len(rostros) > cantidad:
        paso = len(rostros) / cantidad
        rostros = [rostros[int(i * paso)] for i in range(cantidad)]

    os.makedirs(destino, exist_ok=True)
    for i, r in enumerate(rostros):
        cv2.imwrite(os.path.join(destino, f'rostro_{i}.jpg'), r)

    print(f'Listo: {len(rostros)} caras guardadas en {destino}')
    if sin_cara:
        print(f'({sin_cara} fotos sin cara detectada se omitieron)')
    if len(rostros) < cantidad:
        print(f'Aviso: faltan {cantidad - len(rostros)} para llegar a {cantidad}; agrega mas fotos o un video.')
    print(f"Recuerda agregar '{nombre}' a listaPersonas en Entrenamiento.py, predecir_carpeta.py,")
    print('PruebaModelo.py, faces_client.py y facelab_flutter/assets/json/index.json.')


if __name__ == '__main__':
    main()
