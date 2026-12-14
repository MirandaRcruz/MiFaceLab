"""Deteccion y recorte de caras compartido por los scripts de terminal.

Recorta igual que AlmacenarRostros.py: Haar cascade sobre la foto en buena
resolucion, recorte de la cara y 150x150. No abre ninguna ventana.
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageOps

EXT_IMAGENES = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
EXT_VIDEOS = ('.mp4', '.mov', '.avi', '.mkv', '.3gp', '.webm')

_caras = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
_ojos = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def leer_imagen(ruta):
    """Lee una foto respetando la orientacion EXIF del celular (BGR)."""
    rgb = np.array(ImageOps.exif_transpose(Image.open(ruta)).convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _rotar(img, angulo):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angulo, 1)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _tiene_ojo(rostro):
    g = cv2.cvtColor(cv2.resize(rostro, (150, 150)), cv2.COLOR_BGR2GRAY)[:85]
    return len(_ojos.detectMultiScale(g, 1.1, 5, minSize=(15, 15))) > 0


def recortar_rostro(frame, girar=False):
    """Devuelve la cara en 150x150 escala de grises (uint8) o None.

    - Si la imagen ya es solo una cara (como las del dataset) se usa completa.
    - Con girar=True prueba tambien la foto girada +-15 y +-30 grados
      (para armar el dataset con fotos de cabeza inclinada).
    """
    escala = 1024 / max(frame.shape[:2])
    if escala < 1:
        frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    lado = min(frame.shape[:2])
    grande = lado > 250
    min_lado = lado // 6 if grande else 40
    pasadas = ((1.3, 5), (1.1, 5)) if grande else ((1.3, 5), (1.1, 4))
    angulos = (0, 15, -15, 30, -30) if girar else (0,)
    for angulo in angulos:
        img = _rotar(frame, angulo) if angulo else frame
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for sf, mn in pasadas:
            caras = _caras.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(min_lado, min_lado))
            if not len(caras):
                continue
            x, y, w, h = max(caras, key=lambda b: b[2] * b[3])
            if lado <= 250 and w >= 0.6 * lado:
                # imagen chica que ya es solo una cara (como las del dataset)
                rostro = img
            else:
                rostro = img[y:y + h, x:x + w]
                # en fotos grandes se confirma con un ojo para no recortar
                # ropa, cabello u otros objetos que parecen cara
                if grande and not _tiene_ojo(rostro):
                    continue
            rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
            return cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)
    if lado <= 250:
        # imagen chica sin cara detectable: se asume que ya es un recorte
        return cv2.cvtColor(cv2.resize(frame, (150, 150), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    return None


def listar(carpeta, extensiones):
    return sorted(
        os.path.join(raiz, f)
        for raiz, _, archivos in os.walk(carpeta)
        for f in archivos
        if f.lower().endswith(extensiones)
    )
