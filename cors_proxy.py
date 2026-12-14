import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
import urllib.error
import urllib.parse
import urllib.request

import cv2
import numpy as np

haar_path = (
    os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
    if hasattr(cv2, 'data')
    else '/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'
)
face_cascade = cv2.CascadeClassifier(haar_path) if os.path.exists(haar_path) else None


def crop_face(inst):
    if face_cascade is None or face_cascade.empty():
        return inst
    arr = np.asarray(inst, dtype=np.float32)
    if arr.shape != (150, 150, 1):
        return inst
    gray = np.clip(arr[:, :, 0] * 255.0, 0, 255).astype(np.uint8)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(45, 45))
    if len(faces) == 0:
        return inst
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    # Si la cara ya ocupa casi toda la imagen (foto ya recortada, como las del
    # dataset), no se vuelve a recortar: un segundo recorte la deforma.
    if w >= 90:
        return inst
    roi = cv2.resize(gray[y:y + h, x:x + w], (150, 150), interpolation=cv2.INTER_LINEAR)
    return (roi.astype(np.float32) / 255.0).reshape(150, 150, 1).tolist()


def face_from_jpeg(b64):
    """Recibe la foto completa (JPEG en base64) y recorta la cara igual que
    AlmacenarRostros.py: deteccion en la foto en buena resolucion, recorte,
    150x150 y escala de grises. Devuelve None si no encuentra cara."""
    import base64
    data = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None or face_cascade is None or face_cascade.empty():
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    min_side = max(40, min(gray.shape) // 8)
    faces = ()
    for sf, mn in ((1.3, 5), (1.1, 4)):
        faces = face_cascade.detectMultiScale(gray, scaleFactor=sf, minNeighbors=mn, minSize=(min_side, min_side))
        if len(faces):
            break
    lado = min(gray.shape)
    if len(faces) == 0:
        if lado > 250:
            return None
        # Imagen chica sin cara detectable: se asume que ya es un recorte.
        faces = [(0, 0, gray.shape[1], gray.shape[0])]
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    if w >= 0.6 * lado:
        # La cara ya ocupa casi toda la imagen (foto ya recortada, como las
        # del dataset): se usa completa, recortarla otra vez la deforma.
        x, y, w, h = 0, 0, gray.shape[1], gray.shape[0]
    rostro = cv2.resize(frame[y:y + h, x:x + w], (150, 150), interpolation=cv2.INTER_CUBIC)
    rostro = cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)
    return (rostro.astype(np.float32) / 255.0).reshape(150, 150, 1).tolist()


class ProxyHandler(BaseHTTPRequestHandler):
    target_base = 'http://127.0.0.1:8599'
    web_dir = '/app/web'

    def _cors(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def _forward(self, method):
        length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(length) if length > 0 else None
        if method == 'POST' and body and self.path.endswith(':predict'):
            try:
                payload = json.loads(body.decode('utf-8'))
                if 'image_b64' in payload:
                    inst = face_from_jpeg(payload['image_b64'])
                    if inst is None:
                        msg = json.dumps({'error': 'No se detecto ninguna cara en la foto'}).encode('utf-8')
                        self.send_response(422)
                        self._cors()
                        self.send_header('Content-Type', 'application/json')
                        self.end_headers()
                        self.wfile.write(msg)
                        return
                    body = json.dumps({'instances': [inst]}).encode('utf-8')
                elif 'instances' in payload:
                    payload['instances'] = [crop_face(i) for i in payload['instances']]
                    body = json.dumps(payload).encode('utf-8')
            except Exception:
                pass
        req = urllib.request.Request(
            self.target_base + self.path,
            data=body,
            method=method,
            headers={'Content-Type': self.headers.get('Content-Type', 'application/json')},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
                self.send_response(resp.status)
                self._cors()
                self.send_header('Content-Type', resp.headers.get('Content-Type', 'application/json'))
                self.end_headers()
                self.wfile.write(data)
        except urllib.error.HTTPError as e:
            self.send_response(e.code)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(e.read())
        except Exception as e:
            self.send_response(502)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(f'{{"error": "{e}"}}'.encode('utf-8'))

    def _serve_file(self, head_only=False):
        rel = urllib.parse.unquote(self.path.split('?', 1)[0]).lstrip('/') or 'index.html'
        full = os.path.abspath(os.path.join(self.web_dir, rel))
        if not full.startswith(os.path.abspath(self.web_dir)) or not os.path.isfile(full):
            full = os.path.join(self.web_dir, 'index.html')
        mime, _ = mimetypes.guess_type(full)
        with open(full, 'rb') as f:
            data = f.read()
        self.send_response(200)
        self._cors()
        self.send_header('Content-Type', mime or 'application/octet-stream')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        if not head_only:
            self.wfile.write(data)

    def do_HEAD(self):
        if self.path.startswith('/v1/'):
            self.send_response(200)
            self._cors()
            self.end_headers()
        else:
            self._serve_file(head_only=True)

    def do_GET(self):
        if self.path.startswith('/v1/'):
            self._forward('GET')
        else:
            self._serve_file(head_only=False)

    def do_POST(self):
        self._forward('POST')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--target', default='http://127.0.0.1:8599')
    args = parser.parse_args()
    ProxyHandler.target_base = args.target.rstrip('/')
    ThreadingHTTPServer(('0.0.0.0', args.port), ProxyHandler).serve_forever()
