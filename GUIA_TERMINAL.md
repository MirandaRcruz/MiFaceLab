# FaceLab desde la terminal

Clases (en este orden): 0 Miranda, 1 Alessandro, 2 Marely, 3 Mauricio, 4 Roberto.

Todos los comandos se corren desde la carpeta del proyecto:

```bash
cd ~/Documentos/Proyecto-FaceLab/MiFaceLab
```

## 0. Preparar el entorno (solo la primera vez)

TensorFlow 2.13 necesita Python 3.11.

```bash
sudo dnf install -y python3.11
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Activar el entorno (cada vez que abras una terminal nueva):

```bash
source .venv/bin/activate
```

Despues de activarlo, `python` ya es el Python 3.11 del proyecto.

## 1. Capturar 500 fotos de una persona con la camara

```bash
python AlmacenarRostros.py Nombre
```

Cuenta 5 segundos, abre la camara y guarda 500 caras de 150x150 en
`dataset-face-lab/Nombre/`. `Esc` para terminar antes. Si la carpeta ya existe
no captura nada (para no sobrescribir).

Si agregas una persona nueva, agregala tambien a `listaPersonas` en
`Entrenamiento.py`, `PruebaModelo.py`, `faces_client.py` y a
`facelab_flutter/assets/json/index.json`.

## 2. Entrenar el modelo

```bash
python Entrenamiento.py
```

Entrena 15 epocas (unos 2 minutos) y guarda el modelo en `faces-model/1/`.
Al final debe mostrar `val_accuracy` cercano a 0.99.

## 3. Probar en vivo con la camara

```bash
python PruebaModelo.py
```

Abre la camara y escribe el nombre sobre cada cara. `Esc` para salir.

## 4. Servir el modelo (TensorFlow Serving + pagina web)

```bash
docker build -t mifacelab:local .
docker run -d --name mifacelab -p 8501:8501 -p 8500:8500 mifacelab:local
```

Pagina web: http://localhost:8501 ·
Estado del modelo: `curl http://localhost:8501/v1/models/faces-model`

Prender / apagar despues:

```bash
docker start mifacelab
docker stop mifacelab
```

## 5. Reconocer una foto con el cliente

```bash
python faces_client.py ruta/a/foto.jpg
```

Contra el servidor publico en Render:

```bash
python faces_client.py ruta/a/foto.jpg https://mifacelab.onrender.com/v1/models/faces-model:predict
```

Acepta fotos completas de celular: el servidor detecta y recorta la cara.
Si no encuentra cara, lo dice.

## 6. Publicar cambios

```bash
git add -A
git commit -m "describe el cambio"
git push
```

GitHub Actions construye la imagen y la sube a Docker Hub
(`mirandarcruz/tensorflow-faces-model`). Luego en Render:
**Manual Deploy → Deploy latest reference**.
