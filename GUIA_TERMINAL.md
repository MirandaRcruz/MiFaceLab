# FaceLab desde la terminal

Clases (orden alfabetico, como LabelEncoder): 0 Alessandro, 1 Marely, 2 Mauricio, 3 Miranda, 4 Roberto.

Todos los comandos se corren desde la carpeta del proyecto:

```bash
cd ~/Documentos/Proyecto-FaceLab/MiFaceLab
```

## Demo rapida (solo terminal, sin ventanas)

```bash
cd ~/Documentos/Proyecto-FaceLab/MiFaceLab
source .venv/bin/activate

# 1) Subir el modelo entrenado a una imagen Docker local (TensorFlow Serving)
docker stop mifacelab 2>/dev/null; docker rm -f serving_base my_serving_base 2>/dev/null
docker run -d --name serving_base tensorflow/serving
docker cp faces-model serving_base:/models/faces-model
docker commit --change "ENV MODEL_NAME faces-model" serving_base mirandarcruz/tensorflow-faces-model:local
docker rm -f serving_base
docker run -d --name my_serving_base -p 8501:8501 mirandarcruz/tensorflow-faces-model:local
curl http://localhost:8501/v1/models/faces-model      # debe decir "AVAILABLE"

# 2) Probar con el cliente (como prueba.py de JazaeloG/IABunnies):
#    una foto o una carpeta con las fotos descargadas
python prueba.py dataset-face-lab/Miranda/rostro_0.jpg
python prueba.py ~/Descargas/fotos

# (alternativa con tabla y resumen)
python predecir_carpeta.py ~/Descargas/fotos http://localhost:8501/v1/models/faces-model:predict
```

Armar el dataset de una persona desde una carpeta de fotos o videos
(sin camara ni ventanas):

```bash
python preparar_dataset.py ~/Descargas/fotos_miranda Miranda
python Entrenamiento.py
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

## 1. (Opcional, abre ventana) Capturar 500 fotos con la camara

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

Igual al Entrenamiento.py de JazaeloG/IABunnies: 10 epocas (unos 2 minutos) y guarda el modelo en `faces-model/1/`.
Al final debe mostrar `val_accuracy` cercano a 0.99.

## 3. (Opcional, abre ventana) Probar en vivo con la camara

```bash
python PruebaModelo.py
```

Abre la camara y escribe el nombre sobre cada cara. `Esc` para salir.

## 4a. Servir el modelo como en la presentacion del profe

TensorFlow Serving puro, con `docker commit` (presentacion "Intro Deep
Learning", diapositiva *pull serving*). Si `mifacelab` esta prendido,
apagalo primero porque usa el mismo puerto: `docker stop mifacelab`.

```bash
docker pull tensorflow/serving
docker run -d --name serving_base tensorflow/serving
docker cp faces-model serving_base:/models/faces-model
docker commit --change "ENV MODEL_NAME faces-model" serving_base mirandarcruz/tensorflow-faces-model
docker rm -f serving_base
docker run -d --name my_serving_base -p 8501:8501 mirandarcruz/tensorflow-faces-model
```

Comprobar (tambien sirve en Postman con GET):

```bash
curl http://localhost:8501/v1/models/faces-model
```

Debe decir `"state": "AVAILABLE"`. Luego usa el cliente del paso 5.
Para apagarlo: `docker rm -f my_serving_base`.

## 4b. Servir el modelo con la pagina web (version del proyecto / Render)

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

Acepta fotos completas de celular: el cliente detecta y recorta la cara igual
que `AlmacenarRostros.py` y manda el formato estandar `{"instances": ...}`,
asi que funciona con el servidor del paso 4a, el 4b y Render.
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
