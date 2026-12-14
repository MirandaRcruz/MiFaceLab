#!/usr/bin/env bash
# Demo solo terminal: modelo entrenado -> imagen Docker local -> prueba.py
# Uso: ./demo.sh [carpeta_con_fotos]   (por defecto ~/Descargas/fotos)
set -e
cd "$(dirname "$0")"
source .venv/bin/activate
FOTOS="${1:-$HOME/Descargas/fotos}"

echo "== 1) Subir el modelo entrenado a una imagen Docker local"
docker rm -f serving_base my_serving_base >/dev/null 2>&1 || true
docker stop mifacelab >/dev/null 2>&1 || true
set -x
docker run -d --name serving_base tensorflow/serving
docker cp faces-model serving_base:/models/faces-model
docker commit --change "ENV MODEL_NAME faces-model" serving_base mirandarcruz/tensorflow-faces-model:local
docker rm -f serving_base
docker run -d --name my_serving_base -p 8501:8501 mirandarcruz/tensorflow-faces-model:local
set +x

echo "== 2) Esperar a que el modelo este listo"
for i in $(seq 1 30); do
  curl -s http://localhost:8501/v1/models/faces-model | grep -q AVAILABLE && break
  sleep 2
done
curl -s http://localhost:8501/v1/models/faces-model

echo "== 3) Probar con las fotos de $FOTOS"
python prueba.py "$FOTOS"
