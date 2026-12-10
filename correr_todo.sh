#!/bin/bash
# Corre el proyecto completo: instala dependencias, baja los datos, ejecuta los notebooks.
# Uso: bash correr_todo.sh   (tarda entre 25 y 45 minutos)
cd "$(dirname "$0")" || exit 1
exec > >(tee registro_ejecucion.txt) 2>&1
set -e

if command -v uv >/dev/null; then UV=uv; else python3 -m pip install --user -q uv; UV="python3 -m uv"; fi

echo "== 1/4 Dependencias";  $UV sync
# En Mac, LightGBM necesita libomp; scikit-learn ya trae una copia
export DYLD_FALLBACK_LIBRARY_PATH="$(ls -d "$PWD"/.venv/lib/python*/site-packages/sklearn/.dylibs 2>/dev/null | head -1)"
$UV run python -c "import lightgbm"

echo "== 2/4 Datos";         $UV run python scripts/descargar_datos.py
$UV run python src/datos.py

echo "== 3/4 Notebooks"
for nb in 01_negocio_y_datos 02_preparacion 03_modelado 03b_validacion_cruzada 04_evaluacion_y_despliegue; do
  echo "-- $nb"
  $UV run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$nb.ipynb"
done
$UV run python src/regla_simple.py

echo "== 4/4 Copia comprimida de los datos"
for f in data/raw/*.csv; do [ -f "$f" ] && gzip -9 -k -f "$f"; done
ls -lh data/raw
rm -f resultados.zip
zip -q -r resultados.zip notebooks reports registro_ejecucion.txt
echo "LISTO: adjunta en el chat resultados.zip y los dos archivos .csv.gz de data/raw"
