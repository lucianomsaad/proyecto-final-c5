# Priorización de reportes de incidentes viales del C5 (CDMX)

Proyecto final de Minería de Datos. Metodología CRISP-DM.

**Pregunta de negocio:** al momento de recibir un reporte de incidente vial, ¿qué tan probable es que *no* requiera
una unidad nueva, porque es un duplicado de otro reporte o porque no se confirmará en el lugar?

**Resultado principal (test, jul-2023 a feb-2024, 158,398 reportes):** con LightGBM y un umbral de 0.91
(retrasar una emergencia real cuesta 10 veces un despacho innecesario), el C5 podría verificar antes de despachar
27,854 reportes que no requerían unidad (27% de los innecesarios, 95.7% de precisión entre los marcados), a cambio
de retrasar 1,238 emergencias reales (2.2%). ROC-AUC 0.81, PR-AUC 0.88.

## Datos

[Incidentes viales reportados por C5](https://datos.cdmx.gob.mx/dataset/incidentes-viales-c5), Portal de Datos
Abiertos de la CDMX, licencia CC-BY-4.0. Se usan `inViales_2019_2021.csv` e `inViales_2022_2024.csv`
(último registro: 29-feb-2024). El repositorio incluye copias comprimidas (`data/raw/*.csv.gz`), por si el portal no responde.

## Cómo reproducir

Todo en un paso (instala, descarga los datos y ejecuta los notebooks): `bash correr_todo.sh`

Paso a paso:

Requiere [uv](https://docs.astral.sh/uv/) y Python 3.13.

```bash
uv sync                                   # instala dependencias
uv run python scripts/descargar_datos.py  # baja los CSV oficiales a data/raw/
uv run python src/datos.py                # limpia -> data/processed/c5_limpio.parquet
uv run jupyter lab                        # correr los notebooks en orden
```

| Notebook | Fases CRISP-DM | Tiempo aprox. |
|---|---|---|
| `01_negocio_y_datos.ipynb` | 1 Negocio · 2 Datos (EDA, calidad, fugas) | 1 min |
| `02_preparacion.ipynb` | 3 Preparación (objetivo, partición, variables) | 1 min |
| `03_modelado.ipynb` | 4 Modelado (selección y entrenamiento) | 4 min |
| `03b_validacion_cruzada.ipynb` | 4 Modelado (validación cruzada temporal, líneas base, calibración) | ~17 min |
| `04_evaluacion_y_despliegue.ipynb` | 5 Evaluación · 6 Despliegue y monitoreo | 1 min |

## Estructura

```
src/datos.py         carga y limpieza
src/variables.py     variable objetivo, partición en el tiempo y variables sin fuga
src/modelos.py       candidatos, tuning de LightGBM, entrenamiento
src/validacion.py    validación cruzada en el tiempo, líneas base y calibración
src/evaluacion.py    métricas, beneficio, umbral, lift, sensibilidad
src/graficas.py      estilo de gráficas
scripts/             descarga de datos y generación de notebooks
notebooks/           un notebook por grupo de fases (ya ejecutados)
reports/figures/     gráficas usadas en el reporte y la presentación
reports/tablas/      tablas de resultados (CSV/JSON)
reports/Reporte_final_C5.docx   reporte final del proyecto
```

## Decisiones clave

- **Objetivo:** `y = 1` para duplicado (D), falso (F) o negativo (N); `y = 0` para afirmativo (A). Se excluye
  informativo (I). F y N se juntan porque el C5 dejó de usar N en 2021.
- **Partición en el tiempo:** train 2021–2022, valid ene–jun 2023, test jul-2023 a feb-2024.
- **Sin fugas:** no se usan columnas de cierre (`fecha_cierre`, `hora_cierre`, `alcaldia_cierre`) ni
  `clas_con_f_alarma`. Las variables de reportes previos solo miran reportes creados antes.
- **Costos:** C = un despacho innecesario; R = retrasar una emergencia real (caso base R = 10 C). Umbral t* = R/(C+R).
