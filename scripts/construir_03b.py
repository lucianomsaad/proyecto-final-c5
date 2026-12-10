"""Genera notebooks/03b_validacion_cruzada.ipynb. Uso: uv run python scripts/construir_03b.py
Requiere haber corrido antes 02_preparacion (c5_modelo.parquet) y 03_modelado (predicciones_test.parquet)."""

from pathlib import Path

import nbformat as nbf

# Copiado de construir_notebooks.py (importarlo regeneraría los otros notebooks sin sus salidas).
NB = Path(__file__).resolve().parents[1] / "notebooks"
ENCABEZADO = """
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src"))
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import graficas as G
G.estilo()
pd.set_option("display.max_columns", 50)
TABLAS = Path.cwd().parent / "reports" / "tablas"
TABLAS.mkdir(parents=True, exist_ok=True)
"""


def escribir(nombre, celdas):
    nb = nbf.v4.new_notebook()
    nb["cells"] = [nbf.v4.new_markdown_cell(c[3:].strip()) if c.startswith("md:") else nbf.v4.new_code_cell(c.strip())
                   for c in celdas]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / nombre)


escribir("03b_validacion_cruzada.ipynb", [
"""md:
# 03b · Validación cruzada en el tiempo, líneas base y calibración (Fase 4)

Este notebook refuerza la selección de modelos del notebook 03 en tres puntos:

1. **Validación cruzada temporal.** En lugar de un solo bloque de validación, cada configuración se califica en
   3 pliegues de ventana creciente. Así se reporta la media y la desviación estándar de PR-AUC, y se ve si las
   diferencias entre modelos son mayores que el ruido.
2. **Líneas base.** Un modelo solo se justifica si le gana a no tener modelo y a una regla de una sola variable.
3. **Calibración.** El umbral t* = R/(C+R) = 0.91 supone que una probabilidad de 0.91 significa de verdad 91%.

**Por qué no K-fold estratificado al azar:** con datos ordenados en el tiempo, un pliegue al azar entrena con
reportes del futuro. Además rompe las variables de reportes previos: el reporte previo de un duplicado quedaría en
otro pliegue. La proporción de clases ya es casi la misma en cada periodo (tabla de pliegues), que es lo que busca
estratificar.

| Pliegue | Entrena con | Valida con |
|---|---|---|
| 1 | ene-2021 a dic-2021 | ene-2022 a jun-2022 |
| 2 | ene-2021 a jun-2022 | jul-2022 a dic-2022 |
| 3 | ene-2021 a dic-2022 | ene-2023 a jun-2023 (el bloque de validación original) |

El periodo de prueba (jul-2023 a feb-2024) no se toca en ningún pliegue.
""",
ENCABEZADO,
"""
import time
import modelos as M
import validacion as V
import evaluacion as E

RAPIDO = False        # True: usa una muestra de 80 mil reportes para probar que todo corre (~2 min)
RF_COMPLETO = True    # True: reentrena el random forest final con toda la base (quita una limitación del reporte)

b = pd.read_parquet(Path.cwd().parent / "data" / "processed" / "c5_modelo.parquet")
trva = b[b["particion"].isin(["train", "valid"])].sort_values("creacion")
te = b[b["particion"] == "test"]
if RAPIDO:
    trva = trva.sample(min(80_000, len(trva)), random_state=M.SEED).sort_values("creacion")
pliegues = V.resumen_pliegues(trva)
pliegues.to_csv(TABLAS / "cv_pliegues.csv", index=False)
pliegues
""",
"""md:
## Líneas base

Si una sola regla (por ejemplo, ordenar por cercanía al reporte previo) diera casi lo mismo que los modelos, eso
sería un hallazgo importante: el C5 podría usar la regla. La comparación dice cuánto aportan las demás variables.
""",
"""
base = V.lineas_base(trva)
base_res = base.groupby("modelo", sort=False)[["PR-AUC", "ROC-AUC"]].agg(["mean", "std"]).round(3)
base.to_csv(TABLAS / "cv_lineas_base.csv", index=False)
base_res
""",
"""md:
## Validación cruzada de los cuatro modelos

Mallas más amplias que en el notebook 03: cada modelo mueve al menos dos hiperparámetros.
Random forest sigue usando una muestra de 150 mil reportes *para buscar* hiperparámetros (por tiempo).
Tarda unos 17 minutos con la base completa en una computadora de 2 núcleos.
""",
"""
t0 = time.time()
cv_sk = V.cv_sklearn(trva)
print(f"sklearn: {time.time() - t0:.0f} s")
t0 = time.time()
cv_lg = V.cv_lgb(trva)
print(f"LightGBM: {time.time() - t0:.0f} s")
cv = pd.concat([cv_sk, cv_lg], ignore_index=True)
cv.to_csv(TABLAS / "cv_resultados_por_pliegue.csv", index=False)
resumen = V.resumir_cv(cv)
resumen.to_csv(TABLAS / "cv_resumen_configuraciones.csv", index=False)
resumen.round(4)
""",
"""
mejores = V.mejores_por_modelo(resumen)
mejores.to_csv(TABLAS / "cv_mejor_por_modelo.csv", index=False)
mejores.round(4)
""",
"""md:
## ¿Las diferencias son reales o ruido?

Cada punto es la PR-AUC promedio de la mejor configuración de cada modelo; la barra es ± 1 desviación estándar entre
pliegues. Si las barras de dos modelos se enciman mucho, la diferencia entre ellos no es concluyente.
""",
"""
orden = mejores.sort_values("PR-AUC")
fig, ax = plt.subplots(figsize=(9, 4))
ax.errorbar(orden["PR-AUC"], range(len(orden)), xerr=orden["PR-AUC de"], fmt="o", color=G.SERIES[0],
            capsize=4, ms=7, lw=1.5)
ax.set_yticks(range(len(orden)), orden["modelo"])
for nombre, ls, col in [("Regla: menor distancia al reporte previo", "--", G.SERIES[1]),
                       ("Sin modelo (proporción de clases)", ":", "grey")]:
    v = base[base["modelo"] == nombre]["PR-AUC"].mean()
    ax.axvline(v, color=col, ls=ls, lw=1.2, label=f"{nombre} ({v:.3f})")
ax.legend(loc="lower left", fontsize=8.5)
ax.grid(axis="y", visible=False)
ax.set_xlabel("PR-AUC en validación cruzada temporal (media ± 1 DE, 3 pliegues)")
ax.set_title("Modelos contra líneas base en validación cruzada temporal")
G.guardar(fig, "13_validacion_cruzada")
""",
"""
# ¿Cambia la configuración ganadora respecto al notebook 03 (un solo bloque de validación)?
original = pd.read_csv(TABLAS / "seleccion_hiperparametros.csv")
orig_mejor = original.sort_values("PR-AUC valid", ascending=False).groupby("modelo").head(1)[["modelo", "config", "PR-AUC valid"]]
comparar = orig_mejor.merge(mejores[["modelo", "config", "PR-AUC", "PR-AUC de"]], on="modelo",
                            suffixes=(" (notebook 03)", " (CV)"))
comparar.to_csv(TABLAS / "cv_vs_validacion_simple.csv", index=False)
comparar
""",
"""md:
**Cómo leer la tabla anterior.** Si el orden de los modelos se mantiene (LightGBM > random forest > árbol ≈
logística), la conclusión del notebook 03 queda respaldada con más evidencia. Si alguna configuración ganadora
cambia, hay que actualizar `modelos.candidatos()` / el grid de LightGBM, volver a correr 03 y 04, y avisar a la
persona de evaluación porque cambian las cifras de prueba.
""",
"""md:
## Calibración en prueba

Se usan las predicciones que guardó el notebook 03 (no se reentrena nada). Una curva pegada a la diagonal significa
que una probabilidad de 0.9 se cumple ~90% de las veces. Lo que más importa es la zona alta, donde está t* = 0.91.
""",
"""
pred = pd.read_parquet(Path.cwd().parent / "data" / "processed" / "predicciones_test.parquet")
modelos_pred = ["Regresión logística", "Árbol de decisión", "Random forest", "LightGBM"]
filas, curvas = [], {}
for m in modelos_pred:
    res, curvas[m] = V.calibracion(pred["y"], pred[m], n_bins=15)
    filas.append({"modelo": m, **res})
cal = pd.DataFrame(filas)
cal.to_csv(TABLAS / "calibracion_test.csv", index=False)
cal.round(4)
""",
"""
fig, ax = plt.subplots(figsize=(6.5, 6))
ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
for i, m in enumerate(modelos_pred):
    c = curvas[m]
    ax.plot(c["p_media"], c["y_real"], marker="o", ms=4, color=G.SERIES[i], label=m)
ax.axvline(V.T_STAR, color=G.TEXTO_2, ls="--", lw=1)
ax.text(V.T_STAR, 0.32, " t* = 0.91", fontsize=9)
ax.set_xlim(0.2, 1); ax.set_ylim(0.2, 1)
ax.set_xlabel("Probabilidad predicha (promedio del grupo)"); ax.set_ylabel("Proporción real de y = 1")
ax.set_title("Calibración en prueba (jul-2023 a feb-2024)"); ax.legend(loc="upper left")
G.guardar(fig, "14_calibracion")
""",
"""md:
## Random forest con toda la base

En el notebook 03 el random forest final se entrenó con una muestra de 150 mil reportes. Aquí se reentrena con
enero-2021 a junio-2023 completo, con la configuración elegida por validación cruzada, y se evalúa en prueba con las
mismas métricas que los demás modelos. La selección no usa la prueba: solo cambia la cantidad de datos.
""",
"""
if RF_COMPLETO:
    cfg_rf = mejores.loc[mejores["modelo"] == "Random forest", "config"].iloc[0]
    t0 = time.time()
    rf = V.config_elegida("Random forest", cfg_rf).fit(trva[V.X], trva["y"])
    p_rf = rf.predict_proba(te[V.X])[:, 1]
    print(f"{time.time() - t0:.0f} s, config {cfg_rf}")
    from sklearn.metrics import roc_auc_score, average_precision_score
    fila = {"modelo": "Random forest (base completa)", "ROC-AUC": roc_auc_score(te["y"], p_rf),
            "PR-AUC": average_precision_score(te["y"], p_rf), **E.beneficio(te["y"], p_rf, V.T_STAR, V.R_BASE)}
    previo = pd.read_csv(TABLAS / "comparacion_modelos_test.csv", index_col=0)
    rf_full = pd.DataFrame([fila]).set_index("modelo")
    rf_full.to_csv(TABLAS / "random_forest_base_completa.csv")
    M.guardar(rf, "Random forest (base completa).joblib")
    display(pd.concat([previo[["ROC-AUC", "PR-AUC", "beneficio_neto_C @t*"]].rename(
        columns={"beneficio_neto_C @t*": "beneficio_neto_C"}), rf_full[["ROC-AUC", "PR-AUC", "beneficio_neto_C"]]]).round(3))
""",
"""md:
## Qué llevar al reporte (Fase 4)

- La tabla `cv_mejor_por_modelo.csv` sustituye a la de "Selección de hiperparámetros": misma estructura, pero con
  media ± desviación estándar en 3 pliegues.
- Figura 13 (validación cruzada contra líneas base) y figura 14 (calibración).
- Si el random forest con toda la base se acerca a LightGBM, se quita esa limitación del reporte; si no, queda
  como evidencia de que la muestra no era el problema.
""",
])
