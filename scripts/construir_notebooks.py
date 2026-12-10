"""Genera los notebooks del proyecto. Uso: uv run python scripts/construir_notebooks.py"""

from pathlib import Path

import nbformat as nbf

NB = Path(__file__).resolve().parents[1] / "notebooks"
NB.mkdir(exist_ok=True)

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


# ---------------------------------------------------------------------------------------------- 01
escribir("01_negocio_y_datos.ipynb", [
"""md:
# 01 · Comprensión del negocio y de los datos

**Proyecto:** priorización de reportes de incidentes viales del C5 de la Ciudad de México.

## Fase 1 · Comprensión del negocio

El C5 recibe en promedio unos 25 reportes de incidentes viales por hora (llamadas al 911, botones de auxilio, radio,
cámaras). Cada reporte se cierra con un código: **afirmativo** (una unidad llegó y confirmó la emergencia), **negativo**
o **falso** (nadie confirmó la emergencia), **duplicado** (el mismo incidente ya estaba reportado) o **informativo**.

**Pregunta de negocio:** al momento de recibir un reporte, ¿qué tan probable es que *no* requiera una unidad nueva
(porque es un duplicado o porque no se confirmará)?

**Decisión que apoya:** los reportes con probabilidad alta se verifican primero (cámara, devolución de llamada o liga
con el reporte original) en lugar de despachar una unidad de inmediato.

**Criterio de éxito:** evitar más despachos innecesarios de los que se pierden al retrasar emergencias reales, con un
costo de retraso R mucho mayor que el de un despacho innecesario C. Línea base: despachar todo (beneficio 0).
""",
ENCABEZADO,
"""
from datos import cargar_crudos, limpiar
crudos = cargar_crudos()
df, bitacora = limpiar(crudos)
print(f"Registros en los CSV 2019-2024: {len(crudos):,}")
bitacora
""",
"""md:
## Fase 2 · Comprensión de los datos

**Fuente:** [Incidentes viales reportados por C5](https://datos.cdmx.gob.mx/dataset/incidentes-viales-c5), Portal de
Datos Abiertos de la CDMX (licencia CC-BY-4.0). Archivos `inViales_2019_2021.csv` e `inViales_2022_2024.csv`,
17 columnas, último registro el 29-feb-2024. Se trabaja desde 2019 porque los años anteriores usan otra captura.
""",
"""
print(df["creacion"].min(), "->", df["creacion"].max())
df.head(3).T
""",
"""md:
### Calidad de los datos
""",
"""
calidad = pd.DataFrame({
    "nulos": df.isna().sum(),
    "% nulos": (df.isna().mean() * 100).round(2),
    "valores distintos": df.nunique(),
})
calidad.to_csv(TABLAS / "calidad.csv")
calidad
""",
"""md:
La base está casi completa: sin fecha de creación solo 0.14% de los registros, coordenadas fuera de la CDMX 18 casos,
9 folios repetidos. El único hueco relevante es `colonia_catalogo` (~2% vacío), que no se usa como variable.
""",
"""md:
### Distribución de los códigos de cierre en el tiempo
""",
"""
mensual = (df[df["creacion"] >= "2019-01-01"]
           .groupby([df["creacion"].dt.to_period("M"), "codigo_cierre"]).size().unstack(fill_value=0))
mensual = mensual.div(mensual.sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(10, 4.2))
nombres = {"A": "Afirmativo (A)", "D": "Duplicado (D)", "F": "Falso (F)", "N": "Negativo (N)"}
for i, c in enumerate(["A", "D", "F", "N"]):
    ax.plot(mensual.index.to_timestamp(), mensual[c], color=G.SERIES[i], label=nombres[c])
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_title("En 2021 el C5 dejó de cerrar reportes como 'negativo' y empezó a usar 'falso'")
ax.set_ylabel("% de los reportes del mes")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.1))
G.guardar(fig, "01_codigos_en_el_tiempo")
(df.groupby(df["creacion"].dt.year)["codigo_cierre"].value_counts(normalize=True).unstack().round(3))
""",
"""md:
**Lectura:** los afirmativos son estables (~35%) y los duplicados rondan 42-45%. Lo que cambia es la etiqueta de los
reportes no confirmados: hasta 2020 se cerraban como **N** y desde 2021 como **F**. La suma N + F se mantiene entre
19% y 22%. Por eso el proyecto junta F y N en una sola clase, **no confirmado**, y entrena desde 2021.
""",
"""
base = df[(df["creacion"] >= "2021-01-01") & df["codigo_cierre"].isin(["A", "D", "F", "N"])].copy()
base["clase"] = base["codigo_cierre"].map({"A": "AFIRMATIVO", "D": "DUPLICADO", "F": "NO_CONFIRMADO", "N": "NO_CONFIRMADO"})
orden = ["AFIRMATIVO", "DUPLICADO", "NO_CONFIRMADO"]
print(base["clase"].value_counts(normalize=True).round(3))

def barras_100(col, titulo, nombre, top=8, figsize=(10, 4)):
    t = pd.crosstab(base[col], base["clase"], normalize="index")[orden]
    t = t.loc[base[col].value_counts().index[:top]].iloc[::-1]
    fig, ax = plt.subplots(figsize=figsize)
    izq = np.zeros(len(t))
    for c in orden:
        ax.barh(t.index, t[c], left=izq, color=G.COLOR_CLASE[c], label=G.ETIQUETA_CLASE[c], edgecolor="white", linewidth=2)
        for y, (l, v) in enumerate(zip(izq, t[c])):
            if v > 0.07:
                ax.text(l + v / 2, y, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        izq += t[c].values
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
    ax.set_title(titulo); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    G.guardar(fig, nombre)
    return t

barras_100("tipo_entrada", "Radio y cámaras casi siempre se confirman; aplicativos y redes concentran los no confirmados",
           "02_clase_por_canal", top=6)
""",
"""
barras_100("incidente_c4", "Volcaduras, atropellos y choques con lesionados se reportan varias veces",
           "03_clase_por_incidente", top=7)
""",
"""
por_hora = pd.crosstab(base["creacion"].dt.hour, base["clase"], normalize="index")[orden]
fig, ax = plt.subplots(figsize=(10, 4))
for c in orden:
    ax.plot(por_hora.index, por_hora[c], color=G.COLOR_CLASE[c], label=G.ETIQUETA_CLASE[c], marker="o", markersize=4)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hora del reporte"); ax.set_title("De noche crecen los duplicados; los no confirmados suben por la tarde")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
G.guardar(fig, "04_clase_por_hora")
""",
"""md:
### Fugas de información

Columnas que solo existen **después** de que el reporte se atiende y por lo tanto no pueden usarse para predecir:
""",
"""
base["duracion_min"] = (base["cierre"] - base["creacion"]).dt.total_seconds() / 60
fugas = pd.DataFrame({
    "columna": ["codigo_cierre", "fecha_cierre / hora_cierre", "alcaldia_cierre", "clas_con_f_alarma"],
    "por qué es fuga": [
        "Es la variable objetivo",
        "Se conocen al cerrar el folio; la duración delata el código (ver tabla siguiente)",
        "Se registra al cerrar",
        "El valor 'FALSA ALARMA' solo aparece en reportes F: revela el resultado",
    ],
})
fugas.to_csv(TABLAS / "fugas.csv", index=False)
display(fugas)
print(pd.crosstab(base["clas_con_f_alarma"], base["codigo_cierre"]))
dur = pd.crosstab(pd.cut(base["duracion_min"], [-1e9, 0, 30, 120, 180, 240, 1e9],
                         labels=["<= 0", "0-30", "30-120", "120-180", "180-240", "> 240"]), base["clase"], normalize="index").round(3)
dur.to_csv(TABLAS / "fuga_duracion.csv")
dur
""",
"""md:
**Lectura:** los folios que se cierran en menos de 30 minutos son 77% duplicados, y los que duran más de 4 horas,
74% afirmativos. Un modelo con estas columnas parecería mucho mejor de lo que es: en el notebook 04 se cuantifica.
""",
])

# ---------------------------------------------------------------------------------------------- 02
escribir("02_preparacion.ipynb", [
"""md:
# 02 · Preparación de los datos (Fase 3)

Todo el código vive en `src/variables.py`. Este notebook construye la base de modelado, explica cada grupo de
variables y verifica que separen las clases.

**Variable objetivo:** `y = 1` si el reporte *no requería una unidad nueva* (duplicado, falso o negativo);
`y = 0` si fue afirmativo. Se excluyen los informativos (0.7%).

**Partición en el tiempo** (nunca al azar):

| Partición | Periodo | Uso |
|---|---|---|
| train | ene-2021 a dic-2022 | entrenar |
| valid | ene-2023 a jun-2023 | elegir hiperparámetros y umbral |
| test | jul-2023 a feb-2024 | evaluación final, una sola vez |
""",
ENCABEZADO,
"""
from variables import construir_base_modelo, CAT, NUM, FUGAS
b = construir_base_modelo()
resumen = b.groupby("particion").agg(registros=("y", "size"), pct_no_requiere_unidad=("y", "mean"),
                                     desde=("creacion", "min"), hasta=("creacion", "max")).loc[["train", "valid", "test"]]
resumen.to_csv(TABLAS / "particiones.csv")
resumen
""",
"""md:
## Variables construidas (todas conocidas al recibir el reporte)

| Grupo | Variables | Cómo se calculan |
|---|---|---|
| Tiempo | hora, día de la semana, mes, fin de semana, madrugada, festivo | De la fecha y hora de creación |
| Canal y tipo | tipo_entrada, tipo e incidente C4, origen del folio (C5, C2 regional, alcaldía) | Tal como se registró al abrir el folio |
| Lugar | alcaldía, latitud, longitud | Del reporte |
| Reportes previos | distancia y minutos al reporte previo más cercano (últimos 60 min); número de reportes previos a 250 m en 10 y 30 min, a 500 m y 1 km en 60 min, del mismo tipo a 500 m; carga de la ciudad en la última hora | Solo reportes creados **antes**, sin usar su código de cierre |
| Historial de zona | tasa de duplicados, no confirmados y afirmativos de la celda (~500 m) y de la alcaldía | Solo meses **anteriores**, suavizada hacia la tasa global |

Se excluyen por fuga: `codigo_cierre`, `fecha_cierre`, `hora_cierre`, `alcaldia_cierre`, `clas_con_f_alarma`.
""",
"""
print(len(NUM), "numéricas:", NUM)
print(len(CAT), "categóricas:", CAT)
b[NUM].describe().T.round(2)
""",
"""md:
## ¿Separan las clases?
""",
"""
orden = ["AFIRMATIVO", "DUPLICADO", "NO_CONFIRMADO"]
tr = b[b["particion"] == "train"]
fig, ax = plt.subplots(figsize=(10, 4.2))
for c in orden:
    x = np.sort(np.clip(tr.loc[tr["clase"] == c, "dist_prev_m"], 1, 50_000))
    ax.plot(x, np.arange(1, len(x) + 1) / len(x), color=G.COLOR_CLASE[c], label=G.ETIQUETA_CLASE[c])
ax.set_xscale("log"); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlabel("Distancia al reporte previo más cercano en los últimos 60 min (m, escala log)")
ax.set_ylabel("% acumulado de reportes")
ax.set_title("La mitad de los duplicados está a menos de 40 m de un reporte previo")
ax.axvline(250, color=G.TEXTO_2, lw=1, ls="--"); ax.text(270, 0.05, "250 m", color=G.TEXTO_2)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:,.0f} m"))
ax.legend(loc="upper left")
G.guardar(fig, "05_distancia_reporte_previo")
tr.groupby("clase")[["dist_prev_m", "min_prev", "n_250m_30min", "n_mismo_tipo_500m_60min"]].median()
""",
"""
t = pd.crosstab(tr["n_250m_30min"].clip(0, 3), tr["clase"], normalize="index")[orden]
t.index = ["0", "1", "2", "3 o más"]
t.round(3)
""",
"""md:
**Lectura:** si no hubo ningún reporte previo a 250 m en 30 minutos, solo 24% de los reportes son duplicados;
con uno previo, 78%; con tres o más, 95%. Las variables de reportes previos separan muy bien a los duplicados, pero
casi no distinguen entre afirmativos y no confirmados: esa es la parte difícil del problema.
""",
"""
celdas = tr.assign(nc=(tr["clase"] == "NO_CONFIRMADO")).groupby(
    [(tr["latitud"] // 0.009) * 0.009, (tr["longitud"] // 0.009) * 0.009])["nc"].agg(["mean", "size"])
celdas = celdas[celdas["size"] >= 100].reset_index()
fig, ax = plt.subplots(figsize=(6.5, 7))
sc = ax.scatter(celdas["longitud"], celdas["latitud"], c=celdas["mean"], cmap="Blues", s=28, marker="s", vmin=0.05, vmax=0.4)
cb = fig.colorbar(sc, ax=ax, shrink=0.7, format=mtick.PercentFormatter(1)); cb.set_label("% no confirmados")
ax.set_aspect("equal"); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("La tasa de no confirmados varía por zona\\n(celdas de ~1 km con 100+ reportes, 2021-2022)")
G.guardar(fig, "06_mapa_no_confirmados")
""",
])

# ---------------------------------------------------------------------------------------------- 03
escribir("03_modelado.ipynb", [
"""md:
# 03 · Modelado (Fase 4)

**Algoritmos y por qué:**

- **Regresión logística:** línea base interpretable y rápida.
- **Árbol de decisión:** reglas legibles para el personal del C5.
- **Random forest:** reduce la varianza del árbol; captura interacciones (tiempo × lugar × reportes previos).
- **LightGBM (gradient boosting):** suele ser el mejor en datos tabulares grandes; maneja categorías nativamente.

**Protocolo:** cada modelo prueba varias configuraciones en *train* y se elige la de mayor PR-AUC en *valid*
(PR-AUC porque importa ordenar bien los reportes con mayor probabilidad). Después se reentrena con train + valid y
se evalúa una sola vez en *test* (notebook 04). El random forest usa una muestra de 150 mil reportes por tiempo de cómputo.
""",
ENCABEZADO,
"""
import time
import modelos as M
from variables import CAT, NUM
from sklearn.metrics import roc_auc_score, average_precision_score
b = pd.read_parquet(Path.cwd().parent / "data" / "processed" / "c5_modelo.parquet")
tr, va, te = (b[b["particion"] == p] for p in ["train", "valid", "test"])
X = NUM + CAT
""",
"""md:
## Selección de hiperparámetros con validación (ene-jun 2023)
""",
"""
filas, mejores = [], {}
for nombre, configs in M.candidatos().items():
    for m in configs:
        t0 = time.time()
        datos = M.muestra(tr, 150_000) if nombre == "Random forest" else tr
        m.fit(datos[X], datos["y"])
        p = m.predict_proba(va[X])[:, 1]
        params = {k: v for k, v in m.named_steps["clf"].get_params().items() if k in ("C", "max_depth")}
        fila = {"modelo": nombre, "config": str(params), "PR-AUC valid": average_precision_score(va["y"], p),
                "ROC-AUC valid": roc_auc_score(va["y"], p), "segundos": round(time.time() - t0, 1)}
        filas.append(fila)
        if nombre not in mejores or fila["PR-AUC valid"] > mejores[nombre][0]:
            mejores[nombre] = (fila["PR-AUC valid"], m)
seleccion = pd.DataFrame(filas)
seleccion
""",
"""
t0 = time.time()
grid_lgb = M.tunear_lgb(tr, va)
print(f"{time.time() - t0:.0f} s")
grid_lgb
""",
"""
mejor_lgb = grid_lgb.iloc[0]
params_lgb = {k: (int(mejor_lgb[k]) if k != "learning_rate" else float(mejor_lgb[k]))
              for k in ["num_leaves", "min_child_samples", "learning_rate"]}
seleccion = pd.concat([seleccion, pd.DataFrame([{
    "modelo": "LightGBM", "config": str({**params_lgb, "n_estimators": int(mejor_lgb["n_estimators"])}),
    "PR-AUC valid": mejor_lgb["PR-AUC valid"], "ROC-AUC valid": mejor_lgb["ROC-AUC valid"]}])], ignore_index=True)
seleccion.to_csv(TABLAS / "seleccion_hiperparametros.csv", index=False)
seleccion.sort_values("PR-AUC valid", ascending=False)
""",
"""md:
## Reentrenamiento con train + valid y predicción en test
""",
"""
from sklearn.base import clone
trva = pd.concat([tr, va])
pred = te[["folio", "creacion", "clase", "y"]].copy()
for nombre, (_, m) in mejores.items():
    datos = M.muestra(trva, 150_000) if nombre == "Random forest" else trva
    final = clone(m).fit(datos[X], datos["y"])
    pred[nombre] = final.predict_proba(te[X])[:, 1]
    M.guardar(final, f"{nombre}.joblib")

n_final = int(round(mejor_lgb["n_estimators"] * 1.15))  # ~15% más datos -> algo más de árboles
lgb_final, cats = M.entrenar_lgb(trva, params_lgb, n_final)
pred["LightGBM"] = lgb_final.predict_proba(M.a_lgb(te, cats))[:, 1]
M.guardar({"modelo": lgb_final, "categorias": cats, "variables": X}, "LightGBM.joblib")
pred.to_parquet(Path.cwd().parent / "data" / "processed" / "predicciones_test.parquet", index=False)
pred.head()
""",
"""
imp = pd.Series(lgb_final.booster_.feature_importance("gain"), index=X)
imp = (imp / imp.sum()).sort_values(ascending=False)
imp.to_csv(TABLAS / "importancia_lgb.csv", header=["importancia"])
nombres = {"dist_prev_m": "Distancia al reporte previo más cercano", "n_mismo_tipo_500m_60min": "Reportes previos del mismo tipo a 500 m (60 min)",
           "tipo_entrada": "Canal de entrada", "min_prev": "Minutos desde el reporte previo más cercano", "incidente_c4": "Tipo de incidente",
           "n_500m_60min": "Reportes previos a 500 m (60 min)", "alcaldia_inicio": "Alcaldía", "n_1km_60min": "Reportes previos a 1 km (60 min)",
           "n_250m_30min": "Reportes previos a 250 m (30 min)", "zona_tasa_nc": "Tasa histórica de no confirmados de la zona",
           "hora": "Hora del día", "origen_grupo": "Origen del folio", "latitud": "Latitud", "longitud": "Longitud",
           "alc_tasa_nc": "Tasa histórica de no confirmados de la alcaldía", "zona_tasa_afirm": "Tasa histórica de afirmativos de la zona",
           "carga_ciudad_60min": "Reportes en la ciudad (60 min)", "zona_volumen": "Volumen histórico de la zona",
           "n_250m_10min": "Reportes previos a 250 m (10 min)", "zona_tasa_dup": "Tasa histórica de duplicados de la zona",
           "alc_tasa_dup": "Tasa histórica de duplicados de la alcaldía", "tipo_incidente_c4": "Tipo de incidente (grupo)"}
top = imp.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh([nombres.get(i, i) for i in top.index], top.values, color=G.SERIES[0], height=0.6)
for y, v in enumerate(top.values):
    ax.text(v + 0.004, y, f"{v:.0%}", va="center", color=G.TEXTO, fontsize=9)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.grid(axis="y", visible=False)
ax.set_title("Las variables de reportes previos cercanos explican dos tercios de la importancia")
ax.set_xlabel("Importancia (ganancia) en LightGBM")
G.guardar(fig, "07_importancia_variables")
""",
])

# ---------------------------------------------------------------------------------------------- 04
escribir("04_evaluacion_y_despliegue.ipynb", [
"""md:
# 04 · Evaluación (Fase 5) y despliegue (Fase 6)

Evaluación **única** en test: jul-2023 a feb-2024, reportes que ningún modelo vio al entrenar.

**Supuestos de costo** (unidades de "despacho"): C = 1 despacho innecesario; R = costo de retrasar una emergencia real.
Caso base R = 10 C, umbral teórico t* = R / (C + R) = 0.91. Sensibilidad con R = 5, 20 y 50.
""",
ENCABEZADO,
"""
import evaluacion as E
pred = pd.read_parquet(Path.cwd().parent / "data" / "processed" / "predicciones_test.parquet")
MODELOS = ["Regresión logística", "Árbol de decisión", "Random forest", "LightGBM"]
R = 10
t_star = E.umbral_teorico(R)
print(f"Reportes en test: {len(pred):,} · no requerían unidad: {pred['y'].mean():.1%} · t* = {t_star:.3f}")
""",
"""md:
## Métricas técnicas
""",
"""
tabla = pd.DataFrame({m: {**E.metricas(pred["y"], pred[m], 0.5),
                          **{f"{k} @t*": v for k, v in E.beneficio(pred["y"], pred[m], t_star, R).items() if k != "umbral"}}
                      for m in MODELOS}).T
tabla = tabla[["ROC-AUC", "PR-AUC", "precision", "recall", "F1", "despachos_evitados @t*", "emergencias_retrasadas @t*",
               "pct_innecesarios_evitados @t*", "pct_reales_retrasadas @t*", "beneficio_neto_C @t*"]]
tabla.to_csv(TABLAS / "comparacion_modelos_test.csv")
tabla.style.format({c: "{:.3f}" for c in ["ROC-AUC", "PR-AUC", "precision", "recall", "F1"]} |
                   {"pct_innecesarios_evitados @t*": "{:.1%}", "pct_reales_retrasadas @t*": "{:.1%}",
                    "despachos_evitados @t*": "{:,.0f}", "emergencias_retrasadas @t*": "{:,.0f}", "beneficio_neto_C @t*": "{:,.0f}"})
""",
"""
mejor = tabla["beneficio_neto_C @t*"].astype(float).idxmax()
print("Modelo elegido por beneficio neto:", mejor)
y, p = pred["y"].values, pred[mejor].values
mc = E.metricas(y, p, t_star)
conf = pd.DataFrame([[mc["TN"], mc["FP"]], [mc["FN"], mc["TP"]]],
                    index=["Real: requería unidad (A)", "Real: no requería (D/F/N)"],
                    columns=["Modelo: despachar", "Modelo: verificar primero"])
conf.to_csv(TABLAS / "matriz_confusion_tstar.csv")
conf
""",
"""md:
## Trade-off de negocio: despachos evitados vs. emergencias retrasadas
""",
"""
fig, ax = plt.subplots(figsize=(9.5, 4.8))
umb = np.linspace(0.3, 0.999, 300)
for i, m in enumerate(MODELOS):
    c = E.curva_beneficio(y, pred[m].values, R, umb)
    ax.plot(c["pct_reales_retrasadas"], c["pct_innecesarios_evitados"], color=G.SERIES[i], label=m)
bt = E.beneficio(y, p, t_star, R)
ax.scatter([bt["pct_reales_retrasadas"]], [bt["pct_innecesarios_evitados"]], s=70, color=G.SERIES[3], edgecolor="white", linewidth=2, zorder=5)
ax.annotate(f"t* = {t_star:.2f}: evita {bt['pct_innecesarios_evitados']:.0%} de los despachos innecesarios\\n"
            f"y retrasa {bt['pct_reales_retrasadas']:.1%} de las emergencias reales",
            (bt["pct_reales_retrasadas"], bt["pct_innecesarios_evitados"]), xytext=(0.045, 0.16), fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=G.TEXTO_2))
ax.set_xlim(0, 0.12); ax.set_ylim(0, 0.75)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlabel("% de emergencias reales que se retrasarían para verificar")
ax.set_ylabel("% de despachos innecesarios evitados")
ax.set_title("Retrasando 2.3% de las emergencias reales se evita 28% de los despachos innecesarios")
ax.legend(loc="upper left")
G.guardar(fig, "08_tradeoff_modelos")
""",
"""
fig, ax = plt.subplots(figsize=(9.5, 4.2))
c = E.curva_beneficio(y, p, R, np.linspace(0.75, 0.995, 200))
ax.plot(c["umbral"], c["beneficio_neto_C"] / 1000, color=G.SERIES[0])
ax.axhline(0, color=G.TEXTO_2, lw=1)
ax.axvline(t_star, color=G.TEXTO_2, lw=1, ls="--"); ax.text(t_star + 0.003, 2, f"t* = {t_star:.2f}", color=G.TEXTO_2)
opt = E.mejor_umbral(y, p, R)
ax.scatter([opt["umbral"]], [opt["beneficio_neto_C"] / 1000], color=G.SERIES[0], s=60, edgecolor="white", linewidth=2, zorder=5)
ax.set_xlabel("Umbral de probabilidad para verificar antes de despachar")
ax.set_ylabel("Beneficio neto (miles de despachos)")
ax.set_title(f"{mejor}: el beneficio es máximo cerca del umbral teórico (R = 10 C)")
G.guardar(fig, "09_curva_beneficio")
pd.Series(opt)
""",
"""
lift = E.lift_por_decil(y, p)
lift.to_csv(TABLAS / "lift_deciles.csv", index=False)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.bar(lift["decil"].astype(str), lift["mean"], color=G.SERIES[0], width=0.6)
for i, v in enumerate(lift["mean"]):
    ax.text(i, v + 0.015, f"{v:.0%}", ha="center", fontsize=9)
ax.axhline(y.mean(), color=G.TEXTO_2, lw=1, ls="--"); ax.text(9.4, y.mean() + 0.02, "promedio", color=G.TEXTO_2, ha="right")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.set_ylim(0, 1.08); ax.grid(axis="x", visible=False)
ax.set_xlabel("Decil de probabilidad (1 = mayor probabilidad de no requerir unidad)")
ax.set_title("En el 10% de reportes con mayor puntaje, casi todos eran innecesarios")
G.guardar(fig, "10_lift_deciles")
lift
""",
"""
gan = E.ganancia_acumulada(y, p)
gan.to_csv(TABLAS / "ganancia_acumulada.csv", index=False)
fig, ax = plt.subplots(figsize=(7.5, 5))
ax.plot([0] + list(gan["pct_poblacion"]), [0] + list(gan["pct_capturado"]), color=G.SERIES[0], marker="o", markersize=5, label=mejor)
ax.plot([0, 1], [0, 1], color=G.TEXTO_2, lw=1, ls="--", label="Selección al azar")
fila3 = gan.iloc[2]
ax.annotate(f"30% de los reportes con mayor puntaje\\ncontiene {fila3['pct_capturado']:.0%} de los innecesarios",
            (fila3["pct_poblacion"], fila3["pct_capturado"]), xytext=(0.42, 0.25), fontsize=9.5,
            arrowprops=dict(arrowstyle="-", color=G.TEXTO_2))
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1)); ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("% de reportes revisados (de mayor a menor probabilidad)"); ax.set_ylabel("% de reportes innecesarios capturados")
ax.set_title("Curva de ganancia acumulada")
ax.legend(loc="lower right")
G.guardar(fig, "12_ganancia_acumulada")
gan
""",
"""md:
## Sensibilidad a los supuestos de costo
""",
"""
sens = E.sensibilidad(y, p, Rs=(5, 10, 20, 50))
sens.to_csv(TABLAS / "sensibilidad.csv", index=False)
sens.style.format({"umbral": "{:.3f}", "pct_innecesarios_evitados": "{:.1%}", "pct_reales_retrasadas": "{:.2%}",
                   "despachos_evitados": "{:,.0f}", "emergencias_retrasadas": "{:,.0f}", "beneficio_neto_C": "{:,.0f}"})
""",
"""md:
## Validación de negocio: ¿qué tipo de reporte detecta el modelo?
""",
"""
from sklearn.metrics import roc_auc_score
sub = {c: roc_auc_score(pred.loc[pred["clase"].isin(["AFIRMATIVO", c]), "clase"] == c,
                        pred.loc[pred["clase"].isin(["AFIRMATIVO", c]), mejor]) for c in ["DUPLICADO", "NO_CONFIRMADO"]}
marcados = pred[pred[mejor] >= t_star]
composicion = marcados["clase"].value_counts(normalize=True)
pd.DataFrame({"ROC-AUC contra afirmativos": sub}).round(3), composicion.round(3)
""",
"""md:
## Experimento de fuga

Mismo LightGBM, agregando `clas_con_f_alarma` y la duración del folio (cierre − creación).
""",
"""
import modelos as M
import lightgbm as lgb
from variables import CAT, NUM
from sklearn.metrics import average_precision_score
b = pd.read_parquet(Path.cwd().parent / "data" / "processed" / "c5_modelo.parquet")
b["duracion_min"] = (b["cierre"] - b["creacion"]).dt.total_seconds() / 60
b["clas_con_f_alarma"] = b["clas_con_f_alarma"].astype(str)
cols = NUM + CAT + ["clas_con_f_alarma", "duracion_min"]
ent, prueba = b[b["particion"] != "test"], b[b["particion"] == "test"]
def X(d):
    x = d[cols].copy()
    for c in CAT + ["clas_con_f_alarma"]:
        x[c] = pd.Categorical(x[c], categories=sorted(ent[c].astype(str).unique()))
    return x
seleccion = pd.read_csv(TABLAS / "seleccion_hiperparametros.csv")
fuga = lgb.LGBMClassifier(n_estimators=600, num_leaves=31, min_child_samples=200, learning_rate=0.05, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1).fit(X(ent), ent["y"])
pf = fuga.predict_proba(X(prueba))[:, 1]
exp_fuga = pd.DataFrame({
    "ROC-AUC": [roc_auc_score(y, p), roc_auc_score(prueba["y"], pf)],
    "PR-AUC": [average_precision_score(y, p), average_precision_score(prueba["y"], pf)],
}, index=[f"{mejor} (sin fugas)", "LightGBM + columnas de cierre (CON FUGA)"])
exp_fuga.to_csv(TABLAS / "experimento_fuga.csv")
exp_fuga.round(3)
""",
"""md:
## Fase 6 · Despliegue y monitoreo

**Cómo se usaría:** cada reporte que entra al sistema del C5 pasa por el modelo (milisegundos). Si la probabilidad de no
requerir unidad supera el umbral, la pantalla del operador muestra el aviso *"posible duplicado/no confirmado: verificar"*
junto con el reporte previo más cercano. El operador decide; el modelo solo ordena la cola.

**Qué monitorear cada mes:** la tasa de cada código de cierre, la proporción de reportes marcados, la precisión entre
los marcados y la tasa de emergencias reales retrasadas. Si esta última supera el límite acordado, se sube el umbral o
se reentrena. La gráfica siguiente es ese tablero aplicado a los ocho meses de test.
""",
"""
pred["mes"] = pred["creacion"].dt.to_period("M").dt.to_timestamp()
pred["marcado"] = pred[mejor] >= t_star
mon = pred.groupby("mes").apply(lambda d: pd.Series({
    "% marcados": d["marcado"].mean(),
    "precisión entre marcados": d.loc[d["marcado"], "y"].mean(),
    "% reales retrasadas": (d["marcado"] & (d["y"] == 0)).sum() / (d["y"] == 0).sum(),
}), include_groups=False)
mon.to_csv(TABLAS / "monitoreo_mensual_test.csv")
fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
for ax, col, i in zip(axes, mon.columns, [0, 1, 2]):
    ax.plot(mon.index, mon[col], color=G.SERIES[i], marker="o", markersize=4)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1, decimals=0 if mon[col].max() > 0.1 else 1))
    ax.set_title(col, fontsize=11); ax.tick_params(axis="x", rotation=45)
    ax.set_ylim(0, max(mon[col].max() * 1.25, 0.01))
fig.suptitle("El desempeño se mantiene estable mes a mes en el periodo de prueba", x=0.01, ha="left", fontweight="bold")
fig.tight_layout()
G.guardar(fig, "11_monitoreo_mensual")
mon.round(4)
""",
"""
resumen = {
    "modelo": mejor, "R": R, "t_star": t_star, "reportes_test": int(len(pred)),
    "meses_test": int(pred["mes"].nunique()),
    **{k: (float(v) if isinstance(v, (np.floating, float)) else int(v)) for k, v in E.beneficio(y, p, t_star, R).items()},
    "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
    "auc_dup_vs_afirm": float(sub["DUPLICADO"]), "auc_nc_vs_afirm": float(sub["NO_CONFIRMADO"]),
    "composicion_marcados": {k: float(v) for k, v in composicion.items()},
    "umbral_optimo_empirico": float(opt["umbral"]), "beneficio_optimo_empirico": float(opt["beneficio_neto_C"]),
}
(TABLAS / "resumen_resultados.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1))
resumen
""",
])
print("ok")
