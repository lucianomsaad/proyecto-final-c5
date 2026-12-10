"""Fase 4 · Validación cruzada en el tiempo, líneas base y calibración.

Complementa a modelos.py. Por qué existe:
- La selección original usaba un solo bloque de validación (ene-jun 2023). Aquí cada configuración se califica en
  3 pliegues de ventana creciente (validación cruzada temporal, como TimeSeriesSplit pero por fechas), así que
  tenemos un promedio y una desviación estándar en lugar de un solo número.
- No se usa K-fold estratificado al azar: con datos en el tiempo, un pliegue al azar entrena con reportes del futuro
  y, además, rompe las variables de "reportes previos cercanos" (el reporte previo quedaría en otro pliegue).
  La proporción de clases ya es estable en el tiempo (63-65% de y=1), así que estratificar no hace falta.
- Líneas base: un clasificador que no aprende nada y una regla de una sola variable (distancia al reporte previo).
  Un modelo solo se justifica si les gana.
- Calibración: el umbral t* = R/(C+R) solo es correcto si las probabilidades están calibradas.

Ningún pliegue toca el periodo de prueba (jul-2023 a feb-2024).
"""

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import evaluacion as E
import modelos as M
from variables import CAT, NUM

X = NUM + CAT
R_BASE = 10
T_STAR = E.umbral_teorico(R_BASE)

# Ventana creciente: entrena con todo lo anterior al corte y valida con los 6 meses siguientes.
# El último pliegue (train 2021-2022, valid ene-jun 2023) es el mismo bloque de validación original.
CORTES = ("2022-01-01", "2022-07-01", "2023-01-01")
MESES_VALID = 6


def pliegues_temporales(df: pd.DataFrame, cortes=CORTES, meses=MESES_VALID):
    for c in cortes:
        ini = pd.Timestamp(c)
        fin = ini + pd.DateOffset(months=meses)
        tr = df[df["creacion"] < ini]
        va = df[(df["creacion"] >= ini) & (df["creacion"] < fin)]
        yield f"{ini:%Y-%m} a {fin - pd.DateOffset(days=1):%Y-%m}", tr, va


def resumen_pliegues(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{"pliegue": e, "registros_train": len(tr), "registros_valid": len(va),
                          "pct_y1_train": tr["y"].mean(), "pct_y1_valid": va["y"].mean()}
                         for e, tr, va in pliegues_temporales(df)])


def _calificar(y, p) -> dict:
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p),
            "beneficio_t*": E.beneficio(y, p, T_STAR, R_BASE)["beneficio_neto_C"]}


# ------------------------------------------------------------------------------------------ líneas base
def lineas_base(df: pd.DataFrame) -> pd.DataFrame:
    """Puntajes que no requieren entrenar (o casi): sirven de piso para los modelos."""
    filas = []
    for etq, tr, va in pliegues_temporales(df):
        prev = tr["y"].mean()
        dist = va["dist_prev_m"].replace([np.inf, -np.inf], np.nan).fillna(1e7)
        puntajes = {
            "Sin modelo (proporción de clases)": np.full(len(va), prev),
            "Regla: menor distancia al reporte previo": -dist.to_numpy(),
            "Regla: reportes previos a 250 m (30 min)": va["n_250m_30min"].fillna(0).to_numpy(),
        }
        for nombre, s in puntajes.items():
            fila = {"modelo": nombre, "pliegue": etq,
                    "PR-AUC": average_precision_score(va["y"], s), "ROC-AUC": roc_auc_score(va["y"], s)}
            filas.append(fila)
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------------------ candidatos
def candidatos_cv() -> dict:
    """Mallas más amplias que las originales: cada modelo mueve al menos dos hiperparámetros."""
    lin, arb = M.preproc_lineal, M.preproc_arbol
    return {
        "Regresión logística": [
            ({"C": c, "class_weight": w},
             Pipeline([("prep", lin()), ("clf", LogisticRegression(C=c, class_weight=w, max_iter=2000))]))
            for c in (0.01, 0.1, 1.0) for w in (None, "balanced")],
        "Árbol de decisión": [
            ({"max_depth": d, "min_samples_leaf": h},
             Pipeline([("prep", arb()), ("clf", DecisionTreeClassifier(
                 max_depth=d, min_samples_leaf=h, random_state=M.SEED))]))
            for d in (8, 12, 16) for h in (50, 200, 1000)],
        "Random forest": [
            ({"max_depth": d, "max_features": f},
             Pipeline([("prep", arb()), ("clf", RandomForestClassifier(
                 n_estimators=150, max_depth=d, min_samples_leaf=20, max_features=f, n_jobs=-1,
                 random_state=M.SEED))]))
            for d in (14, 20) for f in (0.3, 0.5)],
    }


def cv_sklearn(df: pd.DataFrame, n_muestra_rf: int | None = 150_000, solo=None) -> pd.DataFrame:
    filas = []
    for nombre, configs in candidatos_cv().items():
        if solo and nombre not in solo:
            continue
        for params, pipe in configs:
            for etq, tr, va in pliegues_temporales(df):
                t0 = time.time()
                datos = M.muestra(tr, n_muestra_rf) if (nombre == "Random forest" and n_muestra_rf) else tr
                m = clone(pipe).fit(datos[X], datos["y"])
                p = m.predict_proba(va[X])[:, 1]
                filas.append({"modelo": nombre, "config": str(params), "pliegue": etq,
                              **_calificar(va["y"], p), "segundos": round(time.time() - t0, 1)})
    return pd.DataFrame(filas)


def cv_lgb(df: pd.DataFrame, grid=None) -> pd.DataFrame:
    grid = grid or [{"num_leaves": nl, "min_child_samples": mc, "learning_rate": 0.05}
                    for nl in (31, 63, 127) for mc in (50, 200)]
    filas = []
    for g in grid:
        for etq, tr, va in pliegues_temporales(df):
            t0 = time.time()
            cats = {c: pd.Categorical(tr[c]).categories for c in CAT}
            m = lgb.LGBMClassifier(n_estimators=2000, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   random_state=M.SEED, verbose=-1, **g)
            m.fit(M.a_lgb(tr, cats), tr["y"], eval_set=[(M.a_lgb(va, cats), va["y"])],
                  eval_metric="average_precision", callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict_proba(M.a_lgb(va, cats))[:, 1]
            filas.append({"modelo": "LightGBM", "config": str(g), "pliegue": etq, "n_estimators": m.best_iteration_,
                          **_calificar(va["y"], p), "segundos": round(time.time() - t0, 1)})
    return pd.DataFrame(filas)


def resumir_cv(cv: pd.DataFrame) -> pd.DataFrame:
    """Media y desviación estándar por configuración; ordena por PR-AUC promedio."""
    agg = {"PR-AUC": ["mean", "std"], "ROC-AUC": ["mean", "std"], "Brier": "mean", "beneficio_t*": "mean"}
    if "n_estimators" in cv:
        agg["n_estimators"] = "mean"
    r = cv.groupby(["modelo", "config"], sort=False).agg(agg)
    r.columns = [f"{a} {b}" if b not in ("mean",) else a for a, b in r.columns]
    r = r.rename(columns={"PR-AUC std": "PR-AUC de", "ROC-AUC std": "ROC-AUC de"}).reset_index()
    return r.sort_values(["modelo", "PR-AUC"], ascending=[True, False])


def mejores_por_modelo(resumen: pd.DataFrame) -> pd.DataFrame:
    """La configuración con mayor PR-AUC promedio de cada modelo, de mejor a peor."""
    return (resumen.sort_values("PR-AUC", ascending=False).groupby("modelo", sort=False).head(1)
            .reset_index(drop=True))


def config_elegida(nombre: str, config: str):
    """Devuelve el Pipeline sin entrenar que corresponde a la config ganadora de un modelo sklearn."""
    for params, pipe in candidatos_cv()[nombre]:
        if str(params) == config:
            return pipe
    raise KeyError(f"{nombre}: {config}")


# ------------------------------------------------------------------------------------------ calibración
def calibracion(y, p, n_bins: int = 10) -> tuple[dict, pd.DataFrame]:
    """Brier y error de calibración esperado (ECE). Para t* importa sobre todo la zona alta (p >= 0.8)."""
    y, p = np.asarray(y), np.asarray(p)
    frac, media = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    bins = pd.qcut(p, n_bins, duplicates="drop")
    g = pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin", observed=True).agg(
        n=("y", "size"), p_media=("p", "mean"), y_real=("y", "mean")).reset_index(drop=True)
    ece = float((g["n"] / g["n"].sum() * (g["p_media"] - g["y_real"]).abs()).sum())
    alta = p >= 0.8
    res = {"Brier": brier_score_loss(y, p), "ECE": ece,
           "p_media (p>=0.8)": float(p[alta].mean()) if alta.any() else np.nan,
           "tasa_real (p>=0.8)": float(y[alta].mean()) if alta.any() else np.nan}
    return res, g
