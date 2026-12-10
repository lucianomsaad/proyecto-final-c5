"""Evaluación técnica y de negocio.

Decisión: si el modelo marca un reporte como 'no requiere unidad nueva' (p >= umbral), el C5 lo verifica
(cámara, devolución de llamada, liga con el reporte original) antes de despachar.

Unidades: C = costo de un despacho innecesario (se normaliza a 1).
          R = costo de retrasar una emergencia real, en múltiplos de C.
Línea base (hoy): despachar todo -> beneficio 0.
  TP (no requería unidad y se verificó): +C  (despacho evitado)
  FP (sí era real y se retrasó):         -R
  FN, TN: 0 respecto a hoy.
Umbral óptimo teórico: t* = R / (C + R).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def umbral_teorico(R: float, C: float = 1.0) -> float:
    return R / (C + R)


def metricas(y, p, umbral: float = 0.5) -> dict:
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
        "F1": f1_score(y, pred), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def beneficio(y, p, umbral: float, R: float, C: float = 1.0) -> dict:
    y = np.asarray(y)
    marca = np.asarray(p) >= umbral
    tp = int((marca & (y == 1)).sum())
    fp = int((marca & (y == 0)).sum())
    return {
        "umbral": umbral, "despachos_evitados": tp, "emergencias_retrasadas": fp,
        "pct_innecesarios_evitados": tp / max((y == 1).sum(), 1),
        "pct_reales_retrasadas": fp / max((y == 0).sum(), 1),
        "beneficio_neto_C": C * tp - R * fp,
    }


def curva_beneficio(y, p, R: float, umbrales=None) -> pd.DataFrame:
    umbrales = np.linspace(0.5, 0.995, 100) if umbrales is None else umbrales
    return pd.DataFrame([beneficio(y, p, t, R) for t in umbrales])


def mejor_umbral(y, p, R: float, max_pct_retrasadas: float | None = None) -> dict:
    """Umbral que maximiza el beneficio, opcionalmente con tope a la tasa de emergencias retrasadas."""
    c = curva_beneficio(y, p, R, np.linspace(0.3, 0.999, 300))
    if max_pct_retrasadas is not None:
        c = c[c["pct_reales_retrasadas"] <= max_pct_retrasadas]
    return c.loc[c["beneficio_neto_C"].idxmax()].to_dict()


def lift_por_decil(y, p) -> pd.DataFrame:
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    d["decil"] = pd.qcut(d["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    g = d.groupby("decil", observed=True)["y"].agg(["mean", "size"])
    g["lift"] = g["mean"] / d["y"].mean()
    return g.reset_index()


def sensibilidad(y, p, Rs=(5, 10, 20, 50)) -> pd.DataFrame:
    filas = []
    for R in Rs:
        t = umbral_teorico(R)
        b = beneficio(y, p, t, R)
        filas.append({"R (veces C)": R, **b})
    return pd.DataFrame(filas)


def ganancia_acumulada(y, p) -> pd.DataFrame:
    """Curva de ganancia acumulada por decil (capítulo 4 del curso): % de la población revisada vs. % de positivos capturados."""
    d = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).sort_values("p", ascending=False)
    d["decil"] = pd.qcut(np.arange(len(d)), 10, labels=range(1, 11))
    g = d.groupby("decil", observed=True)["y"].agg(["sum", "size"])
    g["pct_poblacion"] = g["size"].cumsum() / len(d)
    g["pct_capturado"] = g["sum"].cumsum() / d["y"].sum()
    g["lift_acumulado"] = g["pct_capturado"] / g["pct_poblacion"]
    return g.reset_index()
