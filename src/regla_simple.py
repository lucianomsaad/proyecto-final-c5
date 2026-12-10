"""Beneficio neto de reglas sin modelo, para saber cuánto aporta el modelo.

Misma cuenta que el capítulo 4 del curso (matriz de confusión con costos): +1 por cada reporte
marcado que no requería unidad y -R por cada emergencia real marcada. Se prueban dos familias de
reglas (distancia al reporte previo y número de reportes previos a 250 m); la mejor se elige en
validación y se evalúa en prueba.
"""

import pandas as pd

import evaluacion as E
from variables import PROC, RAIZ

R = 10
REGLAS = {f"reporte previo a {d} m o menos": ("dist_prev_m", "<=", d) for d in (0, 1, 2, 3, 5, 10, 25, 50, 100)}
REGLAS |= {f"{k} o más reportes a 250 m en {m} min": (f"n_250m_{m}min", ">=", k) for m in (10, 30) for k in range(1, 13)}


def evaluar(df, regla):
    columna, op, corte = regla
    marca = df[columna] <= corte if op == "<=" else df[columna] >= corte
    return E.beneficio(df["y"], marca.astype(float), 0.5, R)


if __name__ == "__main__":
    b = pd.read_parquet(PROC / "c5_modelo.parquet")
    va, te = b[b["particion"] == "valid"], b[b["particion"] == "test"]
    mejor = max(REGLAS, key=lambda n: evaluar(va, REGLAS[n])["beneficio_neto_C"])
    res = {"regla": mejor, **evaluar(te, REGLAS[mejor])}
    res.pop("umbral")
    pd.DataFrame([res]).to_csv(RAIZ / "reports" / "tablas" / "regla_simple.csv", index=False)
    print(res)
