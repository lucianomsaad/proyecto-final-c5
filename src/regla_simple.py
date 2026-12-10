"""Beneficio neto de una regla sin modelo: verificar si hay un reporte previo a menos de d metros.

Misma cuenta que el capítulo 4 del curso (matriz de confusión con costos): +1 por cada reporte
marcado que no requería unidad y -R por cada emergencia real marcada. La distancia d se elige
en validación y se evalúa en prueba.
"""

import pandas as pd

import evaluacion as E
from variables import PROC, RAIZ

R = 10
DISTANCIAS = (5, 10, 25, 50, 100, 150, 250, 500)

if __name__ == "__main__":
    b = pd.read_parquet(PROC / "c5_modelo.parquet")
    va, te = b[b["particion"] == "valid"], b[b["particion"] == "test"]

    def evaluar(df, d):
        marca = (df["dist_prev_m"] <= d).astype(float)
        return E.beneficio(df["y"], marca, 0.5, R)

    mejor = max(DISTANCIAS, key=lambda d: evaluar(va, d)["beneficio_neto_C"])
    res = {"distancia_m": mejor, **evaluar(te, mejor)}
    res.pop("umbral")
    pd.DataFrame([res]).to_csv(RAIZ / "reports" / "tablas" / "regla_simple.csv", index=False)
    print(res)
