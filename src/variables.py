"""Variable objetivo, partición en el tiempo y variables conocidas al momento de recibir el reporte.

Regla de oro: cada variable de un reporte usa solo información disponible en su hora de creación.
- Reportes previos: solo reportes creados ANTES (sin mirar su código de cierre, que aún no se conoce).
- Historial de zona: tasas de meses ANTERIORES al mes del reporte.
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PROC = RAIZ / "data" / "processed"

INICIO = pd.Timestamp("2021-01-01")
CORTE_VALID = pd.Timestamp("2023-01-01")
CORTE_TEST = pd.Timestamp("2023-07-01")
FIN_PRIOR = pd.Timestamp("2022-01-01")  # el suavizado usa solo 2021 (entrenamiento del primer pliegue)

CAT = ["tipo_incidente_c4", "incidente_c4", "tipo_entrada", "origen_grupo", "alcaldia_inicio"]
NUM = [
    "hora", "dia_semana_num", "mes", "fin_semana", "madrugada", "festivo", "latitud", "longitud",
    "dist_prev_m", "min_prev", "n_250m_10min", "n_250m_30min", "n_500m_60min", "n_1km_60min",
    "n_mismo_tipo_500m_60min", "carga_ciudad_60min",
    "zona_tasa_dup", "zona_tasa_nc", "zona_tasa_afirm", "zona_volumen", "alc_tasa_nc", "alc_tasa_dup",
]
# Columnas que solo existen después del evento: prohibidas en el modelo
FUGAS = ["codigo_cierre", "fecha_cierre", "hora_cierre", "cierre", "alcaldia_cierre", "clas_con_f_alarma"]


def objetivo(df: pd.DataFrame) -> pd.DataFrame:
    """y = 1 si el reporte NO requería una unidad nueva (duplicado, falso o negativo); 0 si fue afirmativo.
    Se excluyen los informativos (I). F y N se juntan porque el C5 dejó de usar N en 2021."""
    df = df[df["codigo_cierre"].isin(["A", "D", "F", "N"])].copy()
    df["clase"] = df["codigo_cierre"].map({"A": "AFIRMATIVO", "D": "DUPLICADO", "F": "NO_CONFIRMADO", "N": "NO_CONFIRMADO"})
    df["y"] = (df["clase"] != "AFIRMATIVO").astype(int)
    return df


def _festivos(anios) -> set:
    fechas = set()
    for a in anios:
        def n_lunes(mes, n, a=a):
            d = pd.Timestamp(a, mes, 1)
            primero = d + pd.Timedelta(days=(0 - d.weekday()) % 7)
            return primero + pd.Timedelta(weeks=n - 1)
        fechas |= {pd.Timestamp(a, 1, 1), n_lunes(2, 1), n_lunes(3, 3), pd.Timestamp(a, 5, 1),
                   pd.Timestamp(a, 9, 16), n_lunes(11, 3), pd.Timestamp(a, 12, 25), pd.Timestamp(a, 12, 12)}
    return {f.date() for f in fechas}


def variables_tiempo(df: pd.DataFrame) -> pd.DataFrame:
    c = df["creacion"]
    df["hora"] = c.dt.hour + c.dt.minute / 60
    df["dia_semana_num"] = c.dt.day_of_week
    df["mes"] = c.dt.month
    df["fin_semana"] = (c.dt.day_of_week >= 5).astype(int)
    df["madrugada"] = c.dt.hour.between(0, 5).astype(int)
    fest = _festivos(range(c.dt.year.min(), c.dt.year.max() + 1))
    df["festivo"] = c.dt.date.isin(fest).astype(int)
    return df


def variables_categoricas(df: pd.DataFrame) -> pd.DataFrame:
    o = df["origen_folio"]
    df["origen_grupo"] = np.select([o == "C5", o.str.startswith("C2")], ["C5", "C2_REGIONAL"], "ALCALDIA_U_OTRO")
    for c in CAT:
        df[c] = df[c].fillna("SIN_DATO").astype(str)
    return df


def variables_reportes_previos(df: pd.DataFrame, max_lags: int = 200) -> pd.DataFrame:
    """Cuenta reportes previos cercanos en tiempo y espacio. Requiere df ordenado por 'creacion'.
    Usa TODOS los reportes recibidos (de cualquier código), porque al recibir una llamada el operador
    sí sabe qué otras llamadas entraron antes, aunque no sepa cómo se cerrarán."""
    t = df["creacion"].values.astype("datetime64[s]").astype(np.int64)
    la, lo = np.radians(df["latitud"].values), np.radians(df["longitud"].values)
    tipo = pd.factorize(df["incidente_c4"])[0]
    n = len(df)
    dist_min = np.full(n, np.inf)
    min_prev = np.full(n, np.inf)
    cont = {k: np.zeros(n) for k in ["n_250m_10min", "n_250m_30min", "n_500m_60min", "n_1km_60min",
                                     "n_mismo_tipo_500m_60min", "carga_ciudad_60min"]}
    for k in range(1, max_lags + 1):
        dt = (t[k:] - t[:-k]) / 60.0
        if dt.min() > 60:
            break
        a = np.sin((la[k:] - la[:-k]) / 2) ** 2 + np.cos(la[k:]) * np.cos(la[:-k]) * np.sin((lo[k:] - lo[:-k]) / 2) ** 2
        d = 2 * 6_371_000 * np.arcsin(np.sqrt(a))
        d = np.where(np.isfinite(d), d, np.inf)
        en60 = dt <= 60
        mejor = en60 & (d < dist_min[k:])
        dist_min[k:] = np.where(mejor, d, dist_min[k:])
        min_prev[k:] = np.where(mejor, dt, min_prev[k:])
        cont["n_250m_10min"][k:] += (dt <= 10) & (d <= 250)
        cont["n_250m_30min"][k:] += (dt <= 30) & (d <= 250)
        cont["n_500m_60min"][k:] += en60 & (d <= 500)
        cont["n_1km_60min"][k:] += en60 & (d <= 1000)
        cont["n_mismo_tipo_500m_60min"][k:] += en60 & (d <= 500) & (tipo[k:] == tipo[:-k])
        cont["carga_ciudad_60min"][k:] += en60
    # Sin reporte previo en 60 min: se codifica como 'muy lejos'
    df["dist_prev_m"] = np.where(np.isfinite(dist_min), dist_min, 50_000)
    df["min_prev"] = np.where(np.isfinite(min_prev), min_prev, 120)
    for k, v in cont.items():
        df[k] = v
    return df


def variables_historial(df: pd.DataFrame, celda_grados: float = 0.0045, prior: float = 50.0) -> pd.DataFrame:
    """Tasas de duplicado / no confirmado / afirmativo por celda (~500 m) y por alcaldía, usando solo
    meses anteriores (suavizadas hacia la tasa global con 'prior' reportes ficticios)."""
    df["celda"] = ((df["latitud"] // celda_grados).astype("Int64").astype(str) + "_" +
                   (df["longitud"] // celda_grados).astype("Int64").astype(str))
    df["periodo"] = df["creacion"].dt.to_period("M")
    meses = sorted(df["periodo"].unique())

    def tasas(clave, nombres):
        g = (df.assign(dup=(df["clase"] == "DUPLICADO").astype(int), nc=(df["clase"] == "NO_CONFIRMADO").astype(int),
                       afirm=(df["clase"] == "AFIRMATIVO").astype(int))
               .groupby([clave, "periodo"])[["dup", "nc", "afirm"]].sum())
        g["tot"] = g.sum(axis=1)
        g = g.unstack("periodo", fill_value=0)
        # acumulado hasta el mes anterior
        acum = {c: g[c].reindex(columns=meses, fill_value=0).cumsum(axis=1).shift(1, axis=1).fillna(0) for c in ["dup", "nc", "afirm", "tot"]}
        largo = {c: acum[c].stack().rename(c) for c in acum}
        h = pd.concat(largo.values(), axis=1).reset_index()
        h.columns = [clave, "periodo", "dup", "nc", "afirm", "tot"]
        base = df.loc[df["creacion"] < FIN_PRIOR, "clase"]  # solo datos de entrenamiento, sin fuga
        glob = {c: (base == v).mean() for c, v in [("dup", "DUPLICADO"), ("nc", "NO_CONFIRMADO"), ("afirm", "AFIRMATIVO")]}
        for c in ["dup", "nc", "afirm"]:
            h[c] = (h[c] + prior * glob[c]) / (h["tot"] + prior)
        h = h.rename(columns=dict(zip(["dup", "nc", "afirm", "tot"], nombres)))
        return h

    hz = tasas("celda", ["zona_tasa_dup", "zona_tasa_nc", "zona_tasa_afirm", "zona_volumen"])
    ha = tasas("alcaldia_inicio", ["alc_tasa_dup", "alc_tasa_nc", "alc_tasa_afirm", "alc_volumen"])[
        ["alcaldia_inicio", "periodo", "alc_tasa_dup", "alc_tasa_nc"]]
    df = df.merge(hz, on=["celda", "periodo"], how="left").merge(ha, on=["alcaldia_inicio", "periodo"], how="left")
    return df


def particion(df: pd.DataFrame) -> pd.Series:
    return pd.Series(np.select([df["creacion"] < CORTE_VALID, df["creacion"] < CORTE_TEST],
                               ["train", "valid"], "test"), index=df.index)


def construir_base_modelo() -> pd.DataFrame:
    df = pd.read_parquet(PROC / "c5_limpio.parquet")
    # Reportes previos se calculan con toda la secuencia (incluye I y los de fines de 2020 como contexto)
    df = df[df["creacion"] >= INICIO - pd.Timedelta(days=1)].sort_values("creacion").reset_index(drop=True)
    df = variables_reportes_previos(df)
    df = df[df["creacion"] >= INICIO]
    df = objetivo(df)
    df = variables_tiempo(df)
    df = variables_categoricas(df)
    df = variables_historial(df)
    df["particion"] = particion(df)
    # el historial del primer mes no tiene pasado: queda en la tasa global gracias al suavizado
    cols = ["folio", "creacion", "clase", "y", "particion", *CAT, *NUM, "clas_con_f_alarma", "cierre"]
    out = df[cols].reset_index(drop=True)
    out.to_parquet(PROC / "c5_modelo.parquet", index=False)
    return out


if __name__ == "__main__":
    b = construir_base_modelo()
    print(b.groupby("particion").agg(n=("y", "size"), tasa_y=("y", "mean"), desde=("creacion", "min"), hasta=("creacion", "max")))
