"""Carga y limpieza básica de la base 'Incidentes viales reportados por C5'.

Fuente oficial: https://datos.cdmx.gob.mx/dataset/incidentes-viales-c5
Archivos usados: inViales_2019_2021.csv e inViales_2022_2024.csv (17 columnas).
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
ARCHIVOS = ["inViales_2019_2021.csv", "inViales_2022_2024.csv"]

# Límites geográficos de la CDMX según el diccionario de datos oficial
LAT_MIN, LAT_MAX = 19.04, 19.60
LON_MIN, LON_MAX = -99.37, -98.92


def _normaliza(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.upper()
    s = s.str.normalize("NFKD").str.encode("ascii", "ignore").str.decode("ascii")
    return s.replace({"NA": pd.NA, "": pd.NA, "NAN": pd.NA})


def cargar_crudos() -> pd.DataFrame:
    """Lee los CSV originales sin filtrar nada."""
    # usa el CSV si existe; si no, la copia comprimida (.csv.gz) incluida en el repositorio
    rutas = [RAW / f if (RAW / f).exists() else RAW / f"{f}.gz" for f in ARCHIVOS]
    partes = [pd.read_csv(r, dtype=str, keep_default_na=False) for r in rutas]
    return pd.concat(partes, ignore_index=True)


def limpiar(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Tipos, fechas, normalización de texto y bitácora de lo que se quitó."""
    bit = {"registros_crudos": len(df)}
    df = df.copy()
    df["creacion"] = pd.to_datetime(df["fecha_creacion"] + " " + df["hora_creacion"], errors="coerce")
    df["cierre"] = pd.to_datetime(df["fecha_cierre"] + " " + df["hora_cierre"], errors="coerce")
    for c in ["tipo_incidente_c4", "incidente_c4", "alcaldia_inicio", "codigo_cierre", "clas_con_f_alarma",
              "tipo_entrada", "alcaldia_cierre", "alcaldia_catalogo", "colonia_catalogo", "dia_semana"]:
        df[c] = _normaliza(df[c])
    df["latitud"] = pd.to_numeric(df["latitud"], errors="coerce")
    df["longitud"] = pd.to_numeric(df["longitud"], errors="coerce")

    bit["sin_fecha_creacion"] = int(df["creacion"].isna().sum())
    df = df[df["creacion"].notna()]

    n = len(df)
    df = df.sort_values("creacion").drop_duplicates("folio", keep="first")
    bit["folios_repetidos_eliminados"] = n - len(df)

    fuera = ~(df["latitud"].between(LAT_MIN, LAT_MAX) & df["longitud"].between(LON_MIN, LON_MAX))
    bit["coordenadas_fuera_cdmx_o_vacias"] = int(fuera.sum())
    df.loc[fuera, ["latitud", "longitud"]] = np.nan

    df["origen_folio"] = df["folio"].str.extract(r"^([A-Z0-9]+)/", expand=False).fillna("OTRO")
    bit["registros_limpios"] = len(df)
    return df.reset_index(drop=True), bit


def construir_parquet() -> dict:
    PROC.mkdir(parents=True, exist_ok=True)
    df, bit = limpiar(cargar_crudos())
    df.to_parquet(PROC / "c5_limpio.parquet", index=False)
    return bit


if __name__ == "__main__":
    print(construir_parquet())
