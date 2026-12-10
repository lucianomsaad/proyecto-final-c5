"""Descarga los CSV oficiales del portal de datos abiertos de la CDMX a data/raw/.

Uso: uv run python scripts/descargar_datos.py
Los archivos pesan ~100-120 MB cada uno, por eso no se suben al repositorio.
"""

import urllib.request
from pathlib import Path

BASE = "https://archivo.datos.cdmx.gob.mx/C5/incidentes_viales/"
ARCHIVOS = ["inViales_2019_2021.csv", "inViales_2022_2024.csv"]
DESTINO = Path(__file__).resolve().parents[1] / "data" / "raw"

if __name__ == "__main__":
    DESTINO.mkdir(parents=True, exist_ok=True)
    for f in ARCHIVOS:
        ruta = DESTINO / f
        if ruta.exists() or (DESTINO / f"{f}.gz").exists():
            print(f"ya existe: {ruta.name}")
            continue
        print(f"descargando {f} ...")
        urllib.request.urlretrieve(BASE + f, ruta)
        print(f"  {ruta.stat().st_size / 1e6:.0f} MB")
