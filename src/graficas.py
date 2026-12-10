"""Estilo común de las gráficas del proyecto (paleta validada, marcas delgadas, rejilla discreta)."""

from pathlib import Path

import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
FIG = RAIZ / "reports" / "figures"

TEXTO, TEXTO_2, REJILLA = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR_CLASE = {"AFIRMATIVO": SERIES[0], "DUPLICADO": SERIES[1], "NO_CONFIRMADO": SERIES[2]}
ETIQUETA_CLASE = {"AFIRMATIVO": "Afirmativo", "DUPLICADO": "Duplicado", "NO_CONFIRMADO": "No confirmado (falso o negativo)"}


def estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10.5, "axes.titlesize": 12.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": REJILLA, "axes.labelcolor": TEXTO_2, "text.color": TEXTO,
        "xtick.color": TEXTO_2, "ytick.color": TEXTO_2, "axes.grid": True, "grid.color": REJILLA,
        "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
    })


def guardar(fig, nombre):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{nombre}.png", facecolor="white")
