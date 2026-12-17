"""Grup analizleri için ortak yardımcılar."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .. import fconfig as C  # noqa: E402

RES = os.path.join(C.RES, "grup")
FIG = os.path.join(C.FIG, "grup")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
COL = {"A": "#2a6f97", "B": "#e07a24", "01": "#2a6f97", "02": "#c44536"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(name):
    p = C.p(name)
    return pd.read_csv(p, dtype={"sequence": str})


def predictions():
    """predictions.csv kilit dosyasında gerçek etiket yoktur; sınıf sekanstan gelir (01→0, 02→1)."""
    p = read("predictions.csv")
    p["y_true"] = p.sequence.map(C.LABEL)
    return p


def save_table(df, uye, name):
    df.to_csv(os.path.join(RES, f"{uye}_{name}.csv"), index=False, float_format="%.6g")
    return df


def save_fig(fig, uye, name):
    p = os.path.join(FIG, f"{uye}_{name}.png")
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p
