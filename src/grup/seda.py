"""Seda Erten – Segmentasyon hata türleri, son işlemde çekirdek kaybı ve sınır hatası."""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .ortak import plt, read, save_fig, save_table
from .. import fconfig as C

UYE = "seda"
AD = "Seda Erten"
KONU = "A ve B'nin hata türleri (kaçırma, bölünme, birleşme, yanlış pozitif) ve son işlem kararı"
SORULAR = [
    "A'nın en sık hatası hangisi, hangi sekansta yoğunlaşıyor? Galerideki örneklerde ortak görsel özellik ne?",
    "Son işlem (küçük nesne silme + watershed) gerçek çekirdek kaybettiriyor mu? Delik doldurma neden kapatıldı?",
    "Sınır hatası şekil ve doku özniteliklerini ne kadar bozuyor; bu, sınıflandırmayı nasıl etkiler?",
]


def analiz():
    oe = read(os.path.join("results", "object_errors.csv"))
    types = ["eslesen", "kacirma", "bolunme", "birlesme", "yanlis_pozitif"]
    et = oe.groupby(["method", "sequence"])[["n_gt"] + types].sum().reset_index()
    et["kacirma_orani"] = et.kacirma / et.n_gt
    et["bolunme_orani"] = et.bolunme / et.n_gt
    save_table(et, UYE, "hata_turleri")

    fh = read(os.path.join("results", "fill_holes_val.csv"))
    loss = fh.groupby(["method", "fill_holes", "sequence"]).agg(
        tra_n=("tra_n", "sum"), once=("tra_kapsanan_once", "sum"), sonra=("tra_kapsanan_sonra", "sum"),
        MAE=("count_err", lambda e: e.abs().mean()), bias=("count_err", "mean")).reset_index()
    loss["maske_kapsami"] = loss.once / loss.tra_n
    loss["son_islem_kaybi"] = (loss.once - loss.sonra) / loss.tra_n
    save_table(loss, UYE, "cekirdek_kaybi")

    be = read(os.path.join("results", "boundary_error.csv"))
    cols = [c for c in be.columns if c.startswith("rel_")]
    bt = be.groupby(["method", "sequence"]).agg(n=("iou", "size"), iou_medyan=("iou", "median"),
                                                **{f"{c}_medyan": (c, "median") for c in cols}).reset_index()
    save_table(bt, UYE, "sinir_hatasi")

    seg = read("segmentation.csv")
    drift = []
    for (m, s), d in seg.groupby(["method", "sequence"]):
        r = spearmanr(d.frame, d.count_err)
        drift.append({"method": m, "sequence": s, "rho_kare_hata": r.statistic, "p": r.pvalue,
                      "bias": d.count_err.mean()})
    save_table(pd.DataFrame(drift), UYE, "zaman_egilimi")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    lab = [f"{r.method}-{r.sequence}" for r in et.itertuples()]
    bottom = np.zeros(len(et))
    for t, c in zip(types, ("#7aa974", "#c44536", "#e07a24", "#8e6bb3", "#888888")):
        ax[0].bar(lab, et[t], bottom=bottom, color=c, label=t); bottom += et[t].to_numpy()
    ax[0].set(ylabel="GT çekirdeği / nesne", title="Hata türleri (GT bulunan doğrulama + test kareleri)")
    ax[0].legend(frameon=False, fontsize=7)
    sel = loss[loss.fill_holes == C.POST["fill_holes"]]
    x = np.arange(len(sel)); w = .38
    ax[1].bar(x - w / 2, sel.maske_kapsami, w, label="son işlem öncesi", color="#9ab")
    ax[1].bar(x + w / 2, sel.sonra / sel.tra_n, w, label="son işlem sonrası", color="#356")
    ax[1].set_xticks(x, [f"{r.method}-{r.sequence}" for r in sel.itertuples()]); ax[1].set_ylim(0, 1.05)
    ax[1].set(ylabel="kapsanan TRA işareti oranı", title="Son işlemde gerçek çekirdek kaybı (doğrulama)")
    ax[1].legend(frameon=False, fontsize=8)
    f = save_fig(fig, UYE, "hatalar")
    return {"hata_turleri": et, "cekirdek_kaybi": loss, "sinir": bt, "sekil": [f]}

