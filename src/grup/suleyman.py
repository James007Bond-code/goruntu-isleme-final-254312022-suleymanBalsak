"""Süleyman Balsak – A ve B segmentasyonunun eşleştirilmiş karşılaştırması ve işlem süresi."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .ortak import COL, plt, read, save_fig, save_table

UYE = "suleyman"
AD = "Süleyman Balsak"
KONU = "B (U-Net) ile A'nın (M5) segmentasyon ve sayım karşılaştırması; süre"
SORULAR = [
    "Aynı karelerde B'nin sayım hatası A'dan anlamlı olarak küçük mü (eşleştirilmiş test)?",
    "Hangi blokta ve sekansta fark büyüyor? U-Net'in geliştirme blokta çok iyi olması aşırı uyum işareti mi?",
    "B'nin süre avantajı nereden geliyor: çıkarım mı, son işlem mi?",
]


def analiz():
    seg = read("segmentation.csv")
    w = seg.pivot_table(index=["sequence", "frame", "split"], columns="method", values="count_err").reset_index()
    w["absA"], w["absB"] = w.A.abs(), w.B.abs()
    rows = []
    for (g, s), d in list(w.groupby(["split", "sequence"])) + [((g, "hepsi"), d) for g, d in w.groupby("split")]:
        diff = d.absA - d.absB
        try:
            p = wilcoxon(d.absA, d.absB, zero_method="zsplit").pvalue if (diff != 0).any() else np.nan
        except ValueError:
            p = np.nan
        rows.append({"split": g, "sequence": s, "n_kare": len(d), "MAE_A": d.absA.mean(), "MAE_B": d.absB.mean(),
                     "B_daha_iyi": int((diff > 0).sum()), "esit": int((diff == 0).sum()), "A_daha_iyi": int((diff < 0).sum()),
                     "wilcoxon_p": p})
    paired = save_table(pd.DataFrame(rows), UYE, "eslestirilmis_sayim")

    t = seg[seg.split.isin(["val", "test"])].groupby(["method", "split"])[["ms_infer", "ms_post", "ms"]].agg(["mean", "std"])
    t.columns = [f"{a}_{b}" for a, b in t.columns]
    timing = save_table(t.reset_index(), UYE, "sure")

    dice = seg.groupby(["method", "split", "sequence"])[["st_dice", "gt_dice"]].mean().reset_index()
    save_table(dice, UYE, "dice")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for g, mk in (("train", "."), ("val", "s"), ("test", "^")):
        d = w[w.split == g]
        ax[0].scatter(d.absA + np.random.default_rng(0).uniform(-.15, .15, len(d)), d.absB, s=14, marker=mk, alpha=.7,
                      label={"train": "geliştirme", "val": "doğrulama", "test": "test"}[g])
    m = max(w.absA.max(), w.absB.max()) + 1
    ax[0].plot([0, m], [0, m], "k:", lw=1)
    ax[0].set(xlabel="|sayım hatası| A", ylabel="|sayım hatası| B", title="Kare başına eşleştirilmiş hata (köşegen altı: B iyi)")
    ax[0].legend(frameon=False, fontsize=8)
    for mth in ("A", "B"):
        for s, ls in (("01", "-"), ("02", "--")):
            d = seg[(seg.method == mth) & (seg.sequence == s)].set_index("frame").st_dice.reindex(range(92))
            ax[1].plot(d.index, d.values, ls, color=COL[mth], lw=1, label=f"{mth} – {s}")
    ax[1].set(xlabel="kare", ylabel="Dice (ST)", title="ST Dice zaman içinde"); ax[1].legend(frameon=False, fontsize=7, ncol=2)
    f = save_fig(fig, UYE, "karsilastirma")
    return {"eslestirilmis": paired, "sure": timing, "sekil": [f]}
