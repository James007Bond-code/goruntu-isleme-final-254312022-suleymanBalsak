"""Aslıhan Semiz Varlı – Çekirdek kararından kare kararına: oylama eğrisi, hata dengesi, iz örtüşmesi."""
import os

import numpy as np
import pandas as pd

from .. import fconfig as C
from .ortak import COL, plt, predictions, read, save_fig, save_table

UYE = "aslihan"
AD = "Aslıhan Semiz Varlı"
KONU = "Tek çekirdek sınıflandırması, kare oylaması ve iz örtüşmesinin (B4) yorumu"
SORULAR = [
    "Tek çekirdek %60–80 doğrulukla sınıflanırken kare oylaması neden %100'e çıkıyor? Kaç çekirdek yeterli?",
    "Hatalar dengeli mi? Hangi sekansın çekirdekleri diğerine daha çok benziyor?",
    "Test izlerinin geliştirmede de görülmesi sonuçları ne kadar iyimser yapıyor olabilir? Nasıl önlenirdi?",
]
K = (1, 2, 3, 5, 7, 9, 15)   # en az 15 çekirdekli karelerde her k aynı kare kümesiyle karşılaştırılır


def vote_curve(cp, reps=300, seed=C.SEED):
    """Her karede k çekirdek rastgele seçilir (yerine koymadan), çoğunluk oyu (eşitlikte 0) → kare doğruluğu."""
    rng = np.random.default_rng(seed)
    out = []
    for (g, s, fr), d in cp.groupby(["group", "sequence", "frame"]):
        yp, yt = d.y_pred.to_numpy(), d.y_true.iloc[0]
        if len(yp) < max(K):
            continue
        for k in K:
            acc = np.mean([(lambda v: int(v.sum() * 2 > len(v)))(rng.choice(yp, k, replace=False)) == yt for _ in range(reps)])
            out.append({"group": g, "sequence": s, "frame": fr, "k": k, "dogru_orani": acc})
    return pd.DataFrame(out)


def analiz():
    p = predictions()
    rows = []
    for exp in ("D07", "D11"):
        for m in ("A", "B"):
            cp = p[(p.experiment == exp) & (p.method == m) & (p.unit == "cekirdek")]
            vc = vote_curve(cp)
            vc["method"], vc["experiment"] = m, exp
            rows.append(vc)
    vc = pd.concat(rows)
    curve = vc.groupby(["experiment", "method", "group", "k"]).dogru_orani.mean().reset_index()
    save_table(curve, UYE, "oylama_egrisi")

    cell = p[(p.unit == "cekirdek") & p.experiment.isin(["D07", "D11"])]
    bal = cell.groupby(["experiment", "method", "group", "sequence"]).apply(
        lambda d: pd.Series({"n": len(d), "dogru": (d.y_pred == d.y_true).mean()}), include_groups=False).reset_index()
    save_table(bal, UYE, "sekans_basina_dogruluk")

    sub = read(os.path.join("results", "b4_d07_subsets.csv"))
    seen = read(os.path.join("results", "b4_test_tracks_in_dev.csv"))
    save_table(sub[["method", "alt_kume", "n", "accuracy", "balanced_accuracy"]], UYE, "iz_alt_kumeleri")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for m in ("A", "B"):
        for exp, ls in (("D07", "-"), ("D11", "--")):
            d = curve[(curve.method == m) & (curve.experiment == exp) & (curve.group == "test")]
            ax[0].plot(d.k, d.dogru_orani, ls, marker="o", ms=3, color=COL[m], label=f"{m} – {exp}")
    ax[0].set(xlabel="karede oylamaya katılan çekirdek sayısı (k)", ylabel="kare doğruluğu (test)", ylim=(.4, 1.02),
              title="Oylama eğrisi"); ax[0].set_xscale("log"); ax[0].set_xticks(K, [str(k) for k in K])
    ax[0].legend(frameon=False, fontsize=8)
    d = bal[(bal.experiment == "D07") & (bal.group == "test")]
    lab = [f"{r.method}-{r.sequence}" for r in d.itertuples()]
    ax[1].bar(lab, d.dogru, color=[COL[r.method] for r in d.itertuples()])
    ax[1].set(ylabel="çekirdek doğruluğu (D07, test)", ylim=(0, 1), title="Sekansa göre hata dengesi")
    f = save_fig(fig, UYE, "oylama")
    return {"oylama": curve, "denge": bal, "iz": sub, "iz_gorulme": seen, "sekil": [f]}
