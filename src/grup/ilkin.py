"""İlkin Urcan – Öznitelikler: tekrar eden bilgi, A/B sıralama uyumu, parlaklık bağımlılığı."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .. import fconfig as C
from .ortak import COL, plt, read, save_fig, save_table

UYE = "ilkin"
AD = "İlkin Urcan"
KONU = "24 özniteliğin ayırt ediciliği, tekrar eden bilgi ve parlaklığa bağımlılık"
SORULAR = [
    "Hangi öznitelik grubu (birinci derece, şekil, doku) sekansları en iyi ayırıyor? A ve B aynı öznitelikleri mi seçti?",
    "Hangi öznitelikler birbirinin tekrarı (|ρ| ≥ 0.90)? Spearman ile erteleme seçimi nasıl değiştirdi?",
    "Kare başına min–maks / CLAHE normalizasyonu neden başarıyı düşürdü? Hangi öznitelikler aslında parlaklığı ölçüyor?",
]
CAT = {**{f: "birinci_derece" for f in C.F_FIRST}, **{f: "sekil" for f in C.F_SHAPE}, **{f: "doku" for f in C.F_TEX}}


def analiz():
    sel = read("selection.csv")
    s24 = sel[sel.level == "cekirdek_24"].copy()
    s24["kategori"] = s24.feature.map(CAT)
    cat = s24.groupby(["method", "kategori"]).agg(fisher_ort=("fisher", "mean"), fisher_maks=("fisher", "max"),
                                                  ilk10_sayisi=("top10", "sum")).reset_index()
    save_table(cat, UYE, "kategori_fisher")

    ra = s24[s24.method == "A"].set_index("feature")
    rb = s24[s24.method == "B"].set_index("feature").reindex(ra.index)
    tau = kendalltau(ra["rank"], rb["rank"])
    top_a, top_b = set(ra[ra.top10].index), set(rb[rb.top10].index)
    uyum = pd.DataFrame([{"kendall_tau": tau.statistic, "p": tau.pvalue, "ilk10_ortak": len(top_a & top_b),
                          "ortak_oznitelikler": " ".join(sorted(top_a & top_b)),
                          "yalniz_A": " ".join(sorted(top_a - top_b)), "yalniz_B": " ".join(sorted(top_b - top_a))}])
    save_table(uyum, UYE, "A_B_siralama_uyumu")

    cells = read("cells.csv")
    dev = cells[cells.split == "train"]
    rows, mats = [], {}
    for m in ("A", "B"):
        X = dev[dev.method == m][C.F_ALL].astype(float)
        rho = pd.DataFrame(spearmanr(X.fillna(X.median()).to_numpy()).statistic, index=C.F_ALL, columns=C.F_ALL)
        mats[m] = rho
        iu = np.triu_indices(len(C.F_ALL), 1)
        for i, j in zip(*iu):
            if abs(rho.iat[i, j]) >= C.SPEARMAN_MAX:
                rows.append({"method": m, "oz1": C.F_ALL[i], "oz2": C.F_ALL[j], "rho": rho.iat[i, j]})
        # parlaklık bağımlılığı: her özniteliğin çekirdek ortalama yoğunluğu ile ilişkisi
        for f in C.F_ALL:
            if f != "mean":
                r = spearmanr(X["mean"], X[f], nan_policy="omit").statistic
                rows.append({"method": m, "oz1": "mean(parlaklık)", "oz2": f, "rho": r, "tur": "parlaklik"})
    rr = pd.DataFrame(rows)
    rr["tur"] = rr.get("tur", pd.Series(index=rr.index, dtype=object)).fillna("tekrar")
    save_table(rr[rr.tur == "tekrar"].drop(columns="tur"), UYE, "tekrar_eden_ciftler")
    br = rr[rr.tur == "parlaklik"].drop(columns=["tur", "oz1"]).rename(columns={"oz2": "feature", "rho": "rho_parlaklik"})
    br = br.merge(s24[["method", "feature", "fisher", "rank"]], on=["method", "feature"])
    br["abs_rho"] = br.rho_parlaklik.abs()
    save_table(br.sort_values(["method", "abs_rho"], ascending=[True, False]), UYE, "parlaklik_bagimliligi")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    im = ax[0].imshow(mats["A"].abs(), cmap="viridis", vmin=0, vmax=1)
    ax[0].set_xticks(range(24), C.F_ALL, rotation=90, fontsize=6); ax[0].set_yticks(range(24), C.F_ALL, fontsize=6)
    ax[0].set_title("A: |Spearman ρ| (geliştirme çekirdekleri)"); fig.colorbar(im, ax=ax[0], shrink=.7)
    cats = ["birinci_derece", "sekil", "doku"]; x = np.arange(3); w = .38
    for j, m in enumerate(("A", "B")):
        v = cat[cat.method == m].set_index("kategori").reindex(cats).fisher_ort
        ax[1].bar(x + (j - .5) * w, v, w, color=COL[m], label=m)
    ax[1].set_xticks(x, ["birinci derece", "şekil", "doku"]); ax[1].set(ylabel="ortalama Fisher", title="Öznitelik grubuna göre ayırt edicilik")
    ax[1].legend(frameon=False)
    for m in ("A", "B"):
        d = br[br.method == m]
        ax[2].scatter(d.abs_rho, d.fisher, color=COL[m], s=18, label=m)
        for r in d.nlargest(3, "fisher").itertuples():
            ax[2].annotate(r.feature, (r.abs_rho, r.fisher), fontsize=6)
    ax[2].set(xlabel="|ρ| parlaklık (çekirdek ortalaması) ile", ylabel="Fisher", title="Ayırt edicilik ve parlaklık bağımlılığı")
    ax[2].legend(frameon=False)
    f = save_fig(fig, UYE, "oznitelikler")
    return {"kategori": cat, "uyum": uyum, "parlaklik": br, "sekil": [f]}
