"""Ödevin istediği ek kayıt ve görseller (kilit sonrası, yalnızca kayıtlı CSV'lerden; tahmin değişmez).

- D16 oy kayıtları: n0, n1, ortalama d0/d1, gerekçe ve kare kararı (kilitli D15 çekirdek uzaklıklarından türetilir)
- D15 karşılaştırması: D06 / D07 / D15 dengeli doğruluk ve F1, D15 − D06 ve D07 − D06 (yüzde puan)
- D12 – D16 karşılaştırması ve kare kararlarının uyumu
- Sınıf dağılımları: yoğunluk, şekil, doku aynı eksende (histogram + kutu), iki değişkenli saçılım, korelasyon ısı haritaları
- Tanımsız değer (NA) sayıları
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from . import fconfig as C  # noqa: E402

COL = {0: "#2a6f97", 1: "#c44536"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def _read(name):
    return pd.read_csv(C.p(name), dtype={"sequence": str})


def _save(df, name):
    df.to_csv(os.path.join(C.RES, name), index=False, float_format="%.6g")
    return df


def d16_votes():
    p = _read("predictions.csv")
    cell = p[(p.experiment == "D15") & (p.unit == "cekirdek")]
    agg = cell.groupby(["method", "group", "sequence", "frame"]).agg(
        n0=("y_pred", lambda v: int((v == 0).sum())), n1=("y_pred", lambda v: int((v == 1).sum())),
        ort_d0=("d0", "mean"), ort_d1=("d1", "mean")).reset_index()
    fr = p[p.experiment == "D16"][["method", "group", "sequence", "frame", "y_pred", "n0", "n1", "reason"]]
    out = fr.merge(agg, on=["method", "group", "sequence", "frame"], how="left", suffixes=("_kayit", ""))
    out["y_true"] = out.sequence.map(C.LABEL)
    # tutarlılık: kayıtlı oy sayıları D15 çekirdek kayıtlarından yeniden sayılanlarla aynı olmalı
    assert (out.n0_kayit == out.n0).all() and (out.n1_kayit == out.n1).all(), "D16 oy sayıları D15 ile uyuşmuyor"
    out = out.drop(columns=["n0_kayit", "n1_kayit"])
    out["kare_karari"] = out.y_pred
    return _save(out[["method", "group", "sequence", "frame", "n0", "n1", "ort_d0", "ort_d1", "reason", "kare_karari", "y_true"]],
                 "d16_oylar.csv")


def d15_comparison():
    met = _read("metrics.csv")
    rows = []
    for m in ("A", "B"):
        for g in ("val", "test"):
            r = {e: met[(met.method == m) & (met.experiment == e) & (met.group == g)].iloc[0] for e in ("D06", "D07", "D15", "D12", "D16")}
            rows.append({"method": m, "group": g, "n0": int(r["D06"].n0), "n1": int(r["D06"].n1),
                         **{f"{e}_BA": r[e].balanced_accuracy for e in ("D06", "D07", "D15")},
                         **{f"{e}_F1": r[e].f1 for e in ("D06", "D07", "D15")},
                         "D15_eksi_D06_yp": 100 * (r["D15"].balanced_accuracy - r["D06"].balanced_accuracy),
                         "D07_eksi_D06_yp": 100 * (r["D07"].balanced_accuracy - r["D06"].balanced_accuracy),
                         "D12_BA": r["D12"].balanced_accuracy, "D12_F1": r["D12"].f1,
                         "D16_BA": r["D16"].balanced_accuracy, "D16_F1": r["D16"].f1})
    return _save(pd.DataFrame(rows), "d15_d16_karsilastirma.csv")


def d12_d16_agreement():
    p = _read("predictions.csv")
    a = p[p.experiment == "D12"][["method", "group", "sequence", "frame", "y_pred", "n0", "n1"]]
    b = p[p.experiment == "D16"][["method", "group", "sequence", "frame", "y_pred", "n0", "n1"]]
    m = a.merge(b, on=["method", "group", "sequence", "frame"], suffixes=("_D12", "_D16"))
    m["y_true"] = m.sequence.map(C.LABEL)
    m["ayni_karar"] = m.y_pred_D12 == m.y_pred_D16
    return _save(m, "d12_d16_kareler.csv")


def na_counts():
    c = _read("cells.csv")
    rows = []
    for m, d in c.groupby("method"):
        r = {"method": m, "cekirdek": len(d), "gecerli_aci_eksik": int((d.glcm_valid_angles < 4).sum()),
             "gecerli_cift_yok": int((d.glcm_valid_angles == 0).sum())}
        r.update({f"NA_{f}": int(d[f].isna().sum()) for f in C.F_ALL})
        rows.append(r)
    return _save(pd.DataFrame(rows), "na_sayilari.csv")


def class_figures(feats=("mean", "area", "homogeneity"), pair=("solidity", "eccentricity")):
    """Yoğunluk / şekil / doku: aynı eksende histogram + kutu (A ve B, geliştirme); iki değişkenli saçılım; ısı haritaları."""
    c = _read("cells.csv")
    dev = c[c.split == "train"]
    lab = {"mean": "ortalama yoğunluk (gri düzey)", "area": "alan (px²)", "homogeneity": "GLCM homojenlik",
           "solidity": "doluluk", "eccentricity": "dışmerkezlik"}
    fig, ax = plt.subplots(2, 3, figsize=(12, 5.6), gridspec_kw={"height_ratios": [2.2, 1]})
    for j, f in enumerate(feats):
        lo, hi = np.nanpercentile(dev[f], [0.5, 99.5])
        bins = np.linspace(lo, hi, 50)
        for m, ls in (("A", "-"), ("B", "--")):
            for y in (0, 1):
                v = dev[(dev.method == m) & (dev.label == y)][f].dropna()
                ax[0, j].hist(v, bins=bins, histtype="step", density=True, color=COL[y], ls=ls, lw=1.3,
                              label=f"{m} – {'01' if y == 0 else '02'}")
        ax[0, j].set(title=lab[f], ylabel="yoğunluk (normalize)" if j == 0 else "")
        data = [dev[(dev.method == m) & (dev.label == y)][f].dropna() for m in ("A", "B") for y in (0, 1)]
        bp = ax[1, j].boxplot(data, orientation="horizontal", widths=.6, showfliers=False, patch_artist=True)
        for k, b in enumerate(bp["boxes"]):
            b.set_facecolor(COL[k % 2]); b.set_alpha(.35)
        ax[1, j].set_yticks([1, 2, 3, 4], ["A-01", "A-02", "B-01", "B-02"]); ax[1, j].set_xlim(lo, hi)
    ax[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); p1 = os.path.join(C.FIG, "f10_sinif_dagilimlari.png"); fig.savefig(p1, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rng = np.random.default_rng(C.SEED)
    for a, m in zip(ax, ("A", "B")):
        d = dev[dev.method == m]
        d = d.iloc[rng.permutation(len(d))]
        for y in (0, 1):
            e = d[d.label == y]
            a.scatter(e[pair[0]], e[pair[1]], s=4, alpha=.35, color=COL[y], label="01" if y == 0 else "02")
        a.set(xlabel=lab[pair[0]], ylabel=lab[pair[1]], title=f"Yöntem {m}: iki zayıf şekil ölçüsü birlikte")
        a.legend(frameon=False, markerscale=3)
    fig.tight_layout(); p2 = os.path.join(C.FIG, "f11_iki_degiskenli.png"); fig.savefig(p2, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6))
    for a, m in zip(ax, ("A", "B")):
        X = dev[dev.method == m][C.F_ALL].astype(float)
        rho = np.abs(spearmanr(X.fillna(X.median()).to_numpy()).statistic)
        im = a.imshow(rho, cmap="viridis", vmin=0, vmax=1)
        a.set_xticks(range(24), C.F_ALL, rotation=90, fontsize=6); a.set_yticks(range(24), C.F_ALL, fontsize=6)
        a.set_title(f"Yöntem {m}: |Spearman ρ| (geliştirme)")
    fig.colorbar(im, ax=ax, shrink=.7)
    p3 = os.path.join(C.FIG, "f12_korelasyon.png"); fig.savefig(p3, bbox_inches="tight"); plt.close(fig)

    # iki zayıf özelliğin tek başına ve birlikte ayrımı (geliştirme içi, betimsel)
    from .classify import Prep, centroid_fit, centroid_predict, metrics
    rows = []
    for m in ("A", "B"):
        d = dev[dev.method == m]
        for cols in ([pair[0]], [pair[1]], list(pair)):
            pr = Prep(d, cols); z = pr.z(d)
            c0, c1 = centroid_fit(z, d.label.to_numpy())
            yp = centroid_predict(z, c0, c1)[0]
            rows.append({"method": m, "oznitelikler": "+".join(cols), "gelistirme_BA": metrics(d.label, yp)["balanced_accuracy"]})
    _save(pd.DataFrame(rows), "iki_degiskenli_ayrim.csv")
    return [p1, p2, p3]


def run_all():
    return {"d16": d16_votes(), "d15": d15_comparison(), "d12_d16": d12_d16_agreement(), "na": na_counts(),
            "sekil": class_figures()}


if __name__ == "__main__":
    r = run_all()
    pd.set_option("display.width", 220)
    print(r["d15"].round(3).to_string()); print(r["na"].iloc[:, :6]); print(r["sekil"])
    print(pd.read_csv(os.path.join(C.RES, "iki_degiskenli_ayrim.csv")).round(3))
    print(r["d12_d16"].groupby(["method", "group"]).ayni_karar.mean())
