"""Şekiller. figures/ yalnızca sayısal grafikler (GitHub'a gider);
figures_private/ ham görüntü veya maske içeren şekiller (GitHub'a GİTMEZ, yalnızca rapora)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import data as D  # noqa: E402
from . import fconfig as C  # noqa: E402

COL = {"A": "#2a6f97", "B": "#e07a24", "01": "#2a6f97", "02": "#c44536"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def _save(fig, name, private=False):
    p = os.path.join(C.FIG_PRIVATE if private else C.FIG, name)
    fig.tight_layout(); fig.savefig(p, bbox_inches="tight"); plt.close(fig)
    return p


def unet_curves(training):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3))
    ax[0].plot(training.epoch, training.train_loss, label="eğitim"); ax[0].plot(training.epoch, training.val_loss, label="doğrulama")
    ax[0].set(xlabel="epoch", ylabel="kayıp (BCE + Dice)"); ax[0].legend(frameon=False)
    ax[1].plot(training.epoch, training.train_dice, label="eğitim"); ax[1].plot(training.epoch, training.val_dice, label="doğrulama")
    b = training.loc[training.val_dice.idxmax()]
    ax[1].axvline(b.epoch, color="gray", ls=":"); ax[1].set(xlabel="epoch", ylabel="Dice (ST)"); ax[1].legend(frameon=False)
    return _save(fig, "f01_unet_egitim.png")


def seg_bars(summary):
    d = summary[summary.sequence == "hepsi"]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3))
    groups = [g for g in ("train", "val", "test") if g in set(d.split)]
    x = np.arange(len(groups)); w = 0.38
    for k, (col, lab) in enumerate((("gt_dice", "Dice (GT)"), ("st_dice", "Dice (ST)"), ("MAE", "Sayım MAE (TRA)"))):
        for j, m in enumerate(("A", "B")):
            v = [d[(d.method == m) & (d.split == g)][col].mean() for g in groups]
            ax[k].bar(x + (j - .5) * w, v, w, color=COL[m], label=m)
        ax[k].set_xticks(x, [{"train": "geliştirme", "val": "doğrulama", "test": "test"}[g] for g in groups]); ax[k].set_title(lab)
    ax[0].legend(frameon=False)
    return _save(fig, "f02_segmentasyon_ozet.png")


def count_timeline(seg):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
    for a, s in zip(ax, C.SEQS):
        d = seg[seg.sequence == s].sort_values("frame")

        def gap(t, col):  # tampon bloklarda çizgiyi kes
            y = t.set_index("frame")[col].reindex(range(C.N_FRAMES))
            return y.index, y.values
        a.plot(*gap(d[d.method == "A"], "n_tra"), "k.-", lw=1, ms=3, label="TRA (referans)")
        for m in ("A", "B"):
            a.plot(*gap(d[d.method == m], "n_pred"), ".-", color=COL[m], lw=1, ms=3, label=m)
        for lo_, hi_ in ((17, 21), (38, 42)):
            a.axvspan(lo_ - .5, hi_ + .5, color="0.9")
        a.set(title=f"Sekans {s}", xlabel="kare")
    ax[0].set_ylabel("çekirdek sayısı"); ax[0].legend(frameon=False, fontsize=8)
    return _save(fig, "f03_sayim_zaman.png")


def fisher_bars(sel):
    d = sel[sel.level == "cekirdek_24"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, m in zip(ax, ("A", "B")):
        t = d[d.method == m].sort_values("rank").head(10)
        c = [COL[m] if s == "secildi" else "0.7" for s in t.status]
        a.barh(t.feature[::-1], t.fisher[::-1], color=c[::-1])
        a.set(title=f"Yöntem {m}: Fisher puanı (ilk 10 sıra)", xlabel="Fisher")
    return _save(fig, "f04_fisher.png")


def experiment_bars(met):
    d = met[met.experiment.str.match(r"^D\d\d$")]
    exps = sorted(d.experiment.unique())
    fig, ax = plt.subplots(len(set(d.group)), 1, figsize=(10, 2.6 * len(set(d.group))), squeeze=False)
    for a, g in zip(ax[:, 0], [g for g in ("val", "test") if g in set(d.group)]):
        x = np.arange(len(exps)); w = .38
        for j, m in enumerate(("A", "B")):
            v = [d[(d.method == m) & (d.group == g) & (d.experiment == e)].balanced_accuracy.mean() for e in exps]
            a.bar(x + (j - .5) * w, v, w, color=COL[m], label=m)
        a.set_xticks(x, exps); a.set_ylim(0, 1.05); a.axhline(.5, color="gray", ls=":", lw=.8)
        a.set(ylabel="dengeli doğruluk", title={"val": "Doğrulama", "test": "Test"}[g])
    ax[0, 0].legend(frameon=False, ncol=2)
    return _save(fig, "f05_deneyler_ba.png")


def confusion(met, exps=("D07", "D12", "D13", "D16"), group="test", name=None):
    d = met[met.group == group]
    fig, ax = plt.subplots(2, len(exps), figsize=(2.6 * len(exps), 4.8))
    for i, m in enumerate(("A", "B")):
        for j, e in enumerate(exps):
            r = d[(d.method == m) & (d.experiment == e)]
            a = ax[i, j]
            if r.empty:
                a.axis("off"); continue
            r = r.iloc[0]
            M = np.array([[r.tn, r.fp, r.karar_yok_0], [r.fn, r.tp, r.karar_yok_1]])
            frac = M[:, :2] / np.maximum(1, M.sum(1, keepdims=True))
            a.imshow(frac, cmap="Blues", vmin=0, vmax=1)
            for (y, x), v in np.ndenumerate(M):
                if x < 2:
                    a.text(x, y, int(v), ha="center", va="center", color="white" if frac[y, x] > .5 else "black")
            a.set_xticks([0, 1], ["01", "02"]); a.set_yticks([0, 1], ["01", "02"])
            a.set_title(f"{m}-{e}" + (f" (karar yok {int(M[:, 2].sum())})" if M[:, 2].sum() else ""), fontsize=8)
            if j == 0:
                a.set_ylabel("gerçek")
            if i == 1:
                a.set_xlabel("tahmin")
    return _save(fig, name or f"f06_karisiklik_{group}.png")


def glcm_plot(g):
    fig, ax = plt.subplots(figsize=(5, 2.8))
    lab = [f"L={r.L}, d={r.d}" for r in g[g.method == "A"].itertuples()]
    x = np.arange(len(lab)); w = .38
    for j, m in enumerate(("A", "B")):
        ax.bar(x + (j - .5) * w, g[g.method == m].contrast_fisher, w, color=COL[m], label=m)
    ax.set_xticks(x, lab); ax.set(ylabel="Fisher (kontrast)"); ax.legend(frameon=False)
    return _save(fig, "f07_glcm_L_d.png")


def feature_box(cells, feats):
    fig, ax = plt.subplots(1, len(feats), figsize=(2.4 * len(feats), 2.8))
    d = cells[cells.split == "train"]
    for a, f in zip(np.atleast_1d(ax), feats):
        data = [d[(d.method == m) & (d.label == lab)][f].dropna() for m in ("A", "B") for lab in (0, 1)]
        a.boxplot(data, showfliers=False, widths=.6)
        a.set_xticks([1, 2, 3, 4], ["A-01", "A-02", "B-01", "B-02"], fontsize=7); a.set_title(f, fontsize=9)
    return _save(fig, "f08_oznitelik_kutu.png")


# ------------------------------------------------------------------ özel (ham görüntü içerir)
def overlay(s, i, load_lbl):
    from skimage.segmentation import find_boundaries
    img = D.read_img(s, i).astype(float)
    v = np.clip(img / np.percentile(img, 99.5), 0, 1)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.8))
    refs = [("GT" if os.path.exists(D.path_gt(s, i)) else "ST",
             D.read(D.path_gt(s, i) if os.path.exists(D.path_gt(s, i)) else D.path_st(s, i)))]
    for a, (name, lbl) in zip(ax, refs + [("A", load_lbl("A", s, i)), ("B", load_lbl("B", s, i))]):
        rgb = np.dstack([v] * 3)
        rgb[find_boundaries(lbl, mode="outer")] = (1, .85, 0)
        a.imshow(rgb); a.set_title(f"{s}/t{i:03d} – {name} ({len(np.unique(lbl)) - 1} nesne)"); a.axis("off")
    return _save(fig, f"p01_overlay_{s}_{i:03d}.png", private=True)


def pre_post(s, i, a_pre, b_pre, load_lbl, crop=None):
    """Ham, referans ve iki yöntemin son işlem öncesi/sonrası maskeleri, aynı ölçekte (Ödev s.5)."""
    from skimage.color import label2rgb
    img = D.read_img(s, i).astype(float)
    has_gt = os.path.exists(D.path_gt(s, i))
    ref = D.read(D.path_gt(s, i) if has_gt else D.path_st(s, i))
    sl = crop or np.s_[:, :]
    panels = [("Ham", np.clip(img / np.percentile(img, 99.5), 0, 1)), ("GT" if has_gt else "ST", label2rgb(ref, bg_label=0)),
              ("A öncesi", a_pre), ("A sonrası", label2rgb(load_lbl("A", s, i), bg_label=0)),
              ("B öncesi", b_pre), ("B sonrası", label2rgb(load_lbl("B", s, i), bg_label=0))]
    fig, ax = plt.subplots(1, 6, figsize=(16, 3.1))
    for a, (t, im) in zip(ax, panels):
        a.imshow(im[sl], cmap="gray", interpolation="nearest"); a.set_title(f"{s}/t{i:03d} – {t}", fontsize=8); a.axis("off")
    return _save(fig, f"p00_oncesi_sonrasi_{s}_{i:03d}{'_kesit' if crop else ''}.png", private=True)


def error_gallery(ex, load_lbl, n=4):
    from skimage.segmentation import find_boundaries
    kinds = [k for k in ("birlesme", "bolunme", "yanlis_pozitif", "kacirma") if k in set(ex.kind)]
    if not kinds:
        return None
    fig, ax = plt.subplots(len(kinds), n, figsize=(2.2 * n, 2.3 * len(kinds)), squeeze=False)
    for r, k in enumerate(kinds):
        sub = ex[ex.kind == k].head(n)
        for c in range(n):
            a = ax[r, c]; a.axis("off")
            if c >= len(sub):
                continue
            e = sub.iloc[c]
            img = D.read_img(e.sequence, int(e.frame)).astype(float)
            gt = D.read(D.path_gt(e.sequence, int(e.frame)))
            pr = load_lbl(e.method, e.sequence, int(e.frame))
            obj = (pr if e.on == "p" else gt) == e.id
            ys, xs = np.nonzero(obj)
            cy, cx = int(ys.mean()), int(xs.mean()); h = 60
            sl = np.s_[max(0, cy - h):cy + h, max(0, cx - h):cx + h]
            v = np.clip(img[sl] / max(1, np.percentile(img[sl], 99.5)), 0, 1)
            rgb = np.dstack([v] * 3)
            rgb[find_boundaries(gt[sl], mode="inner")] = (0, 1, 0)
            rgb[find_boundaries(pr[sl], mode="inner")] = (1, 0, 1)
            a.imshow(rgb); a.set_title(f"{k} – {e.method} {e.sequence}/t{int(e.frame):03d}", fontsize=7)
    fig.suptitle("yeşil: GT, mor: tahmin", fontsize=8)
    return _save(fig, "p02_hata_galerisi.png", private=True)


def misclassified(pred, load_lbl, n=6):
    d = pred[(pred.experiment == "D07") & (pred.group == "val") & (pred.unit == "cekirdek") & (pred.y_pred != pred.y_true)]
    d = d.sort_values("d0").head(n)
    fig, ax = plt.subplots(1, max(1, n), figsize=(2.1 * n, 2.4))
    for a in np.atleast_1d(ax):
        a.axis("off")
    for a, e in zip(np.atleast_1d(ax), d.itertuples()):
        img = D.read_img(e.sequence, int(e.frame)).astype(float)
        lbl = load_lbl(e.method, e.sequence, int(e.frame))
        ys, xs = np.nonzero(lbl == e.obj_id); cy, cx = int(ys.mean()), int(xs.mean()); h = 45
        sl = np.s_[max(0, cy - h):cy + h, max(0, cx - h):cx + h]
        a.imshow(img[sl], cmap="gray"); a.contour(lbl[sl] == e.obj_id, [.5], colors="y", linewidths=.8)
        a.set_title(f"{e.method} {e.sequence}/t{int(e.frame):03d}\ngerçek {e.y_true} → {int(e.y_pred)}", fontsize=7)
    return _save(fig, "p03_yanlis_siniflanan.png", private=True)


def visual_guess_sheet(key, examples, lo, hi):
    """Bütün kareler aynı ortak geliştirme aralığıyla [lo, hi] gösterilir (parlaklık farkı korunur)."""
    fig, ax = plt.subplots(3, 4, figsize=(12, 9.5))
    ax = ax.ravel()
    for a in ax:
        a.axis("off")
    for k, s in enumerate(C.SEQS):
        img = D.read_img(s, examples[s]).astype(float)
        ax[k].imshow(img, cmap="gray", vmin=lo, vmax=hi); ax[k].set_title(f"ÖRNEK sınıf {C.LABEL[s]}", color="green")
    for j, r in enumerate(key.itertuples()):
        img = D.read_img(r.sequence, r.frame).astype(float)
        ax[j + 2].imshow(img, cmap="gray", vmin=lo, vmax=hi); ax[j + 2].set_title(r.kod)
    return _save(fig, "p04_gorsel_tahmin.png", private=True)
