"""Aşama 2b: temizlik, Fisher/Cohen d, Spearman ile tekrar azaltma, en yakın merkez, oylama (D01–D16)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import fconfig as C

NOD = -1  # karar yok


# ------------------------------------------------------------------ hazırlık (yalnızca geliştirme istatistikleri)
class Prep:
    def __init__(self, dev, cols):
        X = dev[cols].astype(float).replace([np.inf, -np.inf], np.nan)
        self.cols = list(cols)
        self.all_nan = [c for c in cols if X[c].isna().all()]
        self.constant = [c for c in cols if c not in self.all_nan and X[c].dropna().nunique() <= 1]
        self.median = X.median()
        Xi = X.fillna(self.median).fillna(0.0)
        self.mean = Xi.mean()
        self.std = Xi.std(ddof=0)
        self.n_imputed_dev = int(X.isna().sum().sum())

    def impute(self, df):
        X = df[self.cols].astype(float).replace([np.inf, -np.inf], np.nan)
        return X.fillna(self.median).fillna(0.0)

    def z(self, df):
        Xi = self.impute(df)
        s = self.std.replace(0, np.nan)
        return ((Xi - self.mean) / s).fillna(0.0).to_numpy()


def separation(dev, cols, y):
    """Sütun başına sınıf istatistikleri, Fisher puanı ve Cohen d (ddof=1)."""
    X = dev[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    rows = []
    for c in cols:
        a, b = X.loc[y == 0, c].dropna(), X.loc[y == 1, c].dropna()
        n0, n1 = len(a), len(b)
        m0, m1 = (a.mean() if n0 else np.nan), (b.mean() if n1 else np.nan)
        s0, s1 = (a.std(ddof=1) if n0 > 1 else np.nan), (b.std(ddof=1) if n1 > 1 else np.nan)
        fisher = (m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + C.EPS) if n0 > 1 and n1 > 1 else np.nan
        sp = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2)) if n0 > 1 and n1 > 1 else np.nan
        d = (m1 - m0) / sp if sp and sp > 0 else np.nan
        rows.append({"feature": c, "n_01": n0, "n_02": n1, "mean_01": m0, "std_01": s0, "median_01": a.median() if n0 else np.nan,
                     "mean_02": m1, "std_02": s1, "median_02": b.median() if n1 else np.nan,
                     "fisher": fisher, "cohen_d": d})
    return pd.DataFrame(rows)


def rank_features(prep, dev, sep):
    """Fisher'a göre azalan; seçilenlerle |Spearman| ≥ 0.90 olanlar ertelenir ve sona eklenir."""
    ok = [c for c in prep.cols if c not in prep.all_nan + prep.constant]
    s = sep.set_index("feature").loc[ok, "fisher"].fillna(-1).sort_values(ascending=False, kind="stable")
    Xi = prep.impute(dev)[ok]
    rho = spearmanr(Xi.to_numpy()).statistic if len(ok) > 1 else np.ones((1, 1))
    rho = pd.DataFrame(np.atleast_2d(rho), index=ok, columns=ok).abs().fillna(0)
    chosen, deferred = [], []
    for c in s.index:
        (deferred if any(rho.loc[c, x] >= C.SPEARMAN_MAX for x in chosen) else chosen).append(c)
    order = chosen + deferred
    status = {c: ("secildi" if c in chosen else "ertelendi") for c in order}
    for c in prep.all_nan:
        status[c] = "tamamen_eksik"
    for c in prep.constant:
        status[c] = "sabit"
    return order, status, rho


# ------------------------------------------------------------------ karar kuralları
def centroid_fit(Z, y):
    return Z[y == 0].mean(axis=0), Z[y == 1].mean(axis=0)


def centroid_predict(Z, c0, c1):
    d0 = np.linalg.norm(Z - c0, axis=1)
    d1 = np.linalg.norm(Z - c1, axis=1)
    return np.where(d1 < d0, 1, 0), d0, d1           # eşitlikte sınıf 0


def threshold_fit(z, y):
    m0, m1 = z[y == 0].mean(), z[y == 1].mean()
    return (m0 + m1) / 2, (1 if m1 > m0 else 0)


def threshold_predict(z, thr, high_class):
    pred = np.where(z > thr, high_class, 1 - high_class)
    pred = np.where(z < thr, 1 - high_class, pred)
    return np.where(z == thr, 0, pred)               # tam eşikte sınıf 0


def vote(cellpred, frames):
    """Kare kararı: çoğunluk oyu; eşitlikte ortalama d0/d1 küçük olan; yine eşitse 0; hiç çekirdek yoksa karar yok."""
    rows = []
    g = {k: v for k, v in cellpred.groupby(["sequence", "frame"])}
    for f in frames.itertuples():
        v = g.get((f.sequence, f.frame))
        if v is None or len(v) == 0:
            rows.append({"sequence": f.sequence, "frame": f.frame, "y_true": f.label, "y_pred": NOD, "n0": 0, "n1": 0,
                         "mean_d0": np.nan, "mean_d1": np.nan, "reason": "karar_yok"})
            continue
        n0, n1 = int((v.y_pred == 0).sum()), int((v.y_pred == 1).sum())
        md0, md1 = v.d0.mean(), v.d1.mean()
        if n1 > n0:
            y, why = 1, "cogunluk"
        elif n0 > n1:
            y, why = 0, "cogunluk"
        elif md1 < md0:
            y, why = 1, "esit_oy_uzaklik"
        elif md0 < md1:
            y, why = 0, "esit_oy_uzaklik"
        else:
            y, why = 0, "ikinci_esitlik"
        rows.append({"sequence": f.sequence, "frame": f.frame, "y_true": f.label, "y_pred": y, "n0": n0, "n1": n1,
                     "mean_d0": md0, "mean_d1": md1, "reason": why})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ metrikler (sınıf 1 pozitif)
def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true); n0, n1 = int((y_true == 0).sum()), int((y_true == 1).sum())
    dec = y_pred != NOD
    tp = int(((y_true == 1) & (y_pred == 1)).sum()); tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum()); fn = int(((y_true == 1) & (y_pred == 0)).sum())
    ky0 = int(((y_true == 0) & ~dec).sum()); ky1 = int(((y_true == 1) & ~dec).sum())
    rec1 = tp / n1 if n1 else np.nan            # karar yok = kaçırılmış örnek
    rec0 = tn / n0 if n0 else np.nan
    prec = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = 2 * prec * rec1 / (prec + rec1) if prec == prec and rec1 == rec1 and (prec + rec1) > 0 else (0.0 if prec == prec and rec1 == rec1 else np.nan)
    return {"n": n, "n0": n0, "n1": n1, "accuracy": (tp + tn) / n if n else np.nan,
            "balanced_accuracy": np.nanmean([rec0, rec1]) if n0 and n1 else np.nan,
            "precision": prec, "recall": rec1, "specificity": rec0, "f1": f1,
            "coverage": dec.mean() if n else np.nan,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "karar_yok_0": ky0, "karar_yok_1": ky1}


# ------------------------------------------------------------------ deney düzeni
CELL_EXPS = {
    "D01": C.F_FIRST, "D02": C.F_SHAPE, "D03": C.F_TEX,
    "D04": C.F_FIRST + C.F_SHAPE, "D05": C.F_FIRST + C.F_TEX, "D06": C.F_SHAPE + C.F_TEX, "D07": C.F_ALL,
    "D15": C.F_SHAPE + C.F_TEX_N,
}


def run_method(method, cells, frames72, frame_list):
    """Bir yöntem (A veya B) için D01–D16 (+ D07 ön işleme kontrolü). Çıktı: tahminler, seçim tabloları, bilgiler."""
    cells = cells[cells.method == method].reset_index(drop=True)
    f72 = frames72[frames72.method == method].reset_index(drop=True)
    dev = cells[cells.split == "train"]; ydev = dev.label.to_numpy()
    preds, info = [], {"method": method}

    def cell_rows(exp, df, pred, d0, d1, group):
        out = df[["sequence", "frame", "obj_id", "label"]].rename(columns={"label": "y_true"}).copy()
        out["y_pred"], out["d0"], out["d1"] = pred, d0, d1
        out["method"], out["experiment"], out["group"], out["unit"] = method, exp, group, "cekirdek"
        return out

    # seçim (24 sütun, ham)
    prep24 = Prep(dev, C.F_ALL)
    sep24 = separation(dev, C.F_ALL, ydev)
    order24, status24, rho24 = rank_features(prep24, dev, sep24)
    sep24["rank"] = sep24.feature.map({c: i + 1 for i, c in enumerate(order24)})
    sep24["status"] = sep24.feature.map(status24)
    for k in C.TOPK:
        sep24[f"top{k}"] = sep24.feature.isin(order24[:k])
    info.update(sep24=sep24, order24=order24, rho24=rho24, prep24=prep24)
    exps = dict(CELL_EXPS)
    exps.update({"D08": order24[:10], "D09": order24[:5], "D10": order24[:3]})
    info["dims"] = {e: len(c) for e, c in exps.items()}

    for exp, cols in exps.items():
        pr = Prep(dev, cols)
        c0, c1 = centroid_fit(pr.z(dev), ydev)
        info.setdefault("n_imputed", {})[exp] = pr.n_imputed_dev
        for grp in ("val", "test"):
            df = cells[cells.split == grp]
            p_, d0, d1 = centroid_predict(pr.z(df), c0, c1)
            preds.append(cell_rows(exp, df, p_, d0, d1, grp))
    # D11: en yüksek Fisher puanlı tek öznitelik, eşik
    top1 = order24[:1]
    pr = Prep(dev, top1)
    thr, hc = threshold_fit(pr.z(dev)[:, 0], ydev)
    info["D11"] = {"feature": top1[0], "threshold_z": thr, "high_class": hc}
    for grp in ("val", "test"):
        df = cells[cells.split == grp]
        z = pr.z(df)[:, 0]
        preds.append(cell_rows("D11", df, threshold_predict(z, thr, hc), np.abs(z - pr.z(dev)[ydev == 0, 0].mean()),
                               np.abs(z - pr.z(dev)[ydev == 1, 0].mean()), grp))
    # D07 ön işleme kontrolü (ana 32'nin dışında)
    for pre, name in (("mm_", "D07_minmax"), ("cl_", "D07_clahe")):
        cols = [pre + c for c in C.F_ALL]
        pr = Prep(dev, cols)
        c0, c1 = centroid_fit(pr.z(dev), ydev)
        for grp in ("val", "test"):
            df = cells[cells.split == grp]
            p_, d0, d1 = centroid_predict(pr.z(df), c0, c1)
            preds.append(cell_rows(name, df, p_, d0, d1, grp))
    info["n_D15_constant"] = int(cells["n_constant"].sum()) if "n_constant" in cells else 0
    cp = pd.concat(preds, ignore_index=True)

    # D12: D08–D10 arasından doğrulamada kare oyu en iyi olan (eşitlikte az öznitelik)
    best = None
    for exp, k in (("D08", 10), ("D09", 5), ("D10", 3)):
        fl = frame_list[frame_list.split == "val"]
        v = vote(cp[(cp.experiment == exp) & (cp.group == "val")], fl)
        ba = metrics(v.y_true, v.y_pred)["balanced_accuracy"]
        info.setdefault("D12_val_ba", {})[exp] = ba
        if best is None or ba > best[1] or (ba == best[1] and k < best[2]):
            best = (exp, ba, k)
    info["D12_choice"] = best[0]
    fpreds = []
    for src, exp in ((best[0], "D12"), ("D15", "D16")):
        for grp in ("val", "test"):
            fl = frame_list[frame_list.split == grp]
            v = vote(cp[(cp.experiment == src) & (cp.group == grp)], fl)
            v["method"], v["experiment"], v["group"], v["unit"], v["source"] = method, exp, grp, "kare", src
            fpreds.append(v)

    # D13 (72) ve D14 (seçilmiş 10): kare özet öznitelikleri
    cols72 = [c for c in f72.columns if "__" in c]
    fdev = f72[(f72.split == "train") & (f72.n_cells > 0)]; yfd = fdev.label.to_numpy()
    prep72 = Prep(fdev, cols72)
    sep72 = separation(fdev, cols72, yfd)
    order72, status72, _ = rank_features(prep72, fdev, sep72)
    sep72["rank"] = sep72.feature.map({c: i + 1 for i, c in enumerate(order72)})
    sep72["status"] = sep72.feature.map(status72)
    for k in C.TOPK:
        sep72[f"top{k}"] = sep72.feature.isin(order72[:k])
    info.update(sep72=sep72, order72=order72)
    for exp, cols in (("D13", cols72), ("D14", order72[:10])):
        pr = Prep(fdev, cols)
        c0, c1 = centroid_fit(pr.z(fdev), yfd)
        for grp in ("val", "test"):
            df = f72[f72.split == grp]
            p_, d0, d1 = centroid_predict(pr.z(df), c0, c1)
            p_ = np.where(df.n_cells.to_numpy() > 0, p_, NOD)
            out = df[["sequence", "frame", "label", "n_cells"]].rename(columns={"label": "y_true"}).copy()
            out["y_pred"], out["d0"], out["d1"] = p_, d0, d1
            out["reason"] = np.where(df.n_cells > 0, "en_yakin_merkez", "karar_yok")
            out["method"], out["experiment"], out["group"], out["unit"] = method, exp, grp, "kare"
            fpreds.append(out)
    fp = pd.concat(fpreds, ignore_index=True)
    return cp, fp, info


def score(preds, keys=("method", "experiment", "group", "unit")):
    rows = []
    for k, g in preds.groupby(list(keys)):
        r = dict(zip(keys, k)); r.update(metrics(g.y_true, g.y_pred)); rows.append(r)
    return pd.DataFrame(rows)
