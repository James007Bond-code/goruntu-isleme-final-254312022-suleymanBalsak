"""Aşama 2a: çekirdek başına 24 öznitelik (Ödev s.5–6), D07 ön işleme sürümleri ve D15 doku."""
import math
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix
from skimage.measure import regionprops

from . import fconfig as C

ANGLES = [math.radians(a) for a in C.GLCM_ANGLES_DEG]
NA = float("nan")


# ------------------------------------------------------------------ birinci derece
def first_order(v, lo, hi, bins=C.ENTROPY_BINS):
    v = np.clip(v.astype(np.float64), lo, hi)
    out = {"mean": v.mean(), "median": float(np.median(v)), "std": v.std(ddof=0),
           "min": v.min(), "max": v.max()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        const = v.size == 0 or np.all(v == v[0])
        out["skewness"] = NA if (const or v.size < 3) else float(skew(v, bias=False))
        out["kurtosis"] = NA if (const or v.size < 4) else float(kurtosis(v, fisher=True, bias=False))
    h, _ = np.histogram(v, bins=bins, range=(lo, hi))
    pr = h[h > 0] / h.sum()
    out["entropy"] = float(-(pr * np.log2(pr)).sum()) + 0.0
    return out


# ------------------------------------------------------------------ şekil
def shape(rp):
    a, per = float(rp.area), float(rp.perimeter)
    maj, mnr = float(rp.axis_major_length), float(rp.axis_minor_length)
    return {"area": a, "perimeter": per,
            "circularity": 4 * math.pi * a / per ** 2 if per > 0 else NA,
            "eccentricity": float(rp.eccentricity), "solidity": float(rp.solidity),
            "major_axis": maj, "minor_axis": mnr, "axis_ratio": maj / mnr if mnr > 0 else NA}


# ------------------------------------------------------------------ doku (maske içi GLCM)
def quantize(x01, L):
    return np.minimum(L - 1, np.floor(L * np.clip(x01, 0, 1))).astype(np.int32)


def glcm_props(q, mask, L=C.GLCM_L, d=C.GLCM_D):
    """Yalnızca iki ucu da maske içinde olan piksel çiftleri. Maske dışı = L (gözcü düzey), sonra atılır."""
    g = np.where(mask, q, L).astype(np.uint8)
    P = graycomatrix(g, [d], ANGLES, levels=L + 1, symmetric=True, normed=False)[:L, :L, 0, :].astype(np.float64)
    i, j = np.mgrid[0:L, 0:L]
    vals = {k: [] for k in C.F_TEX}
    for a in range(P.shape[2]):
        tot = P[:, :, a].sum()
        if tot <= 0:
            continue
        p = P[:, :, a] / tot
        asm = (p ** 2).sum()
        mu = (i * p).sum(); var = ((i - mu) ** 2 * p).sum()     # simetrik: μi = μj, σi = σj
        vals["contrast"].append(((i - j) ** 2 * p).sum())
        vals["dissimilarity"].append((np.abs(i - j) * p).sum())
        vals["homogeneity"].append((p / (1 + (i - j) ** 2)).sum())
        vals["asm"].append(asm)
        vals["energy"].append(math.sqrt(asm))
        vals["correlation"].append(((i - mu) * (j - mu) * p).sum() / var if var > 0 else NA)
        nz = p[p > 0]
        vals["joint_entropy"].append(float(-(nz * np.log2(nz)).sum()) + 0.0)
        vals["max_prob"].append(p.max())
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, v in vals.items():
            v = np.array(v, dtype=float)
            out[k] = float(np.nanmean(v)) if v.size and not np.all(np.isnan(v)) else NA
    out["_n_angles"] = len(vals["contrast"])
    return out


# ------------------------------------------------------------------ D07 ön işleme sürümleri
def variant_minmax(img):
    x = img.astype(np.float64)
    lo, hi = x.min(), x.max()
    if hi == lo:
        return np.zeros_like(x), True
    return (x - lo) / (hi - lo), False


def variant_clahe(img):
    mm, const = variant_minmax(img)
    u8 = np.rint(mm * 255).astype(np.uint8)
    cl = cv2.createCLAHE(**C.CLAHE_D07).apply(u8)
    return cl.astype(np.float64) / 255.0, const


# ------------------------------------------------------------------ bir karedeki bütün nesneler
def frame_cells(img, lbl, lo, hi, border, meta, L=C.GLCM_L, d=C.GLCM_D, variants=True):
    """Kenara değmeyen her nesne için ham 24 + (mm_*, cl_* ön işleme sürümleri) + D15 normalize doku."""
    raw = img.astype(np.float64)
    if variants:
        mm, const = variant_minmax(img)
        cl, _ = variant_clahe(img)
    rows = []
    for rp in regionprops(lbl):
        if rp.label in border:
            continue
        r0, c0, r1, c1 = rp.bbox
        m = rp.image
        row = dict(meta)
        row.update({"obj_id": int(rp.label), "cy": round(rp.centroid[0], 1), "cx": round(rp.centroid[1], 1)})
        sh = shape(rp)
        v = raw[r0:r1, c0:c1]
        fo = first_order(v[m], lo, hi)
        tx = glcm_props(quantize((np.clip(v, lo, hi) - lo) / (hi - lo), L), m, L, d)
        row.update(fo); row.update(sh); row.update({k: tx[k] for k in C.F_TEX})
        row["glcm_valid_angles"] = tx["_n_angles"]
        if variants:
            row["frame_constant"] = bool(const)
            for pre, im in (("mm_", mm), ("cl_", cl)):
                vv = im[r0:r1, c0:c1]
                f2 = first_order(vv[m], 0.0, 1.0)
                t2 = glcm_props(quantize(vv, L), m, L, d)
                row.update({pre + k: f2[k] for k in C.F_FIRST})
                row.update({pre + k: sh[k] for k in C.F_SHAPE})
                row.update({pre + k: t2[k] for k in C.F_TEX})
            # D15: çekirdek içi min–maks normalizasyon
            px = v[m]
            mn, mx = float(px.min()), float(px.max())
            row["n_m"], row["n_M"] = mn, mx
            if mx > mn:
                t3 = glcm_props(quantize((v - mn) / (mx - mn), 32), m, 32, 1)
                row.update({"n_" + k: t3[k] for k in C.F_TEX})
                row["n_constant"] = False
            else:
                row.update({"n_" + k: NA for k in C.F_TEX})
                row["n_constant"] = True
        rows.append(row)
    return rows


def frame_summary(cells, frames, cols=C.F_ALL):
    """Kare düzeyinde 72 sütun: her öznitelik için ortalama, popülasyon std (ddof=0) ve medyan."""
    keys = ["method", "sequence", "frame", "split", "label"]
    g = cells.groupby(keys)[cols]
    mean = g.mean().add_suffix("__mean")
    std = g.std(ddof=0).add_suffix("__std")
    med = g.median().add_suffix("__median")
    agg = pd.concat([mean, std, med], axis=1).reset_index()
    agg["n_cells"] = cells.groupby(keys).size().values
    # hiç geçerli çekirdeği olmayan kareler de listede kalır (karar yok)
    base = frames[keys].drop_duplicates()
    out = base.merge(agg, on=keys, how="left")
    out["n_cells"] = out["n_cells"].fillna(0).astype(int)
    order = [f"{c}__{s}" for c in cols for s in ("mean", "std", "median")]
    return out[keys + ["n_cells"] + order]


def glcm_experiment(objs, settings=((16, 1), (16, 2), (32, 1), (32, 2))):
    """objs: [(method, label, raw_crop, mask, lo, hi)] → ayar başına kontrast/homojenlik ve geçerli nesne sayısı."""
    rows = []
    for L, d in settings:
        for meth, lab, v, m, lo, hi in objs:
            t = glcm_props(quantize((np.clip(v, lo, hi) - lo) / (hi - lo), L), m, L, d)
            rows.append({"method": meth, "label": lab, "L": L, "d": d, "contrast": t["contrast"],
                         "homogeneity": t["homogeneity"], "valid": t["_n_angles"] > 0})
    df = pd.DataFrame(rows)
    out = []
    for (meth, L, d), g in df.groupby(["method", "L", "d"]):
        r = {"method": meth, "L": L, "d": d, "n_nesne": len(g), "n_gecerli": int(g["valid"].sum())}
        for f in ("contrast", "homogeneity"):
            a, b = g[g.label == 0][f].dropna(), g[g.label == 1][f].dropna()
            r[f"{f}_01"], r[f"{f}_02"] = a.mean(), b.mean()
            r[f"{f}_fisher"] = (b.mean() - a.mean()) ** 2 / (a.var(ddof=1) + b.var(ddof=1) + C.EPS) if len(a) > 1 and len(b) > 1 else np.nan
        out.append(r)
    return pd.DataFrame(out)
