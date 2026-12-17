"""Aşama 1: A (klasik) ve B (U-Net) maskeleri, ortak son işlem, segmentasyon ve sayım ölçütleri."""
import os
import time

import cv2
import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from . import fconfig as C
from .pipeline_vize import filter_by_area, run_pipeline

_SE = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# ------------------------------------------------------------------ A yöntemi (vize M5)
def a_binary(img, cfg=C.A_CONFIG_VIZE):
    """Vize pipeline'ının (pipeline_vize.run_pipeline) nesne ayırma ÖNCESİ ikili maskesi."""
    _, _, _, st = run_pipeline(img, cfg, return_stages=True)
    return st["morph"] > 0


def separate(binary, min_area, ws_min_dist):
    """Vizedeki nesne ayırmanın birebir aynısı: 8-bağlı bileşen → alan filtresi → EDT →
    peak_local_max → işaretçi kontrollü watershed → alan filtresi."""
    _, cc = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
    labels, _ = filter_by_area(cc.astype(np.int32), min_area)
    clean = (labels > 0).astype(np.uint8) * 255
    dist = ndimage.distance_transform_edt(clean)
    coords = peak_local_max(dist, min_distance=ws_min_dist, labels=clean)
    peaks = np.zeros(dist.shape, dtype=bool)
    peaks[tuple(coords.T)] = True
    markers, _ = ndimage.label(peaks)
    ws = watershed(-dist, markers, mask=clean)
    out, _ = filter_by_area(ws.astype(np.int32), min_area)
    return out


def a_vize_labels(img, cfg=C.A_CONFIG_VIZE):
    """Vizedeki haliyle A (delik doldurma yok) – doğrudan vize kodu."""
    return run_pipeline(img, cfg)[1]


def postprocess(binary, post=C.POST):
    """Ortak son işlem (A ve B): delik doldurma → küçük bileşen silme + watershed (vize ayırması)."""
    b = ndimage.binary_fill_holes(binary) if post["fill_holes"] else binary
    return separate(b, post["min_area"], post["ws_min_dist"])


def run_a(img, post=C.POST):
    t0 = time.perf_counter()
    b = a_binary(img)
    lbl = postprocess(b, post)
    return b, lbl, (time.perf_counter() - t0) * 1000


# ------------------------------------------------------------------ B yöntemi (U-Net maskeleri)
def b_mask_path(s, i):
    return os.path.join(C.UNET_DIR, "binary", s, f"t{i:03d}.png")


def load_b(s, i):
    m = cv2.imread(b_mask_path(s, i), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(b_mask_path(s, i))
    return m > 0


def run_b_post(binary, post=C.POST):
    t0 = time.perf_counter()
    lbl = postprocess(binary, post)
    return lbl, (time.perf_counter() - t0) * 1000


# ------------------------------------------------------------------ ölçütler
def tra_coverage(mask, tra):
    """TRA işaretlerinden kaçının ön planla örtüştüğü (son işlemde gerçek çekirdek kaybı kontrolü)."""
    ids = [int(v) for v in np.unique(tra) if v > 0]
    hit = sum(bool(np.any(mask[tra == t])) for t in ids)
    return hit, len(ids)


def border_ids(lbl):
    e = np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]])
    return set(int(v) for v in np.unique(e) if v > 0)


def pixel_metrics(pred, ref, region=None):
    if region is not None:
        pred, ref = pred[region], ref[region]
    tp = int(np.count_nonzero(pred & ref))
    fp = int(np.count_nonzero(pred & ~ref))
    fn = int(np.count_nonzero(~pred & ref))
    na = float("nan")
    return {"tp": tp, "fp": fp, "fn": fn,
            "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else na,
            "iou": tp / (tp + fp + fn) if (tp + fp + fn) else na,
            "precision": tp / (tp + fp) if (tp + fp) else na,
            "recall": tp / (tp + fn) if (tp + fn) else na}


def gt_coverage(gt, tra, full_thr=0.98, dilate_px=10):
    """GT/SEG kapsamı: TRA işaretlerinin GT nesneleriyle örtüşme oranı.

    oran ≥ full_thr → tam kare değerlendirme; aksi halde yalnızca GT nesnelerinin çevresindeki
    (dilate_px genişletilmiş) bölge değerlendirilir; eksik GT etiketleri arka plan sayılmaz.
    """
    ids = [int(v) for v in np.unique(tra) if v > 0]
    if not ids:
        return 0.0, "NA", None
    fg = gt > 0
    cov = np.mean([np.any(fg[tra == t]) for t in ids])
    if cov >= full_thr:
        return float(cov), "tam", None
    region = cv2.dilate(fg.astype(np.uint8), _SE(2 * dilate_px + 1)) > 0
    return float(cov), "kismi", region


def count_errors(n_pred, n_ref):
    return n_pred - n_ref


def summarize(df, keys, n_col="n_kare"):
    """Kare bazlı ölçütlerden sekans/grup özeti: piksel ölçütleri ortalaması, sayım MAE/RMSE/bias/tam eşleşme."""
    import pandas as pd
    out = []
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        e = g["count_err"].dropna()
        row = dict(zip(keys, k))
        row.update({"n_sayim": len(e), "MAE": e.abs().mean(), "RMSE": float(np.sqrt((e ** 2).mean())) if len(e) else np.nan,
                    "bias": e.mean(), "tam_eslesme": (e == 0).mean() if len(e) else np.nan,
                    "ms_kare": g["ms"].mean()})
        for ref in ("st", "gt"):
            v = g.dropna(subset=[f"{ref}_dice"])
            row[f"n_{ref}"] = len(v)
            for m in ("dice", "iou", "precision", "recall"):
                row[f"{ref}_{m}"] = v[f"{ref}_{m}"].mean() if len(v) else np.nan
        out.append(row)
    return pd.DataFrame(out)
