"""Veri indirme, okuma ve envanter (Ödev s.2)."""
import glob
import json
import os
import urllib.request
import zipfile

import cv2
import numpy as np
import pandas as pd

from . import fconfig as C


def download():
    os.makedirs(C.DATA_ROOT, exist_ok=True)
    if not os.path.isdir(C.BASE):
        z = os.path.join(C.DATA_ROOT, "Fluo-N2DH-GOWT1.zip")
        if not os.path.exists(z):
            print("Veri seti indiriliyor...")
            urllib.request.urlretrieve(C.DATA_URL, z)
        with zipfile.ZipFile(z) as f:
            f.extractall(C.DATA_ROOT)
    return C.BASE


def path_img(s, i):
    return os.path.join(C.BASE, s, f"t{i:03d}.tif")


def path_st(s, i):
    return os.path.join(C.BASE, f"{s}_ST", "SEG", f"man_seg{i:03d}.tif")


def path_gt(s, i):
    return os.path.join(C.BASE, f"{s}_GT", "SEG", f"man_seg{i:03d}.tif")


def path_tra(s, i):
    return os.path.join(C.BASE, f"{s}_GT", "TRA", f"man_track{i:03d}.tif")


def read(path):
    return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def read_img(s, i):
    return read(path_img(s, i))


def inventory():
    """split.csv: sekans, kare, blok, boyut, tip, yoğunluk aralığı ve referans dosyaları."""
    rows = []
    for s in C.SEQS:
        files = sorted(glob.glob(os.path.join(C.BASE, s, "t*.tif")),
                       key=lambda f: int(os.path.basename(f)[1:4]))
        assert len(files) == C.N_FRAMES, f"{s}: {len(files)} kare"
        for i in range(C.N_FRAMES):
            im = read_img(s, i)
            rows.append({"sequence": s, "frame": i, "split": C.block(i), "label": C.LABEL[s],
                         "height": im.shape[0], "width": im.shape[1], "dtype": str(im.dtype),
                         "min": int(im.min()), "max": int(im.max()), "mean": round(float(im.mean()), 3),
                         "gt_seg": int(os.path.exists(path_gt(s, i))),
                         "st_seg": int(os.path.exists(path_st(s, i))),
                         "tra": int(os.path.exists(path_tra(s, i)))})
    df = pd.DataFrame(rows)
    df["sequence"] = df["sequence"].astype(str)
    return df


def load_split(path):
    return pd.read_csv(path, dtype={"sequence": str})


def tra_ids(s, i):
    t = read(path_tra(s, i))
    return set(int(v) for v in np.unique(t) if v > 0)


def track_overlap(split):
    """Sekans içinde blokların TRA kimlik kesişimleri (aynı çekirdeğin bloklar arası tekrarı)."""
    rows = []
    for s in C.SEQS:
        ids = {}
        for g in ("train", "val", "test"):
            ids[g] = set()
            for i in split[(split.sequence == s) & (split.split == g)].frame:
                ids[g] |= tra_ids(s, int(i))
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            inter = ids[a] & ids[b]
            rows.append({"sequence": s, "blok_a": a, "blok_b": b, "n_a": len(ids[a]), "n_b": len(ids[b]),
                         "ortak_iz": len(inter), "oran_b": round(len(inter) / max(1, len(ids[b])), 3)})
    return pd.DataFrame(rows)


def vize_overlap(split):
    """Vizede (4 seed) kullanılan karelerin final bloklarıyla örtüşmesi."""
    vz = json.load(open(os.path.join(os.path.dirname(__file__), "vize_frames.json")))
    rows = []
    for s in C.SEQS:
        used = set(vz.get(s, []))
        for g in ("train", "val", "test", "buffer"):
            fr = set(split[(split.sequence == s) & (split.split == g)].frame.astype(int))
            rows.append({"sequence": s, "blok": g, "kare": len(fr), "vizede_kullanilan": len(fr & used),
                         "kareler": " ".join(map(str, sorted(fr & used)))})
    return pd.DataFrame(rows)


def dev_range(split):
    """Yoğunluk sınırları: iki sekansın geliştirme karelerindeki ortak min ve maks (Ödev s.6)."""
    d = split[split.split == "train"]
    return int(d["min"].min()), int(d["max"].max())
