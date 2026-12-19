"""Final projesinin bütün aşamaları. main.ipynb bu fonksiyonları sırayla çağırır.

Kilit düzeni (Ödev s.9): stage1–stage4 test referansına bakmaz; test tahminleri predictions.csv'ye,
ayarlar config.json'a yazılır ve ilk commit yapılır. stage5 (test ölçütleri) ancak bu iki dosya
commit edilmiş ve değişmemişse çalışır.
"""
import json
import os
import subprocess
import time

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from . import classify as K
from . import data as D
from . import features as F
from . import fconfig as C
from . import segment as S

CACHE = C.p("cache")                       # etiket görüntüleri (GitHub'a gitmez)
FMT = "%.6g"
METHODS = ("A", "B")


def _csv(df, path):
    df.to_csv(path, index=False, float_format=FMT)
    return path


def _lbl_path(m, s, i):
    return os.path.join(CACHE, m, f"{s}_{i:03d}.png")


def save_lbl(m, s, i, lbl):
    os.makedirs(os.path.join(CACHE, m), exist_ok=True)
    assert lbl.max() < 65535
    cv2.imwrite(_lbl_path(m, s, i), lbl.astype(np.uint16))


def load_lbl(m, s, i):
    return cv2.imread(_lbl_path(m, s, i), cv2.IMREAD_UNCHANGED).astype(np.int32)


def frames_of(split, groups=("train", "val", "test")):
    d = split[split.split.isin(groups)]
    return [(r.sequence, int(r.frame), r.split, int(r.label)) for r in d.itertuples()]


# =========================================================================== 1. veri ve bölme
def stage1_split():
    D.download()
    split = D.inventory()
    _csv(split, C.p("split.csv"))
    tro = D.track_overlap(split)
    _csv(tro, os.path.join(C.RES, "track_overlap.csv"))
    vz = D.vize_overlap(split)
    _csv(vz, os.path.join(C.RES, "vize_overlap.csv"))
    return split, tro, vz


# =========================================================================== 2. segmentasyon
def iou_table(pred, ref):
    """Nesne çiftleri için kesişim/birleşim tablosu."""
    pa = np.bincount(pred.ravel()); ra = np.bincount(ref.ravel())
    m = (pred > 0) & (ref > 0)
    code = pred[m].astype(np.int64) * (int(ref.max()) + 1) + ref[m]
    u, cnt = np.unique(code, return_counts=True)
    p_, r_ = u // (int(ref.max()) + 1), u % (int(ref.max()) + 1)
    inter = pd.DataFrame({"p": p_, "r": r_, "inter": cnt})
    inter["iou"] = inter.inter / (pa[inter.p] + ra[inter.r] - inter.inter)
    return inter


def match(pred, ref, thr=0.5):
    """IoU ≥ thr ile açgözlü bire bir eşleme (büyük IoU önce)."""
    t = iou_table(pred, ref).sort_values("iou", ascending=False, kind="stable")
    used_p, used_r, pairs = set(), set(), []
    for r in t[t.iou >= thr].itertuples():
        if r.p not in used_p and r.r not in used_r:
            used_p.add(r.p); used_r.add(r.r); pairs.append((int(r.p), int(r.r), float(r.iou)))
    return pairs, t


def seg_reference_metrics(s, i, binary_pred, n_pred):
    """ST, GT (kapsam denetimli) ve TRA sayım ölçütleri."""
    row = {}
    st = D.read(D.path_st(s, i)) if os.path.exists(D.path_st(s, i)) else None
    if st is not None:
        row.update({f"st_{k}": v for k, v in S.pixel_metrics(binary_pred, st > 0).items() if k not in ("tp", "fp", "fn")})
    tra = D.read(D.path_tra(s, i)) if os.path.exists(D.path_tra(s, i)) else None
    if os.path.exists(D.path_gt(s, i)) and tra is not None:
        gt = D.read(D.path_gt(s, i))
        cov, mode, region = S.gt_coverage(gt, tra)
        row.update({"gt_coverage": cov, "gt_mode": mode})
        row.update({f"gt_{k}": v for k, v in S.pixel_metrics(binary_pred, gt > 0, region).items() if k not in ("tp", "fp", "fn")})
    else:
        row["gt_mode"] = "yok"
    if tra is not None:
        n_tra = len([v for v in np.unique(tra) if v > 0])
        row.update({"n_tra": n_tra, "count_err": n_pred - n_tra})
    return row


def stage2_segment(split, unet_timing=True, log=print):
    """A ve B maskeleri; test kareleri için yalnızca tahmin (sayı, süre) – referans OKUNMAZ."""
    rows, t0 = [], time.time()
    keys = frames_of(split)
    for n, (s, i, g, lab) in enumerate(keys):
        img = D.read_img(s, i)
        a_bin, a_lbl, a_ms = S.run_a(img)
        b_bin = S.load_b(s, i)
        b_lbl, b_ms = S.run_b_post(b_bin)
        for m, b, lbl, ms in (("A", a_bin, a_lbl, a_ms), ("B", b_bin, b_lbl, b_ms)):
            save_lbl(m, s, i, lbl)
            r = {"method": m, "sequence": s, "frame": i, "split": g, "label": lab,
                 "n_pred": int(lbl.max()), "n_border": len(S.border_ids(lbl)), "ms_post": ms,
                 "fg_ratio": float((lbl > 0).mean())}
            if g != "test":
                r.update(seg_reference_metrics(s, i, lbl > 0, r["n_pred"]))
            rows.append(r)
        if n % 40 == 0:
            log(f"  segmentasyon {n + 1}/{len(keys)}  ({time.time() - t0:.0f} s)")
    seg = pd.DataFrame(rows)
    seg["ms_infer"] = np.nan
    seg.loc[seg.method == "A", "ms_infer"] = 0.0          # A'nın bütün süresi ms_post içinde
    info = {"device": "-", "mask_agreement": None}
    if unet_timing:
        from .unet_timing import time_inference
        ucfg = unet_config()
        sub = [(s, i, D.read_img(s, i)) for s, i, g, _ in keys if g in ("val", "test")]
        chk = {(s, i): S.load_b(s, i) for s, i, _ in sub[:6]}
        tm, dev, agree = time_inference(sub, ucfg.get("lo", 0), ucfg.get("hi", 255), chk)
        info = {"device": dev, "mask_agreement": agree}
        for (s, i), ms in tm.items():
            seg.loc[(seg.method == "B") & (seg.sequence == s) & (seg.frame == i), "ms_infer"] = ms
    seg["ms"] = seg.ms_post + seg.ms_infer
    _csv(seg, os.path.join(CACHE, "segmentation_raw.csv"))
    json.dump(info, open(os.path.join(CACHE, "unet_timing.json"), "w"))
    return seg, info


def fill_holes_comparison(split):
    """Son işlem seçimi (yalnızca doğrulama): delik doldurma kapalı/açık; son işlem öncesi/sonrası
    TRA işaretlerinin kapsanması ile gerçek çekirdek kaybı kontrolü."""
    rows = []
    for s, i, g, lab in frames_of(split, ("val",)):
        img = D.read_img(s, i)
        tra = D.read(D.path_tra(s, i))
        pre = {"A": S.a_binary(img), "B": S.load_b(s, i)}
        for m in METHODS:
            hit0, n = S.tra_coverage(pre[m], tra)
            for fh in (False, True):
                lbl = S.postprocess(pre[m], dict(C.POST, fill_holes=fh))
                hit1, _ = S.tra_coverage(lbl > 0, tra)
                r = {"method": m, "fill_holes": fh, "secilen": fh == C.POST["fill_holes"], "sequence": s, "frame": i,
                     "n_pred": int(lbl.max()), "n_pre_bilesen": int(ndimage.label(pre[m], np.ones((3, 3)))[1]),
                     "tra_kapsanan_once": hit0, "tra_kapsanan_sonra": hit1, "tra_n": n,
                     "fg_once": float(pre[m].mean()), "fg_sonra": float((lbl > 0).mean())}
                r.update(seg_reference_metrics(s, i, lbl > 0, r["n_pred"]))
                rows.append(r)
    df = pd.DataFrame(rows)
    _csv(df, os.path.join(C.RES, "fill_holes_val.csv"))
    return df


def unet_config():
    p = os.path.join(C.UNET_DIR, "config.json")
    return json.load(open(p)) if os.path.exists(p) else {}


# =========================================================================== 3. öznitelikler
def stage3_features(split, lo, hi, log=print):
    cells, b3, t0 = [], [], time.time()
    keys = frames_of(split)
    se3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))           # disk yarıçap 3
    for n, (s, i, g, lab) in enumerate(keys):
        img = D.read_img(s, i)
        lbls = {m: load_lbl(m, s, i) for m in METHODS}
        for m in METHODS:
            meta = {"method": m, "sequence": s, "frame": i, "split": g, "label": lab}
            cells += F.frame_cells(img, lbls[m], lo, hi, S.border_ids(lbls[m]), meta)
        # B3: arka plan = A ∪ B'nin 3 piksel genişletilmişinin tümleyeni
        fg = ((lbls["A"] > 0) | (lbls["B"] > 0)).astype(np.uint8)
        bg = cv2.dilate(fg, se3) == 0
        r = {"sequence": s, "frame": i, "split": g, "label": lab,
             "frame_mean": float(np.clip(img.astype(float), lo, hi).mean()), "bg_ratio": float(bg.mean())}
        fo = F.first_order(img[bg], lo, hi) if bg.any() else {k: np.nan for k in C.F_FIRST}
        r.update({f"bg_{k}": v for k, v in fo.items()})
        b3.append(r)
        if n % 40 == 0:
            log(f"  öznitelik {n + 1}/{len(keys)}  ({time.time() - t0:.0f} s)")
    cells = pd.DataFrame(cells)
    main_cols = ["method", "sequence", "frame", "split", "label", "obj_id", "cy", "cx"] + C.F_ALL + ["glcm_valid_angles"]
    _csv(cells[main_cols], C.p("cells.csv"))
    _csv(cells, os.path.join(CACHE, "cells_full.csv"))
    fl = split[split.split.isin(["train", "val", "test"])].assign(method="A")
    fl = pd.concat([fl, fl.assign(method="B")])
    frames72 = F.frame_summary(cells, fl)
    _csv(frames72, C.p("frames.csv"))
    b3 = pd.DataFrame(b3)
    _csv(b3, os.path.join(C.RES, "b3_frame_background.csv"))
    return cells, frames72, b3


def glcm_setting_experiment(split, lo, hi, step=6):
    """L ∈ {16, 32} × d ∈ {1, 2}: geliştirme kümesinin küçük alt kümesi (her sekanstan her 6. kare)."""
    objs = []
    for s, i, g, lab in frames_of(split, ("train",)):
        if (i - 43) % step:
            continue
        img = D.read_img(s, i).astype(float)
        for m in METHODS:
            lbl = load_lbl(m, s, i)
            bd = S.border_ids(lbl)
            for rp in __import__("skimage.measure", fromlist=["regionprops"]).regionprops(lbl):
                if rp.label in bd:
                    continue
                r0, c0, r1, c1 = rp.bbox
                objs.append((m, lab, img[r0:r1, c0:c1], rp.image, lo, hi))
    df = F.glcm_experiment(objs)
    _csv(df, os.path.join(C.RES, "glcm_L_d.csv"))
    return df


# =========================================================================== 4. sınıflandırma (test ölçütü YOK)
def stage4_classify(cells_full, frames72, split, b3):
    fl = split[split.split.isin(["val", "test"])][["sequence", "frame", "split", "label"]]
    cps, fps, infos, sels = [], [], {}, []
    for m in METHODS:
        cp, fp, info = K.run_method(m, cells_full, frames72, fl)
        cps.append(cp); fps.append(fp); infos[m] = info
        for lvl, key in (("cekirdek_24", "sep24"), ("kare_72", "sep72")):
            t = info[key].copy(); t.insert(0, "level", lvl); t.insert(0, "method", m); sels.append(t)
    # B3 bonus: kare ortalaması + arka plan 8 + çekirdek ortalamalarının kare ortalaması (yönteme göre)
    for m in METHODS:
        nm = (cells_full[cells_full.method == m].groupby(["sequence", "frame"])["mean"].mean()
              .rename("nuc_mean_mean").reset_index())
        t = b3.merge(nm, on=["sequence", "frame"], how="left")
        cols = ["frame_mean"] + [f"bg_{k}" for k in C.F_FIRST] + ["nuc_mean_mean"]
        dev = t[t.split == "train"]
        pr = K.Prep(dev, cols)
        c0, c1 = K.centroid_fit(pr.z(dev), dev.label.to_numpy())
        for grp in ("val", "test"):
            d = t[t.split == grp]
            p_, d0, d1 = K.centroid_predict(pr.z(d), c0, c1)
            out = d[["sequence", "frame", "label"]].rename(columns={"label": "y_true"}).copy()
            out["y_pred"], out["d0"], out["d1"] = p_, d0, d1
            out["method"], out["experiment"], out["group"], out["unit"] = m, "B3", grp, "kare"
            fps.append(out)
    cp = pd.concat(cps, ignore_index=True)
    fp = pd.concat(fps, ignore_index=True)
    pred = pd.concat([cp, fp], ignore_index=True)
    cols = ["method", "experiment", "unit", "group", "sequence", "frame", "obj_id", "y_true", "y_pred",
            "d0", "d1", "n0", "n1", "n_cells", "reason", "source"]
    pred = pred.reindex(columns=cols)
    pred["obj_id"] = pred.obj_id.astype("Int64")
    pred = pred.sort_values(["method", "experiment", "group", "sequence", "frame", "obj_id"], kind="stable")
    # test gerçek etiketleri (sınıf = sekans, dosya adından gelir) kilide YAZILMAZ
    pred_lock = pred.drop(columns=["y_true"]).copy()
    _csv(pred_lock, C.p("predictions.csv"))
    sel = pd.concat(sels, ignore_index=True)
    _csv(sel, C.p("selection.csv"))
    met_val = K.score(pred[pred.group == "val"])
    _csv(met_val, os.path.join(C.RES, "metrics_val.csv"))
    return pred, sel, infos, met_val


def write_config(infos, lo, hi, seg_info=None):
    u = unet_config()
    cfg = {
        "grup": [{"ad": a, "numara": n} for a, n in C.GRUP],
        "seed_kaynagi": {"ad": C.GRUP[0][0], "son_bes": C.SON_BES, "seed": C.SEED},
        "veri": {"set": "Fluo-N2DH-GOWT1", "bloklar": {"test": "000-016", "dogrulama": "022-037",
                 "gelistirme": "043-091", "tampon": "017-021, 038-042"}, "sinif": C.LABEL},
        "yontem_A": {"aciklama": "Vize grup nihai yöntemi M5 (nesne ayırma öncesi ikili maske)", **C.A_CONFIG_VIZE},
        "yontem_B": {"aciklama": "UNet_Starter_v2, sıfırdan eğitim, PILOT=False",
                     **{k: u.get(k) for k in ("seed", "pilot", "best_epoch", "val_dice", "lo", "hi", "patch", "batch")}},
        "ortak_son_islem": C.POST,
        "oznitelik": {"yogunluk_araligi_lo_hi": [lo, hi], "entropi_kutu": C.ENTROPY_BINS, "glcm_L": C.GLCM_L,
                      "glcm_d": C.GLCM_D, "glcm_acilar": list(C.GLCM_ANGLES_DEG), "D07_clahe": dict(C.CLAHE_D07, tileGridSize=list(C.CLAHE_D07["tileGridSize"])),
                      "D15": "şekil 8 + çekirdek içi min-maks normalize doku 8 (L=32, d=1)"},
        "secim": {"spearman_esik": C.SPEARMAN_MAX, "epsilon": C.EPS, "ilk_k": list(C.TOPK)},
    }
    for m, info in infos.items():
        cfg[f"secim_{m}"] = {"cekirdek_sirasi": info["order24"], "kare_sirasi_ilk10": info["order72"][:10],
                            "D08": info["order24"][:10], "D09": info["order24"][:5], "D10": info["order24"][:3],
                            "D11": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in info["D11"].items()},
                            "D12_secim": info["D12_choice"],
                            "D12_dogrulama_BA": {k: round(float(v), 6) for k, v in info["D12_val_ba"].items()},
                            "D15_sabit_cekirdek": info["n_D15_constant"]}
    with open(C.p("config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


# =========================================================================== kilit
def lock_status(paths=("config.json", "predictions.csv")):
    for p in paths:
        fp = C.p(p)
        if not os.path.exists(fp):
            return False, f"{p} yok"
        r = subprocess.run(["git", "ls-files", "--error-unmatch", p], capture_output=True, cwd=C.REPO)
        if r.returncode != 0:
            return False, f"{p} henüz commit edilmemiş"
        r = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", p], cwd=C.REPO)
        if r.returncode != 0:
            return False, f"{p} commit edilen sürümden farklı (ayarlar/tahminler değişmiş)"
    r = subprocess.run(["git", "log", "-1", "--format=%h", "--", "predictions.csv"], capture_output=True, text=True, cwd=C.REPO)
    return True, f"kilit commit'i: {r.stdout.strip()}"


# =========================================================================== 5. test ölçütleri (kilitten sonra)
def stage5_test(split, seg_raw, pred_full):
    ok, msg = lock_status()
    if not ok:
        raise RuntimeError("Test ölçütleri kilitli: " + msg)
    seg = seg_raw.copy()
    for idx, r in seg[seg.split == "test"].iterrows():
        lbl = load_lbl(r.method, r.sequence, int(r.frame))
        for k, v in seg_reference_metrics(r.sequence, int(r.frame), lbl > 0, int(r.n_pred)).items():
            seg.loc[idx, k] = v
    _csv(seg, C.p("segmentation.csv"))
    seg_sum = S.summarize(seg.assign(ms=seg.ms), ["method", "split", "sequence"])
    seg_all = S.summarize(seg.assign(ms=seg.ms), ["method", "split"]).assign(sequence="hepsi")
    seg_sum = pd.concat([seg_sum, seg_all], ignore_index=True)
    _csv(seg_sum, os.path.join(C.RES, "segmentation_summary.csv"))
    # Ödev s.12: predictions.csv'de gerçek sınıf da istenir. Kilit dosyası test etiketini içermez (bilerek);
    # aynı tahminlerin gerçek sınıflı kopyası kilitten sonra yazılır.
    lab = pd.read_csv(C.p("predictions.csv"), dtype={"sequence": str})
    lab.insert(lab.columns.get_loc("y_pred"), "y_true", lab.sequence.map(C.LABEL))
    _csv(lab, C.p("predictions_etiketli.csv"))
    met = K.score(pred_full)
    met.insert(0, "kind", "siniflandirma")
    _csv(met, C.p("metrics.csv"))
    return seg, seg_sum, met, msg


# =========================================================================== kontroller ve bonuslar
def boundary_error(split, lo, hi, groups=("train", "val")):
    """GT'ye IoU ≥ 0.5 ile eşleşen çekirdeklerde öznitelik farkları (test hariç; kilitten sonra test de eklenebilir)."""
    rows = []
    for s, i, g, lab in frames_of(split, groups):
        if not os.path.exists(D.path_gt(s, i)):
            continue
        img = D.read_img(s, i)
        gt = D.read(D.path_gt(s, i)).astype(np.int32)
        gtc = {r["obj_id"]: r for r in F.frame_cells(img, gt, lo, hi, S.border_ids(gt), {}, variants=False)}
        for m in METHODS:
            lbl = load_lbl(m, s, i)
            pc = {r["obj_id"]: r for r in F.frame_cells(img, lbl, lo, hi, S.border_ids(lbl), {}, variants=False)}
            pairs, _ = match(lbl, gt)
            for p_, r_, iou in pairs:
                if p_ in pc and r_ in gtc:
                    row = {"method": m, "sequence": s, "frame": i, "split": g, "gt_id": int(r_), "iou": iou}
                    for f in ("area", "perimeter", "circularity", "mean", "contrast", "entropy"):
                        row[f"d_{f}"] = abs(pc[p_][f] - gtc[r_][f])
                        row[f"rel_{f}"] = abs(pc[p_][f] - gtc[r_][f]) / abs(gtc[r_][f]) if gtc[r_][f] else np.nan
                    rows.append(row)
    df = pd.DataFrame(rows)
    # Ödev s.9: karşılaştırma, iki yöntemin de aynı GT çekirdeğiyle eşleştiği nesnelerde yapılır
    key = ["sequence", "frame", "gt_id"]
    both = df.groupby(key).method.nunique().rename("n_yontem").reset_index()
    df = df.merge(both, on=key, how="left")
    df["iki_yontem_ortak"] = df.n_yontem == 2
    df = df.drop(columns="n_yontem")
    _csv(df, os.path.join(C.RES, "boundary_error.csv"))
    return df


def object_errors(split, groups=("val",)):
    """Birleşme / bölünme / yanlış pozitif / kaçırma sayıları (GT bulunan karelerde)."""
    rows, ex = [], []
    for s, i, g, lab in frames_of(split, groups):
        if not os.path.exists(D.path_gt(s, i)):
            continue
        gt = D.read(D.path_gt(s, i)).astype(np.int32)
        tra = D.read(D.path_tra(s, i))
        cov, mode, region = S.gt_coverage(gt, tra)
        for m in METHODS:
            lbl = load_lbl(m, s, i)
            pairs, t = match(lbl, gt)
            # anlamlı örtüşme: nesnenin en az %20'si
            pa = np.bincount(lbl.ravel()); ra = np.bincount(gt.ravel())
            t = t[(t.inter >= 0.2 * pa[t.p]) | (t.inter >= 0.2 * ra[t.r])]
            per_p = t.groupby("p").r.nunique(); per_r = t.groupby("r").p.nunique()
            merged = per_p[per_p >= 2].index.tolist()
            split_ = per_r[per_r >= 2].index.tolist()
            pids = [v for v in np.unique(lbl) if v > 0]
            if region is not None:  # kısmi GT: yalnızca değerlendirme bölgesine düşen tahminler
                pids = [v for v in pids if region[lbl == v].mean() > 0.5]
            fp = [v for v in pids if v not in set(t.p)]
            fn = [int(v) for v in np.unique(gt) if v > 0 and v not in set(t.r)]
            rows.append({"method": m, "sequence": s, "frame": i, "gt_mode": mode, "n_gt": int(len(np.unique(gt)) - 1),
                         "n_pred_region": len(pids), "eslesen": len(pairs), "birlesme": len(merged),
                         "bolunme": len(split_), "yanlis_pozitif": len(fp), "kacirma": len(fn)})
            for kind, ids, src in (("birlesme", merged, "p"), ("bolunme", split_, "r"), ("yanlis_pozitif", fp, "p"), ("kacirma", fn, "r")):
                for v in ids[:3]:
                    ex.append({"method": m, "sequence": s, "frame": i, "kind": kind, "id": int(v), "on": src})
    df = pd.DataFrame(rows)
    _csv(df, os.path.join(C.RES, "object_errors.csv"))
    return df, pd.DataFrame(ex)


def bonus_b2(split, pred_full, groups=("val", "test")):
    """B2: GT ile hem A'da hem B'de eşleşen ortak çekirdeklerde D07 doğruları (2×2)."""
    rows, det = [], []
    p7 = pred_full[(pred_full.experiment == "D07") & (pred_full.unit == "cekirdek")]
    p7 = p7.set_index(["method", "sequence", "frame", "obj_id"])
    for s, i, g, lab in frames_of(split, groups):
        if not os.path.exists(D.path_gt(s, i)):
            continue
        gt = D.read(D.path_gt(s, i)).astype(np.int32)
        mp = {}
        for m in METHODS:
            pairs, _ = match(load_lbl(m, s, i), gt)
            mp[m] = {r_: p_ for p_, r_, _ in pairs}
        for r_ in set(mp["A"]) & set(mp["B"]):
            ka, kb = ("A", s, i, mp["A"][r_]), ("B", s, i, mp["B"][r_])
            if ka in p7.index and kb in p7.index:
                det.append({"group": g, "sequence": s, "frame": i, "gt_id": r_, "y_true": lab,
                            "A_dogru": int(p7.loc[ka, "y_pred"] == lab), "B_dogru": int(p7.loc[kb, "y_pred"] == lab)})
    det = pd.DataFrame(det)
    if len(det):
        for g, d in det.groupby("group"):
            for a in (1, 0):
                for b in (1, 0):
                    rows.append({"group": g, "A_dogru": a, "B_dogru": b,
                                 "n": int(((d.A_dogru == a) & (d.B_dogru == b)).sum())})
    out = pd.DataFrame(rows)
    _csv(det, os.path.join(C.RES, "b2_common_nuclei.csv"))
    _csv(out, os.path.join(C.RES, "b2_table.csv"))
    return out, det


def bonus_b4(split, pred_full):
    """B4: tahmin nesnelerini TRA izlerine bağla; test izlerinin geliştirmede görülme oranı;
    D07 test başarısı ortak iz / yeni iz alt kümelerinde."""
    link = []
    for s, i, g, lab in frames_of(split):
        tra = D.read(D.path_tra(s, i)).astype(np.int64)
        for m in METHODS:
            lbl = load_lbl(m, s, i)
            msk = (lbl > 0) & (tra > 0)
            if not msk.any():
                continue
            code = lbl[msk].astype(np.int64) * (int(tra.max()) + 1) + tra[msk]
            u, c = np.unique(code, return_counts=True)
            t = pd.DataFrame({"obj_id": u // (int(tra.max()) + 1), "track": u % (int(tra.max()) + 1), "px": c})
            t = t.sort_values(["obj_id", "px"], ascending=[True, False]).drop_duplicates("obj_id")
            t["method"], t["sequence"], t["frame"], t["split"] = m, s, i, g
            link.append(t)
    link = pd.concat(link, ignore_index=True)
    dev_tracks = set(map(tuple, link[link.split == "train"][["method", "sequence", "track"]].values))
    link["dev_izi"] = [(m, s, t) in dev_tracks for m, s, t in link[["method", "sequence", "track"]].values]
    _csv(link, os.path.join(C.RES, "b4_track_links.csv"))
    rows = []
    for m in METHODS:
        for s in C.SEQS:
            tt = link[(link.method == m) & (link.sequence == s) & (link.split == "test")].drop_duplicates("track")
            rows.append({"method": m, "sequence": s, "test_iz": len(tt), "dev_de_gorulen": int(tt.dev_izi.sum()),
                         "oran": tt.dev_izi.mean() if len(tt) else np.nan})
    seen = pd.DataFrame(rows)
    p7 = pred_full[(pred_full.experiment == "D07") & (pred_full.group == "test")]
    p7 = p7.merge(link[["method", "sequence", "frame", "obj_id", "dev_izi"]], on=["method", "sequence", "frame", "obj_id"], how="left")
    p7["alt_kume"] = np.where(p7.dev_izi.isna(), "izsiz", np.where(p7.dev_izi == True, "ortak_iz", "yeni_iz"))  # noqa: E712
    sub = []
    for (m, a), d in p7.groupby(["method", "alt_kume"]):
        r = {"method": m, "alt_kume": a}; r.update(K.metrics(d.y_true, d.y_pred)); sub.append(r)
    for m, d in p7.groupby("method"):
        r = {"method": m, "alt_kume": "hepsi"}; r.update(K.metrics(d.y_true, d.y_pred)); sub.append(r)
    sub = pd.DataFrame(sub)
    _csv(seen, os.path.join(C.RES, "b4_test_tracks_in_dev.csv"))
    _csv(sub, os.path.join(C.RES, "b4_d07_subsets.csv"))
    return seen, sub


# =========================================================================== görsel tahmin kontrolü
def visual_guess_prepare(split, n=5, seed=C.SEED):
    """Doğrulamadan her sekanstan 5 kare, adları gizli ve karışık; her sınıftan bir etiketli geliştirme örneği."""
    rng = np.random.default_rng(seed)
    pick = []
    for s in C.SEQS:
        fr = split[(split.sequence == s) & (split.split == "val")].frame.to_numpy()
        pick += [(s, int(f)) for f in sorted(rng.choice(fr, n, replace=False))]
    order = rng.permutation(len(pick))
    key = pd.DataFrame([{"kod": f"G{j + 1:02d}", "sequence": pick[k][0], "frame": pick[k][1],
                         "label": C.LABEL[pick[k][0]]} for j, k in enumerate(order)])
    os.makedirs(CACHE, exist_ok=True)
    _csv(key, os.path.join(CACHE, "gorsel_tahmin_anahtar.csv"))     # anahtar GitHub'a gitmez
    ex = {s: int(split[(split.sequence == s) & (split.split == "train")].frame.iloc[0]) for s in C.SEQS}
    return key, ex


def visual_guess_score(key, answers, pred_full):
    """answers: 'kod -> 0/1' sözlüğü. D12 (A ve B) ile aynı karelerde karşılaştırma."""
    k = key.copy()
    k["tahmin_insan"] = k.kod.map(answers)
    rows = [{"karar": "insan", **K.metrics(k.label, k.tahmin_insan)}]
    for m in METHODS:
        d = pred_full[(pred_full.method == m) & (pred_full.experiment == "D12") & (pred_full.group == "val")]
        mm = k.merge(d[["sequence", "frame", "y_pred"]], on=["sequence", "frame"], how="left")
        k[f"D12_{m}"] = mm.y_pred.values
        rows.append({"karar": f"D12_{m}", **K.metrics(mm.label, mm.y_pred.fillna(K.NOD))})
    out = pd.DataFrame(rows)
    _csv(k.drop(columns=["sequence"]).assign(sequence=k.sequence), os.path.join(C.RES, "gorsel_tahmin.csv"))
    _csv(out, os.path.join(C.RES, "gorsel_tahmin_ozet.csv"))
    return out, k
