"""Bonus deneylerin ödev tanımına tam uyan ek hesapları (kilit sonrası, kayıtlı CSV'lerden).

Hiçbir ayar seçilmez: B3'te sabit en yakın merkez kuralı, B2/B4'te kayıtlı D07 tahminleri kullanılır.
Kilitli predictions.csv'deki birleşik "B3" deneyi (10 girdi birlikte) değişmeden kalır.
"""
import os

import numpy as np
import pandas as pd

from . import classify as K
from . import fconfig as C

OUT = C.RES


def _read(name):
    return pd.read_csv(C.p(name), dtype={"sequence": str})


def _pred():
    p = _read("predictions.csv")
    p["y_true"] = p.sequence.map(C.LABEL)
    return p


def b3_separate():
    """B3: üç girdi ayrı ayrı (kare ortalaması / arka plan 8 / çekirdek ortalamalarının ortalaması – A ve B) vs D13."""
    b3 = _read(os.path.join("results", "b3_frame_background.csv"))
    cells = _read("cells.csv")
    inputs = {"kare_ortalamasi": (None, ["frame_mean"]),
              "arka_plan_8": (None, [f"bg_{k}" for k in C.F_FIRST])}
    for m in ("A", "B"):
        nm = cells[cells.method == m].groupby(["sequence", "frame"])["mean"].mean().rename(f"nuc_{m}").reset_index()
        b3 = b3.merge(nm, on=["sequence", "frame"], how="left")
        inputs[f"cekirdek_ort_{m}"] = (m, [f"nuc_{m}"])
    rows, preds = [], []
    dev = b3[b3.split == "train"]
    for name, (m, cols) in inputs.items():
        pr = K.Prep(dev, cols)
        c0, c1 = K.centroid_fit(pr.z(dev), dev.label.to_numpy())
        for g in ("val", "test"):
            d = b3[b3.split == g]
            yp, d0, d1 = K.centroid_predict(pr.z(d), c0, c1)
            rows.append({"girdi": name, "boyut": len(cols), "group": g, **K.metrics(d.label, yp)})
            preds.append(d[["sequence", "frame", "label"]].assign(girdi=name, group=g, y_pred=yp, d0=d0, d1=d1))
    met = _read("metrics.csv")
    for m in ("A", "B"):
        for g in ("val", "test"):
            r = met[(met.method == m) & (met.experiment == "D13") & (met.group == g)].iloc[0]
            rows.append({"girdi": f"D13_{m} (72 öznitelik)", "boyut": 72, "group": g,
                         **{k: r[k] for k in ("n", "n0", "n1", "accuracy", "balanced_accuracy", "f1", "coverage")}})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "b3_inputs.csv"), index=False, float_format="%.6g")
    pd.concat(preds).to_csv(os.path.join(OUT, "b3_inputs_predictions.csv"), index=False, float_format="%.6g")
    return out


def b2_all_vs_common():
    """B2: A-D07 ve B-D07 – bütün test nesneleri ile ortak GT çekirdekleri alt kümesi."""
    met = _read("metrics.csv")
    det = _read(os.path.join("results", "b2_common_nuclei.csv"))
    rows = []
    for g in ("val", "test"):
        d = det[det.group == g]
        for m in ("A", "B"):
            r = met[(met.method == m) & (met.experiment == "D07") & (met.group == g)].iloc[0]
            rows.append({"group": g, "method": m, "kume": "tum_nesneler", "n": int(r.n), "accuracy": r.accuracy,
                         "balanced_accuracy": r.balanced_accuracy})
            y = d[f"{m}_dogru"]
            rows.append({"group": g, "method": m, "kume": "ortak_GT_cekirdekleri", "n": len(d),
                         "n0": int((d.y_true == 0).sum()), "n1": int((d.y_true == 1).sum()),
                         "accuracy": y.mean() if len(d) else np.nan,
                         "balanced_accuracy": np.nanmean([y[d.y_true == c].mean() for c in (0, 1)])
                         if d.y_true.nunique() == 2 else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "b2_all_vs_common.csv"), index=False, float_format="%.6g")
    return out


def b4_one_to_one():
    """B4: iz ↔ nesne bire bir eşleme (en büyük örtüşme önce), eşleşmeyen izler, ortak izler çıkarılınca D07."""
    link = _read(os.path.join("results", "b4_track_links.csv"))       # nesne → en çok örtüşen iz
    seg = _read("segmentation.csv")
    link = link.sort_values("px", ascending=False, kind="stable")
    one = link.drop_duplicates(["method", "sequence", "frame", "track"])  # her iz en büyük örtüşmeli nesnesini alır
    cnt = one.groupby(["method", "sequence", "frame"]).size().rename("eslesen_iz").reset_index()
    s = seg[["method", "sequence", "frame", "split", "n_tra", "n_pred"]].merge(cnt, how="left").fillna({"eslesen_iz": 0})
    s["eslesmeyen_iz"] = s.n_tra - s.eslesen_iz
    s["eslesmeyen_nesne"] = s.n_pred - s.eslesen_iz
    summ = s.groupby(["method", "sequence", "split"])[["n_tra", "eslesen_iz", "eslesmeyen_iz", "eslesmeyen_nesne"]].sum().reset_index()
    dev = set(map(tuple, one[one.split == "train"][["method", "sequence", "track"]].values))
    one = one.assign(dev_izi=[tuple(x) in dev for x in one[["method", "sequence", "track"]].values])
    seen = []
    for (m, sq), d in one[one.split == "test"].groupby(["method", "sequence"]):
        u = d.drop_duplicates("track")
        seen.append({"method": m, "sequence": sq, "test_benzersiz_iz": len(u), "gelistirmede_gorulen": int(u.dev_izi.sum()),
                     "yuzde": 100 * u.dev_izi.mean()})
    p = _pred()
    p7 = p[(p.experiment == "D07") & (p.group == "test")].merge(
        one[["method", "sequence", "frame", "obj_id", "dev_izi"]], on=["method", "sequence", "frame", "obj_id"])
    rows = []
    for m, d in p7.groupby("method"):
        for name, dd in (("eslesen_tum_test_nesneleri", d), ("ortak_izler_cikarildi", d[~d.dev_izi])):
            mt = K.metrics(dd.y_true, dd.y_pred) if len(dd) else {}
            if len(dd) and dd.y_true.nunique() < 2:
                mt["balanced_accuracy"] = np.nan          # tek sınıf kaldı → NA
            rows.append({"method": m, "kume": name, **mt})
    sub = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT, "b4_one_to_one_counts.csv"), index=False)
    pd.DataFrame(seen).to_csv(os.path.join(OUT, "b4_one_to_one_seen.csv"), index=False, float_format="%.4g")
    sub.to_csv(os.path.join(OUT, "b4_one_to_one_d07.csv"), index=False, float_format="%.6g")
    return summ, pd.DataFrame(seen), sub


def run_all():
    return {"b3": b3_separate(), "b2": b2_all_vs_common(), "b4": b4_one_to_one()}


if __name__ == "__main__":
    r = run_all()
    pd.set_option("display.width", 200)
    for k, v in r.items():
        for t in (v if isinstance(v, tuple) else (v,)):
            print(f"== {k}"); print(t.round(3).to_string())
