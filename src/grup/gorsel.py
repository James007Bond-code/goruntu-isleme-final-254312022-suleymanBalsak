"""Görsel tahmin kontrolü – dört bağımsız gözlemci (grup).

Her üye doğrulama karelerini (G01–G10) birbirine danışmadan ve sonuçları görmeden 0/1 olarak tahmin eder.
Cevaplar grup/gorsel_cevaplar.csv dosyasına yazılır. Bireysel doğruluk, gözlemciler arası uyum
(Fleiss κ), grup çoğunluğu ve D12 ile karşılaştırma hesaplanır.
"""
import os

import numpy as np
import pandas as pd

from .. import analysis as A
from .. import classify as K
from .. import fconfig as C
from .ortak import predictions, save_table

UYELER = ["suleyman", "seda", "ilkin", "aslihan"]
CEVAP = C.p("grup", "gorsel_cevaplar.csv")


def fleiss_kappa_binary(M):
    """M: (örnek × gözlemci) 0/1 matrisi."""
    n = M.shape[1]
    c1 = M.sum(1); c0 = n - c1
    P_i = (c0 * (c0 - 1) + c1 * (c1 - 1)) / (n * (n - 1))
    p1 = M.mean(); pe = p1 ** 2 + (1 - p1) ** 2
    return float((P_i.mean() - pe) / (1 - pe)) if pe < 1 else np.nan


def analiz():
    if not os.path.exists(CEVAP):
        return None
    ans = pd.read_csv(CEVAP)
    obs = [u for u in UYELER if u in ans and ans[u].isin([0, 1]).all()]
    if not obs:
        print("Görsel tahmin: henüz cevap girilmedi (grup/gorsel_cevaplar.csv).")
        return None
    split = pd.read_csv(C.p("split.csv"), dtype={"sequence": str})
    key, _ = A.visual_guess_prepare(split)
    k = key.merge(ans[["kod"] + obs], on="kod")
    rows = [{"karar": u, **K.metrics(k.label, k[u])} for u in obs]
    for u in obs:  # 0/1 eşlemesini ters yazdığını beyan eden gözlemcinin ham cevapları da raporlanır
        if f"{u}_ham" in ans and ans[f"{u}_ham"].isin([0, 1]).all():
            k = k.merge(ans[["kod", f"{u}_ham"]], on="kod")
            rows.append({"karar": f"{u}_ham (0/1 eşlemesi ters)", **K.metrics(k.label, k[f"{u}_ham"])})
    if len(obs) >= 2:
        k["grup_cogunluk"] = (k[obs].sum(1) * 2 > len(obs)).astype(int)
        rows.append({"karar": "grup_cogunluk", **K.metrics(k.label, k.grup_cogunluk)})
    p = predictions()
    for m in ("A", "B"):
        d = p[(p.method == m) & (p.experiment == "D12") & (p.group == "val")][["sequence", "frame", "y_pred"]]
        mm = k.merge(d, on=["sequence", "frame"], how="left")
        k[f"D12_{m}"] = mm.y_pred.to_numpy()
        rows.append({"karar": f"D12_{m}", **K.metrics(k.label, k[f"D12_{m}"])})
    out = pd.DataFrame(rows)
    kappa = fleiss_kappa_binary(k[obs].to_numpy()) if len(obs) >= 2 else np.nan
    out["fleiss_kappa_gozlemciler"] = kappa
    save_table(out, "gorsel", "ozet")
    save_table(k.drop(columns=["sequence", "frame"]).assign(sequence=k.sequence, frame=k.frame), "gorsel", "kareler")
    return {"ozet": out, "kareler": k, "kappa": kappa}
