"""main.ipynb üreticisi (çıktısız defter üretir; GitHub'a çıktısız gider)."""
import json
import os

REPO_URL = "https://github.com/James007Bond-code/goruntu-isleme-final-254312022-suleymanBalsak"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md(f"""
# Görüntü İşleme Final Ödevi – Hücre Çekirdeği Segmentasyonu ve Sekans Sınıflandırması

**Grup:** Süleyman Balsak (254312022) · Seda Erten (254312008) · İlkin Urcan (244329078) · Aslıhan Semiz Varlı (254329024)

Grup çalışması ders hocasının izniyle yapılmıştır. Seed, Süleyman Balsak'ın numarasının son beş hanesinden: `12022` → SEED = 14048 · GitHub: {REPO_URL}

Veri: Cell Tracking Challenge **Fluo-N2DH-GOWT1** (sınıf 0 = sekans 01, sınıf 1 = sekans 02).
İki sekansta da test 000–016, doğrulama 022–037, geliştirme 043–091; 017–021 ve 038–042 tampon.

| Bölüm | İçerik |
|---|---|
| 1 | Kurulum, veri, envanter, iz ve vize örtüşmesi |
| 2 | U-Net (B) çıktılarının yüklenmesi – eğitim `UNet_Starter.ipynb` defterinde yapıldı |
| 3 | A (vize M5) ve B maskeleri, ortak son işlem, delik doldurma karşılaştırması |
| 4 | Çekirdek başına 24 öznitelik, GLCM L/d deneyi |
| 5 | Görsel tahmin kontrolü (insan) |
| 6 | Seçim + D01–D16 (yalnızca doğrulama ölçütleri) + `config.json` |
| 7 | **KİLİT** – `config.json` ve `predictions.csv` commit edilmeden test ölçütü hesaplanmaz |
| 8 | Test ölçütleri, kontroller, hata galerisi, bonus B2/B3/B4, paketleme |
| 9 | Grup analizleri (her üyenin konusu) ve dört gözlemcili görsel tahmin |

**Çalıştırma:** Çalışma zamanı → Tümünü çalıştır. Bölüm 2'de U-Net ZIP'i (`UNet_final_14048.zip`) istenir.
İlk çalıştırmada defter Bölüm 7'de durur ve `kilit_paketi.zip` indirir; bu paket commit edildikten sonra
defter baştan tekrar çalıştırılır, aynı tahminler üretildiği doğrulanınca test bölümü açılır.

Ham görüntü/maske içeren şekiller yalnızca `figures_private/` klasörüne yazılır ve GitHub'a gönderilmez.
""")

md("## 1. Kurulum ve veri")
code(f"""
import os, sys, shutil, subprocess, importlib
REPO_URL = "{REPO_URL}"
try:
    import google.colab  # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
if IN_COLAB:
    os.chdir("/content")
    if os.path.isdir("/content/final"):            # her çalıştırmada GitHub'daki güncel sürüm
        keep = {{d: f"/content/_keep_{{d}}" for d in ("data", "unet_final") if os.path.isdir(f"/content/final/{{d}}")}}
        for d, tmp in keep.items():
            shutil.rmtree(tmp, ignore_errors=True); shutil.move(f"/content/final/{{d}}", tmp)
        shutil.rmtree("/content/final")
    else:
        keep = {{}}
    subprocess.run(["git", "clone", "-q", REPO_URL, "/content/final"], check=True)
    for d, tmp in keep.items():
        shutil.move(tmp, f"/content/final/{{d}}")
    os.chdir("/content/final")
sys.path.insert(0, os.getcwd())
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]
import numpy as np, pandas as pd
from IPython.display import display, Image as IPImage
from src import fconfig as C, data as D, analysis as A, figures as G
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
print("commit:", subprocess.run(["git", "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip())
""")
code("""
split, tro, vz = A.stage1_split()
lo, hi = D.dev_range(split)
print("Kare sayıları:"); display(split.groupby(["sequence", "split"]).size().unstack())
print("Referans kapsamı (GT/SEG, ST/SEG, TRA kare sayısı):"); display(split.groupby(["sequence", "split"])[["gt_seg", "st_seg", "tra"]].sum())
print(f"Ortak yoğunluk aralığı (geliştirme, iki sekans): lo={lo}, hi={hi}")
print("Bloklar arası TRA iz örtüşmesi:"); display(tro)
print("Vizede kullanılan kareler:"); display(vz)
""")

md("""
## 2. U-Net (B yöntemi) çıktıları
`UNet_Starter.ipynb` nihai modda (`PILOT = False`, `SON_BES = '12022'`) çalıştırıldı. Üretilen
`UNet_final_14048.zip` buraya yüklenir: ikili maskeler `unet_final/binary/`, `training.csv`, `config.json`,
`best_model.pth` (özel; GitHub'a gitmez). Model burada yeniden eğitilmez, yalnızca süre ölçümü için yüklenir.
""")
code("""
import zipfile, glob
if not os.path.isdir(os.path.join(C.UNET_DIR, "binary")):
    z = sorted(glob.glob("/content/UNet_final_*.zip") + glob.glob("UNet_final_*.zip"))
    if not z:
        from google.colab import files
        z = list(files.upload().keys())
    with zipfile.ZipFile(z[0]) as f:
        f.extractall(C.UNET_DIR)
    tr = glob.glob(os.path.join(C.UNET_DIR, "**", "training.csv"), recursive=True)[0]
    root = os.path.dirname(tr)
    if root != C.UNET_DIR:                         # iç içe klasör varsa düzleştir
        for n in os.listdir(root):
            shutil.move(os.path.join(root, n), os.path.join(C.UNET_DIR, n))
n_mask = {s: len(glob.glob(os.path.join(C.UNET_DIR, "binary", s, "*.png"))) for s in C.SEQS}
ucfg = A.unet_config()
print("maske sayısı:", n_mask, "| seed:", ucfg.get("seed"), "| pilot:", ucfg.get("pilot"),
      "| en iyi epoch:", ucfg.get("best_epoch"), "| doğrulama Dice (ST):", ucfg.get("val_dice"))
assert ucfg.get("pilot") is False and ucfg.get("seed") == C.SEED, "Nihai (PILOT=False, seed 14048) ZIP gerekli"
assert all(v == 82 for v in n_mask.values()), "Her sekans için 82 maske (test+doğrulama+geliştirme) beklenir"
training = pd.read_csv(os.path.join(C.UNET_DIR, "training.csv"))
training.to_csv(C.p("training.csv"), index=False)
display(training.tail(3)); display(IPImage(G.unet_curves(training)))
""")

md("""
## 3. Segmentasyon: A ve B, ortak son işlem
**A** = vize grup nihai yöntemi (M5: CLAHE 3.0/8×8 → Gauss 5 → Otsu → Close→Open 5×5), nesne ayırma öncesi ikili maske.
**B** = U-Net ikili maskesi. İkisine aynı son işlem: (delik doldurma doğrulamada seçilir) → 150 pikselden küçük bileşenleri silme →
uzaklık dönüşümü + işaretçi kontrollü watershed (min. uzaklık 16, 8-bağlılık). Kare kenarına değen nesneler
sayıma girer, öznitelik tablosundan çıkarılır. Test kareleri için bu bölümde yalnızca tahmin üretilir.
""")
code("""
seg_raw, tinfo = A.stage2_segment(split)
print("U-Net süre ölçümü:", tinfo)
nt = seg_raw[seg_raw.split != "test"]
display(A.S.summarize(nt, ["method", "split"]).round(3))
fh = A.fill_holes_comparison(split)
print("Son işlem seçimi (yalnızca doğrulama) – delik doldurma kapalı/açık; TRA kapsamı = son işlemde gerçek çekirdek kaybı kontrolü:")
display(fh.groupby(["method", "fill_holes"]).agg(MAE=("count_err", lambda e: e.abs().mean()), bias=("count_err", "mean"),
        gt_dice=("gt_dice", "mean"), st_dice=("st_dice", "mean"), tra_once=("tra_kapsanan_once", "sum"),
        tra_sonra=("tra_kapsanan_sonra", "sum"), tra_n=("tra_n", "sum"), secilen=("secilen", "first")).round(4))
for s_ in C.SEQS:
    i_ = 25
    display(IPImage(G.pre_post(s_, i_, A.S.a_binary(D.read_img(s_, i_)), A.S.load_b(s_, i_), A.load_lbl)))
    display(IPImage(G.pre_post(s_, i_, A.S.a_binary(D.read_img(s_, i_)), A.S.load_b(s_, i_), A.load_lbl, crop=np.s_[256:640, 256:640])))
""")

md("""
## 4. Öznitelikler (çekirdek başına 24) ve GLCM ayar deneyi
Birinci derece 8 (ortak geliştirme aralığı [lo, hi] ile kırpılmış ham pikseller), şekil 8, maske içi GLCM 8
(L = 32, d = 1, 4 açı ortalaması). D07 kontrolü için kare başına min–maks ve CLAHE sürümleri, D15 için
çekirdek içi normalize doku da hesaplanır. Kare düzeyinde 72 sütun: ortalama, std, medyan.
""")
code("""
cells_full, frames72, b3 = A.stage3_features(split, lo, hi)
print("çekirdek kaydı:", cells_full.groupby(["method", "split"]).size().unstack().to_dict())
print("karar verilemeyen (çekirdeksiz) kare:", int((frames72.n_cells == 0).sum()))
gld = A.glcm_setting_experiment(split, lo, hi)
display(gld.round(4)); display(IPImage(G.glcm_plot(gld)))
""")

md("""
## 5. Görsel tahmin kontrolü
Doğrulamadan her sekanstan 5 kare, adları gizli ve karışık. Üstteki iki kare etiketli geliştirme örneğidir.
Kareleri inceleyip aşağıdaki `CEVAP` sözlüğüne 0 (sekans 01'e benziyor) veya 1 (sekans 02'ye benziyor)
yazın, sonra hücreyi çalıştırın. Cevaplar doldurulmazsa kontrol atlanır.
""")
code("""
vg_key, vg_ex = A.visual_guess_prepare(split)
display(IPImage(G.visual_guess_sheet(vg_key, vg_ex, lo, hi)))
""")
code("""
CEVAP = {"G01": None, "G02": None, "G03": None, "G04": None, "G05": None,
         "G06": None, "G07": None, "G08": None, "G09": None, "G10": None}
""")

md("""
## 6. Seçim ve sınıflandırma deneyleri (D01–D16) – yalnızca doğrulama ölçütleri
Temizlik, Fisher puanı, Cohen d ve Spearman (|ρ| ≥ 0.90) tekrar azaltma yalnızca geliştirme kümesinde yapılır.
Karar kuralı standartlaştırılmış en yakın merkez (D11: tek eşik, D12/D16: kare oylaması).
""")
code("""
pred_full, sel, infos, met_val = A.stage4_classify(cells_full, frames72, split, b3)
cfg = A.write_config(infos, lo, hi, tinfo)
for m in ("A", "B"):
    print(f"Yöntem {m}: ilk 10 öznitelik:", infos[m]["order24"][:10])
    print(f"   D11 özniteliği: {infos[m]['D11']['feature']} | D12 seçimi: {infos[m]['D12_choice']}  (doğrulama BA {infos[m]['D12_val_ba']})")
v = met_val.pivot_table(index="experiment", columns="method", values=["balanced_accuracy", "accuracy", "f1", "coverage"])
display(v.round(3))
display(IPImage(G.fisher_bars(sel))); display(IPImage(G.confusion(met_val, group="val")))
display(IPImage(G.feature_box(cells_full, sel[(sel.level == "cekirdek_24") & (sel.method == "A")].sort_values("rank").feature.head(4).tolist())))
""")

md("""
## 7. KİLİT
`config.json` (bütün ayarlar, seçilen öznitelikler, D11 eşiği, D12 seçimi) ve `predictions.csv` (test dahil
bütün tahminler; gerçek etiket sütunu yok) GitHub'a **ilk commit** olarak gönderilir. Bu iki dosya commit
edilmiş ve bu çalıştırmada birebir aynı üretilmiş olmadıkça aşağıdaki test bölümü çalışmaz.
""")
code("""
KILIT_OK, kilit_msg = A.lock_status()
print(kilit_msg)
if not KILIT_OK:
    paket = "kilit_paketi.zip"
    with zipfile.ZipFile(paket, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["config.json", "predictions.csv", "split.csv", "training.csv", "cells.csv", "frames.csv", "selection.csv"]:
            z.write(f)
        for f in glob.glob("results/*.csv") + glob.glob("figures/*.png"):
            z.write(f)
    print(f"{paket} hazır: commit edilmesi için gönderin, sonra defteri baştan çalıştırın.")
    try:
        from google.colab import files; files.download(paket)
    except Exception:
        pass
""")

md("## 8. Test ölçütleri (kilitten sonra)")
code("""
assert KILIT_OK, "Kilit commit'i yok – test ölçütleri hesaplanmaz."
seg, seg_sum, met, kilit_commit = A.stage5_test(split, seg_raw, pred_full)
print(kilit_commit)
display(seg_sum[seg_sum.sequence == "hepsi"].round(3))
display(seg_sum[seg_sum.sequence != "hepsi"].round(3))
t = met[met.group == "test"].pivot_table(index="experiment", columns="method", values=["balanced_accuracy", "accuracy", "f1", "coverage"])
display(t.round(3))
for f in (G.seg_bars(seg_sum), G.count_timeline(seg), G.experiment_bars(met), G.confusion(met),
          G.confusion(met, exps=("D06", "D07", "D12", "D14", "D15", "D16"), name="f09_karisiklik_rapor_test.png")):
    display(IPImage(f))
""")
code("""
# Kontroller: sınır hatası (GT eşleşmeli çekirdekler), nesne hataları, hata galerisi, görsel tahmin
be = A.boundary_error(split, lo, hi, groups=("train", "val", "test"))
beo = be[be.iki_yontem_ortak]
print(f"Sınır hatası – iki yöntemin de eşleştiği GT çekirdekleri: {beo.gt_id.groupby([beo.sequence, beo.frame]).nunique().sum()} çekirdek")
display(beo.groupby(["method", "split"])[[c for c in be.columns if c.startswith(("d_", "rel_")) or c == "iou"]].median().round(3))
oe, ex = A.object_errors(split, groups=("val", "test"))
display(oe.groupby("method")[["n_gt", "eslesen", "birlesme", "bolunme", "yanlis_pozitif", "kacirma"]].sum())
for f in (G.error_gallery(ex, A.load_lbl), G.misclassified(pred_full, A.load_lbl)):
    if f: display(IPImage(f))
if all(v in (0, 1) for v in CEVAP.values()):
    vg, vgk = A.visual_guess_score(vg_key, CEVAP, pred_full)
    display(vg[["karar", "n", "accuracy", "balanced_accuracy"]])
else:
    print("Görsel tahmin cevapları girilmedi – kontrol atlandı.")
""")
code("""
# Bonuslar: B2 ortak çekirdekler, B3 kare/arka plan öznitelikleri, B4 iz örtüşmesi
b2, b2d = A.bonus_b2(split, pred_full)
print("B2 – GT ile hem A hem B'de eşleşen çekirdeklerde D07 (2×2):"); display(b2.pivot_table(index=["group", "A_dogru"], columns="B_dogru", values="n"))
print("B3 – kare/arka plan öznitelikleri ile D13 karşılaştırması:")
display(met[met.experiment.isin(["B3", "D13"])].pivot_table(index=["experiment", "group"], columns="method", values="balanced_accuracy").round(3))
# Ödev tanımına tam uyan ek bonus hesapları (kilit sonrası, kayıtlı CSV'lerden; ayar seçimi yok)
from src import bonus_ek as BE
bex = BE.run_all()
print("B3 – üç girdi ayrı ayrı ve D13:"); display(bex["b3"][["girdi", "boyut", "group", "n", "balanced_accuracy"]].round(3))
print("B2 – tüm nesneler / ortak GT çekirdekleri:"); display(bex["b2"].round(3))
print("B4 – bire bir iz eşleşmesi:"); display(bex["b4"][0]); display(bex["b4"][1].round(1))
display(bex["b4"][2][["method", "kume", "n", "n0", "n1", "accuracy", "balanced_accuracy"]].round(3))
seen, sub = A.bonus_b4(split, pred_full)
print("B4 – test izlerinin geliştirmede görülme oranı:"); display(seen)
display(sub[["method", "alt_kume", "n", "accuracy", "balanced_accuracy"]].round(3))
""")
code("""
# Ödevin istediği ek kayıtlar: D16 oy kayıtları, D15/D16 karşılaştırması, sınıf dağılımları, NA sayıları
from src import rapor_ek as RE
rex = RE.run_all()
display(rex["d15"].round(3)); display(rex["na"])
for f in rex["sekil"]: display(IPImage(f))

# Paketleme: sonuc_paketi.zip (GitHub'a ikinci commit) + ozel_sekiller.zip (yalnızca rapor; GitHub'a gitmez)
with zipfile.ZipFile("sonuc_paketi.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["segmentation.csv", "metrics.csv", "training.csv", "predictions_etiketli.csv"] + glob.glob("results/*.csv") + glob.glob("figures/*.png") + glob.glob("results/grup/*.csv") + glob.glob("figures/grup/*.png"):
        z.write(f)
with zipfile.ZipFile("ozel_sekiller.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob("figures_private/*.png"):
        z.write(f)
try:
    from google.colab import files
    files.download("sonuc_paketi.zip"); files.download("ozel_sekiller.zip")
except Exception:
    print("Paketler çalışma klasöründe.")
""")

md("""
## 9. Grup analizleri (kilit sonrası, yalnızca okuma)
Final ders hocasının izniyle dört kişilik grup çalışmasıdır. Kilitten sonra her üye bir konunun sahibi olarak
commit edilmiş sonuç dosyalarından ek analiz yürütür; yöntem, ayarlar ve kilitli tahminler değişmez.
Yazılı değerlendirmeler `grup/<üye>.md`, görsel tahmin cevapları `grup/gorsel_cevaplar.csv` dosyasındadır.
""")
code("""
from src.grup import calistir as GR
gres = GR.run_all()
for m in GR.MODULLER:
    print(f"\\n=== {m.AD} – {m.KONU}")
    for k, v in gres[m.UYE].items():
        if k == "sekil":
            for f in v: display(IPImage(f))
        elif isinstance(v, pd.DataFrame) and len(v) <= 30:
            display(v.round(3))
if gres["gorsel"] is not None:
    print("\\n=== Görsel tahmin – dört gözlemci"); display(gres["gorsel"]["ozet"][["karar", "n", "accuracy", "balanced_accuracy", "fleiss_kappa_gozlemciler"]].round(3))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []},
                                   "accelerator": "GPU"},
      "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "main.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("yazıldı:", out)
