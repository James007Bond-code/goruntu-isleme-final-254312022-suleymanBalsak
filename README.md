# Görüntü İşleme Final Ödevi – Hücre Çekirdeği Segmentasyonu ve Sekans Sınıflandırması

**Grup** (ders hocasının izniyle):

| Ad Soyad | Öğrenci no |
|---|---|
| Süleyman Balsak | 254312022 |
| Seda Erten | 254312008 |
| İlkin Urcan | 244329078 |
| Aslıhan Semiz Varlı | 254329024 |

Seed, Süleyman Balsak'ın numarasının son beş hanesinden türetilir: `12022` → SEED = 14048 (`UNet_Starter.ipynb` ve bütün analiz).

Veri seti: Cell Tracking Challenge **Fluo-N2DH-GOWT1** (eğitim arşivi). Sınıf 0 = sekans 01, sınıf 1 = sekans 02.
İki sekansta da test 000–016, doğrulama 022–037, geliştirme 043–091; 017–021 ve 038–042 tampon kareler.

## Yöntem özeti

| Aşama | İçerik |
|---|---|
| A (klasik) | Vize grup çalışmasının nihai yöntemi M5: CLAHE (3.0, 8×8) → Gauss 5×5 → Otsu → Close→Open 5×5 ([grup deposu](https://github.com/James007Bond-code/goruntu-isleme-hucre-sayimi-grup-odevi); Süleyman Balsak, Seda Erten, İlkin Urcan, Aslıhan Semiz Varlı) |
| B (derin öğrenme) | `UNet_Starter.ipynb`, sıfırdan eğitim, `PILOT = False`, ST maskeleriyle |
| Ortak son işlem | Delik doldurma kapalı (doğrulamada seçildi: A'da çekirdekleri birleştiriyordu) → 150 pikselden küçük bileşenleri silme → uzaklık dönüşümü + işaretçi kontrollü watershed (min. uzaklık 16, 8-bağlılık) |
| Kenar kuralı | Kare kenarına değen nesneler sayıma dahil, öznitelik tablosundan çıkarılır |
| Öznitelikler | Çekirdek başına 24: birinci derece 8, şekil 8, maske içi GLCM 8 (L = 32, d = 1, 4 açı); kare başına 72 (ortalama, std, medyan) |
| Seçim | Geliştirme kümesinde Fisher puanı, Cohen d, Spearman \|ρ\| ≥ 0.90 tekrar azaltma |
| Deneyler | D01–D16 (en yakın standartlaştırılmış merkez, tek eşik, kare oylaması); D07 ön işleme kontrolü |
| Kontroller | Görsel tahmin, sınır hatası, nesne hata türleri ve hata galerisi |
| Bonus | B2 (ortak çekirdekler), B3 (kare/arka plan öznitelikleri), B4 (iz örtüşmesi) |

## Çalıştırma (Google Colab)

1. `UNet_Starter.ipynb`: GPU çalışma zamanı, önce pilot, sonra `PILOT = False` ile nihai eğitim → `UNet_final_14048.zip`.
2. `main.ipynb`: Tümünü çalıştır; Bölüm 2'de ZIP yüklenir. Veri seti otomatik indirilir.
3. İlk çalıştırma Bölüm 7'de (kilit) durur ve `kilit_paketi.zip` üretir: `config.json` + `predictions.csv` **ilk commit**.
4. Defter baştan tekrar çalıştırılır; dosyalar commit edilen sürümle birebir aynı üretilirse test bölümü açılır →
   `sonuc_paketi.zip` (test ölçütleri) **ikinci commit**.

| Commit | İçerik | Kimlik |
|---|---|---|
| 1 – kilit | `config.json`, test tahminleri dahil `predictions.csv` | `bc2895c` |
| 2 – test ölçütleri | `segmentation.csv`, `metrics.csv`, kontrol ve bonus tabloları | `93f9643` |

## Kurulum, sürümler ve donanım

| Öğe | Değer |
|---|---|
| Ortam | Google Colab (Python 3), GPU çalışma zamanı (CUDA) |
| Kurulum | Colab'da ek kurulum gerekmez; yerelde `pip install -r requirements.txt` |
| PyTorch | 2.14.1+cu130 (U-Net eğitimi ve çıkarım süresi, `unet_final/config.json`) |
| Diğer | NumPy, pandas, SciPy, OpenCV, scikit-image, Matplotlib (`requirements.txt`) |
| Veri | `https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip` (`main.ipynb` otomatik indirir) |
| Seed | 14048 = 12022 + 2026 (Süleyman Balsak'ın numarasının son beş hanesi) |
| U-Net eğitimi | 19 epoch (erken durdurma), seçilen epoch 14, 394,7 s, doğrulama ST Dice 0,9646 |

## Çalıştırma sırası (ödev s.14)

| Sıra | İşlem | Çıktı |
|---|---|---|
| 01 | `UNet_Starter.ipynb`: pilot, sonra `PILOT = False` | `UNet_final_14048.zip` (özel) |
| 02 | `main.ipynb` Bölüm 1–2: envanter, zaman blokları, iz kesişimi, U-Net ZIP | `split.csv`, `results/track_overlap.csv`, `training.csv` |
| 03 | Bölüm 3: A ve B maskeleri, ortak son işlem, nesne kimlikleri | önce/sonra şekilleri, `results/fill_holes_val.csv` |
| 04 | Bölüm 4–6: öznitelikler, görsel tahmin, seçim, D01–D16 | `cells.csv`, `frames.csv`, `selection.csv` |
| 05 | Bölüm 7: kilit | `config.json` + `predictions.csv` → commit `bc2895c` |
| 06 | Bölüm 8–9: test ölçütleri, kontroller, bonuslar, grup analizleri | `segmentation.csv`, `metrics.csv` → commit `93f9643` |

Rapor (`Rapor.pdf`) görüntü kesitleri içerdiği için depoda değildir; özel teslimle verilir.

**Seçilen U-Net ağırlıkları:** `model/best_model.pth` (PyTorch `state_dict`, epoch 14, 7 820 487 bayt).
SHA-256: `e6813663d85c37655ad8b7518c8c494391aee36e5785ee9225d9d3c2ed20f500`. Maskeleri içeren `UNet_final_14048.zip`
depoya konmamıştır; ağırlıklar ham görüntü veya maske içermez.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `main.ipynb` | Bütün analiz (çıktısız) |
| `UNet_Starter.ipynb` | B yönteminin eğitimi (başlangıç defteri, `SON_BES = '12022'`) |
| `config.json` | Bütün ayarlar, seçilen öznitelikler, D11 eşiği, D12 seçimi |
| `split.csv` | Kare envanteri: blok, boyut, tip, yoğunluk aralığı, referans dosyaları |
| `training.csv` | U-Net epoch kayıtları |
| `segmentation.csv` | Kare başına A/B: nesne sayısı, ST/GT Dice–IoU–kesinlik–duyarlılık, TRA sayım hatası, süre |
| `cells.csv` | Çekirdek başına 24 öznitelik |
| `frames.csv` | Kare başına 72 öznitelik |
| `selection.csv` | Sınıf istatistikleri, Fisher, Cohen d, sıra, Spearman durumu |
| `predictions.csv` | Çekirdek ve kare tahminleri (D01–D16, D07 ön işleme, B3) – kilit dosyası, test etiketi içermez |
| `predictions_etiketli.csv` | Aynı tahminler + gerçek sınıf (kilitten sonra eklendi) |
| `metrics.csv` | Doğruluk, dengeli doğruluk, kesinlik, duyarlılık, F1, kapsam, karışıklık matrisi |
| `results/` | Ayrıntılı tablolar (iz örtüşmesi, delik doldurma, GLCM L/d, kontroller, bonuslar) |
| `figures/` | Yalnızca sayısal grafikler |
| `model/best_model.pth` | Seçilen U-Net ağırlıkları (epoch 14) |
| `src/` | Kod modülleri; `src/pipeline_vize.py` vize grup çalışmasının pipeline kodudur |
| `src/grup/`, `grup/` | Grup analizleri (üye başına modül) ve üyelerin yazılı değerlendirmeleri – bkz. [grup/README.md](grup/README.md) |

## Gizlilik

Ham görüntüler, referans maskeler, U-Net maskeleri, `best_model.pth` ve görüntü içeren şekiller (`figures_private/`)
depoya eklenmez (`.gitignore`). `main.ipynb` çıktısız tutulur.
