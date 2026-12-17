"""Final projesi – ortak ayarlar (bütün ayarlar config.json'a da yazılır)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_URL = "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip"
DATA_ROOT = os.environ.get("FINAL_DATA_ROOT", os.path.join(REPO, "data"))
BASE = os.path.join(DATA_ROOT, "Fluo-N2DH-GOWT1")
# U-Net başlangıç defterinin nihai ZIP'i buraya açılır: binary/, training.csv, config.json, best_model.pth, curves.png
UNET_DIR = os.environ.get("FINAL_UNET_DIR", os.path.join(REPO, "unet_final"))

FIG = os.path.join(REPO, "figures")                 # veri görüntüsü içermeyen grafikler (GitHub'a gider)
FIG_PRIVATE = os.path.join(REPO, "figures_private") # ham görüntü / maske içeren şekiller (GitHub'a GİTMEZ)
RES = os.path.join(REPO, "results")                 # ara ve ayrıntılı CSV'ler

# Grup çalışması (ders hocasının izniyle). Seed, depo sahibi Süleyman Balsak'ın numarasından türetilir.
GRUP = [("Süleyman Balsak", "254312022"), ("Seda Erten", "254312008"), ("İlkin Urcan", "244329078"),
        ("Aslıhan Semiz Varlı", "254329024")]
SON_BES = "12022"
SEED = int(SON_BES) + 2026                          # 14048
SEQS = ("01", "02")
LABEL = {"01": 0, "02": 1}                          # sınıf 0 = sekans 01, sınıf 1 = sekans 02
N_FRAMES = 92


def block(i):
    """Ödev s.2: test 000–016, doğrulama 022–037, geliştirme 043–091, diğerleri tampon."""
    if i <= 16:
        return "test"
    if 22 <= i <= 37:
        return "val"
    if i >= 43:
        return "train"
    return "buffer"


# --- A yöntemi: vizenin nihai pipeline'ı (grup çalışması, M5) -------------------------------
A_CONFIG_VIZE = {"intensity": "clahe", "clahe_clip": 3.0, "clahe_grid": [8, 8], "filter": "gaussian",
                 "filter_k": 5, "segmentation": "otsu", "morph": "close_open", "morph_k": 5,
                 "separation": "watershed", "ws_min_dist": 16, "min_area": 150}

# --- Ortak son işlem (A ve B'ye aynen uygulanır) ----------------------------------------------
# fill_holes: doğrulamada seçildi (results/fill_holes_val.csv) – A'da hücreler arası boşlukları doldurup
# çekirdekleri birleştirdiği için kapalı (MAE A: 2.06 → 6.97; B: 1.25 → 1.13)
POST = {"fill_holes": False, "min_area": 150, "ws_min_dist": 16, "connectivity": 8,
        "border_rule": "Kare kenarına değen nesneler sayıma dahil, öznitelik tablosundan çıkarılır"}

# --- Öznitelikler -----------------------------------------------------------------------------
F_FIRST = ["mean", "median", "std", "min", "max", "skewness", "kurtosis", "entropy"]
F_SHAPE = ["area", "perimeter", "circularity", "eccentricity", "solidity", "major_axis", "minor_axis", "axis_ratio"]
F_TEX = ["contrast", "dissimilarity", "homogeneity", "energy", "asm", "correlation", "joint_entropy", "max_prob"]
F_ALL = F_FIRST + F_SHAPE + F_TEX
F_TEX_N = [f"n_{c}" for c in F_TEX]                  # D15: çekirdek içi normalize doku
GLCM_L, GLCM_D = 32, 1
GLCM_ANGLES_DEG = (0, 45, 90, 135)
ENTROPY_BINS = 256
CLAHE_D07 = {"clipLimit": 2.0, "tileGridSize": (8, 8)}
EPS = 1e-12
SPEARMAN_MAX = 0.90
TOPK = (10, 5, 3, 1)

for d in (FIG, FIG_PRIVATE, RES):
    os.makedirs(d, exist_ok=True)


def p(*a):
    return os.path.join(REPO, *a)
