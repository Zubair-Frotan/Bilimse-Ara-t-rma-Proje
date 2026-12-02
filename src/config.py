"""Deney ızgarasının tek kaynağı (single source of truth).

Bu dosyadaki değerler araştırma önerisinde (ön kayıt) sabitlenen tasarımı uygular.
Bir değeri değiştirirseniz bildiride "plan değişikliği" olarak gerekçesiyle yazın.
"""

# ---------------------------------------------------------------- veri
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]
NUM_CLASSES = len(CLASSES)
EXPECTED_TOTAL = 27_000
EXPECTED_SPLIT_SIZES = {"train": 16_200, "val": 5_400, "test": 5_400}

# EuroSAT RGB (Helber vd., 2019) — ilk adres çalışmazsa sıradakine geçilir.
RGB_URLS = [
    "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1",
    "https://madm.dfki.de/files/sentinel/EuroSAT.zip",
]
# Neumann vd. (2019) 60/20/20 bölmesi; TorchGeo'nun kullandığı liste dosyaları.
SPLIT_URLS = {
    s: f"https://hf.co/datasets/torchgeo/eurosat/resolve/main/eurosat-{s}.txt"
    for s in ("train", "val", "test")
}
FALLBACK_SPLIT_SEED = 2026  # liste indirilemezse tabakalı 60/20/20 üretmek için

# ---------------------------------------------------------------- ızgara
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 1.0]
SEEDS = [0, 1, 2, 3, 4, 5, 6]
TUNE_FRACTION = 0.10
TUNE_SEED = 0

PRETRAINED = ["resnet18", "resnet50", "efficientnet_b0", "vit_s16"]
MODELS = ["small_cnn"] + PRETRAINED

# (model, rejim) çiftleri = 9 yapılandırma
CONFIGS = [("small_cnn", "scratch")] + [
    (m, r) for m in PRETRAINED for r in ("lp", "ft")
]
# H4 veri artırma ablasyonu (artırma kapalı koşulan yapılandırmalar)
ABLATION_CONFIGS = [("small_cnn", "scratch"), ("resnet18", "lp"), ("resnet18", "ft")]

# ---------------------------------------------------------------- eğitim
BATCH_SIZE = 64
WEIGHT_DECAY = 0.05
HEAD_LR_MULT = 10.0          # FT: sınıflandırma başlığı omurgadan 10 kat hızlı öğrenir
WARMUP_FRAC = 0.05
N_EVALS = 10                 # koşu başına doğrulama değerlendirmesi sayısı
EVAL_BATCH = 256

# Etiket oranına göre epok sayısı. Az veride daha çok epok; toplam görülen
# görüntü sayısı yine de etiket oranıyla artar.
FT_EPOCHS = {0.01: 100, 0.05: 40, 0.10: 25, 0.25: 12, 1.0: 6}
# Sıfırdan eğitim daha uzun takvim ister (He vd., 2019); küçük CNN 64 pikselde ucuzdur.
SCRATCH_EPOCHS = {0.01: 300, 0.05: 120, 0.10: 80, 0.25: 40, 1.0: 20}
# Doğrusal sondalama: önceden çıkarılmış özellikler üzerinde sabit adım sayısı.
LP_STEPS = 2000
LP_BATCH = 256
LP_WEIGHT_DECAY = 1e-4

# Önerideki "3 öğrenme oranı" ayarlama bütçesi (her model × rejim için eşit).
LR_GRID = {
    "scratch": [3e-4, 1e-3, 3e-3],
    "ft": [3e-5, 1e-4, 3e-4],
    "lp": [1e-3, 3e-3, 1e-2],
}

# Parlaklık/kontrast oynaması (artırma açık iken, yalnızca eğitimde)
BRIGHTNESS = 0.05
CONTRAST = 0.10

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

DISPLAY = {
    ("small_cnn", "scratch"): "Küçük CNN (sıfırdan)",
    ("resnet18", "lp"): "ResNet-18 LP", ("resnet18", "ft"): "ResNet-18 FT",
    ("resnet50", "lp"): "ResNet-50 LP", ("resnet50", "ft"): "ResNet-50 FT",
    ("efficientnet_b0", "lp"): "EfficientNet-B0 LP",
    ("efficientnet_b0", "ft"): "EfficientNet-B0 FT",
    ("vit_s16", "lp"): "ViT-S/16 LP", ("vit_s16", "ft"): "ViT-S/16 FT",
}


def run_id(model, regime, fraction, aug, seed):
    return f"{model}__{regime}__f{fraction:g}__aug{int(aug)}__s{seed}"
