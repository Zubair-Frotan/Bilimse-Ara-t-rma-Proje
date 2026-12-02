"""src/ altındaki kaynak dosyalardan tek başına çalışan defteri üretir.

    python tools/build_notebook.py   →  notebooks/eurosat_deneyler.ipynb
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ["__init__.py", "config.py", "data.py", "models.py", "train.py", "eda.py",
       "run_all.py", "analysis.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text, hidden=False):
    meta = {"cellView": "form", "jupyter": {"source_hidden": True}} if hidden else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


cells = [md("""
# EuroSAT: Sıfırdan Eğitim ve Transfer Öğrenme — Deney Defteri

**Konu 10 · VEM25501 · Mohammad Zubair FROTAN**

Bu defter araştırma önerisindeki (ön kayıt) deneylerin tamamını koşar:

| Aşama | Ne yapar | Tahmini süre (T4 GPU) |
|---|---|---|
| 1. Kurulum | Drive, kütüphaneler, kaynak kod | 2 dk |
| 2. EDA | Veriyi indirir, bölmeyi doğrular, şekilleri üretir | 3–5 dk |
| 3. Duman testi | Kodun uçtan uca çalıştığını doğrular | ~5 dk |
| 4. Ayarlama | 9 yapılandırma × 3 öğrenme oranı (%10 etiket, tohum 0) | ~1 sa |
| 5. Ana deney | 9 yapılandırma × 5 oran × 7 tohum = 315 koşu | ~7–9 sa |
| 6. Ablasyon | Artırma kapalı, 3 yapılandırma × 5 × 7 = 105 koşu | ~1 sa |
| 7. Analiz | İstatistik testleri, tablolar, şekiller, zip | 2 dk |

**Nasıl kullanılır**
1. Colab'da: *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*.
2. Hücreleri yukarıdan aşağıya çalıştırın.
3. Bağlantı koparsa veya süre biterse: **1. bölümü tekrar çalıştırın, sonra kaldığınız aşamanın hücresini yeniden çalıştırın.** Tamamlanan koşular Drive'da durduğu için atlanır.
4. Sonunda oluşan `sonuclar.zip` dosyasını indirip Claude'a gönderin.

Jupyter'da (yerel GPU) da aynen çalışır; sonuçlar `eurosat-transfer-study/results` altına yazılır.
"""),
         md("## 1. Kurulum"),
         code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    WORK = "/content/eurosat-transfer-study"
    RESULTS_DIR = "/content/drive/MyDrive/eurosat-transfer-study/results"  # kalıcı (Drive)
    DATA_DIR = "/content/data"                                            # hızlı yerel disk
else:
    WORK = os.path.abspath("eurosat-transfer-study")
    RESULTS_DIR = os.path.join(WORK, "results")
    DATA_DIR = os.path.join(WORK, "data")
os.makedirs(os.path.join(WORK, "src"), exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.chdir(WORK)
if WORK not in sys.path:
    sys.path.insert(0, WORK)
print("Çalışma dizini:", WORK, "\\nSonuçlar:", RESULTS_DIR, "\\nVeri:", DATA_DIR)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout or "GPU bulunamadı!")
"""),
         code("""
# Colab'da torch, torchvision, scikit-learn, pandas, scipy, matplotlib hazır gelir; timm eklenir.
%pip install -q timm
"""),
         md("Aşağıdaki hücreler kaynak kodu `src/` klasörüne yazar (GitHub deposundaki dosyalarla aynıdır).")]

for name in SRC:
    body = (ROOT / "src" / name).read_text()
    cells.append(code(f"%%writefile src/{name}\n{body}", hidden=True))

cells += [
    code("""
import importlib, src
for m in ["config", "data", "models", "train", "eda", "run_all", "analysis"]:
    importlib.reload(importlib.import_module(f"src.{m}"))
from src.run_all import main as run
from src import config as C
print("Kaynak kod yüklendi. Izgara:", len(C.CONFIGS), "yapılandırma ×", len(C.FRACTIONS),
      "oran ×", len(C.SEEDS), "tohum")
"""),
    md("""
## 2. Veri ve keşifsel analiz (EDA)
EuroSAT RGB indirilir, Neumann/TorchGeo 60/20/20 bölmesi uygulanır, kopyalar aranır ve şekiller `results/figures` klasörüne yazılır.
Çıktıdaki **`split_source`** değeri `neumann2019_torchgeo` olmalı; değilse bana bildirin.
"""),
    code("""
run(["--phase", "eda", "--data_dir", DATA_DIR, "--results_dir", RESULTS_DIR])
from IPython.display import Image, display
for f in ["fig_class_dist", "fig_samples", "fig_class_color"]:
    display(Image(f"{RESULTS_DIR}/figures/{f}.png", width=700))
"""),
    md("## 3. Duman testi (~5 dk)\nKısa koşularla tüm kod yollarını dener. Hata vermemesi yeterli; skorların düşük olması normal."),
    code("""
run(["--phase", "smoke", "--data_dir", DATA_DIR, "--results_dir", RESULTS_DIR])
"""),
    md("""
## 4. Öğrenme oranı ayarlama (~1 sa)
Her yapılandırma için 3 öğrenme oranı denenir (%10 etiket, tohum 0); seçim yalnızca **doğrulama** makro-F1 ile yapılır ve `tuned_lr.json` dosyasına yazılır.
"""),
    code("""
MAX_MINUTES = 170   # Colab oturumunuz bundan uzun sürebiliyorsa artırın
run(["--phase", "tune", "--data_dir", DATA_DIR, "--results_dir", RESULTS_DIR,
     "--max_minutes", str(MAX_MINUTES)])
"""),
    md("""
## 5. Ana deney (315 koşu)
Tohumlar dış döngüdedir: süre biterse elinizde her yapılandırma için **aynı sayıda tohum** kalır.
Hücre süre bütçesi dolunca kendiliğinden durur; **yeniden çalıştırınca kaldığı yerden devam eder.** Bitene kadar tekrarlayın.
"""),
    code("""
run(["--phase", "main", "--data_dir", DATA_DIR, "--results_dir", RESULTS_DIR,
     "--max_minutes", str(MAX_MINUTES)])
"""),
    md("## 6. Veri artırma ablasyonu (105 koşu, ~1 sa)"),
    code("""
run(["--phase", "ablation", "--data_dir", DATA_DIR, "--results_dir", RESULTS_DIR,
     "--max_minutes", str(MAX_MINUTES)])
"""),
    code("""
run(["--phase", "progress", "--results_dir", RESULTS_DIR])   # ilerleme durumu
"""),
    md("## 7. Analiz ve paketleme\nİstatistik testleri, LaTeX tabloları ve şekiller `results/analysis` altına yazılır. Ardından `sonuclar.zip` oluşturulur: **bunu Claude'a gönderin.**"),
    code("""
from src.analysis import run as analyze
analyze(RESULTS_DIR)
from IPython.display import Image, display
for f in ["fig_efficiency", "fig_gaps", "fig_cost", "fig_aug", "fig_confusion", "fig_cd"]:
    p = f"{RESULTS_DIR}/analysis/{f}.png"
    if os.path.exists(p):
        display(Image(p, width=700))
"""),
    code("""
import shutil
zip_path = shutil.make_archive(os.path.join(os.path.dirname(RESULTS_DIR), "sonuclar"), "zip", RESULTS_DIR)
print("Hazır:", zip_path, f"({os.path.getsize(zip_path) / 1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(zip_path)
"""),
]

nb = {"cells": cells,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = ROOT / "notebooks" / "eurosat_deneyler.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("yazıldı:", out)
