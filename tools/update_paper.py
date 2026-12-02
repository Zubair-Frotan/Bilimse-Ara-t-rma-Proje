"""Analiz çıktılarını bildiriye aktarır: results/analysis + results/figures → paper/generated.

    python tools/update_paper.py results
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
res = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results")
if (res / "FAKE_DATA_DO_NOT_USE.txt").exists():
    sys.exit("Bu klasör SAHTE test verisi içeriyor; bildiriye aktarılmaz.")
gen = ROOT / "paper" / "generated"
gen.mkdir(parents=True, exist_ok=True)
n = 0
for src in list((res / "analysis").glob("*.tex")) + list((res / "analysis").glob("fig_*.pdf")) \
        + list((res / "figures").glob("fig_*.pdf")):
    shutil.copy2(src, gen / src.name)
    n += 1
print(f"{n} dosya {gen} klasörüne kopyalandı.")
