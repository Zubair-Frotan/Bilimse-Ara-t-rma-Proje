"""Sınıf dağılımı şeklini eda_summary.json'dan (veri setine gerek olmadan) yeniden çizer.

    python tools/redraw_class_dist.py results
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402
from src.eda import TR, _style  # noqa: E402

res = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
summ = json.loads((res / "eda_summary.json").read_text())
plt = _style()
fig, ax = plt.subplots(figsize=(3.4, 2.3))
left = np.zeros(C.NUM_CLASSES)
order = np.arange(C.NUM_CLASSES)[::-1]
for s, lab, col in [("train", "Eğitim", "#2a5580"), ("val", "Doğrulama", "#7ea6cc"),
                    ("test", "Test", "#c9d9ea")]:
    cnt = np.array([summ["class_counts"][s][c] for c in C.CLASSES])
    ax.barh(order, cnt, left=left, color=col, label=lab, height=0.7)
    left += cnt
ax.set_yticks(order, [TR[c] for c in C.CLASSES])
ax.set_xlabel("Görüntü sayısı")
ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.45, 1.13))
out = res / "figures"
fig.savefig(out / "fig_class_dist.pdf")
fig.savefig(out / "fig_class_dist.png")
print("yazıldı:", out / "fig_class_dist.pdf")
