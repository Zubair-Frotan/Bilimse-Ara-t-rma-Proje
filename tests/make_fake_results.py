"""YALNIZCA TEST İÇİN: analiz hattını sınamak üzere SAHTE sonuç üretir.

Bu dosyanın ürettiği sayılar gerçek deney sonucu DEĞİLDİR ve bildiride
kullanılamaz. Çıktı klasörüne FAKE_DATA_DO_NOT_USE.txt işareti bırakılır.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config as C  # noqa: E402

out = Path(sys.argv[1])
(out / "preds").mkdir(parents=True, exist_ok=True)
(out / "FAKE_DATA_DO_NOT_USE.txt").write_text("Bu klasördeki sonuçlar sahtedir (test).")
rng = np.random.default_rng(0)
y = np.repeat(np.arange(10), 540)
np.save(out / "y_test.npy", y.astype(np.int8))
base = {("small_cnn", "scratch"): [70, 82, 88, 93, 97.5], ("resnet18", "lp"): [80, 86, 88, 89, 90],
        ("resnet18", "ft"): [82, 91, 94, 96, 98.3], ("resnet50", "lp"): [81, 87, 89, 90, 91],
        ("resnet50", "ft"): [84, 92, 95, 97, 98.6], ("efficientnet_b0", "lp"): [82, 88, 90, 91, 92],
        ("efficientnet_b0", "ft"): [85, 92, 95, 97, 98.7], ("vit_s16", "lp"): [83, 89, 91, 92, 93],
        ("vit_s16", "ft"): [80, 90, 94, 96.5, 98.5]}
rows = []
for (m, r), accs in base.items():
    for aug in (1, 0):
        if aug == 0 and (m, r) not in C.ABLATION_CONFIGS:
            continue
        for fi, f in enumerate(C.FRACTIONS):
            for s in C.SEEDS:
                acc = accs[fi] - (0 if aug else (4 - fi) * 0.8) + rng.normal(0, 2.0 / (fi + 1))
                p = y.copy()
                wrong = rng.random(len(y)) > acc / 100
                p[wrong] = (y[wrong] + rng.integers(1, 10, wrong.sum())) % 10
                rid = C.run_id(m, r, f, aug, s)
                np.save(out / "preds" / f"{rid}.npy", p.astype(np.int8))
                f1 = []
                for c in range(10):
                    tp = np.sum((p == c) & (y == c))
                    f1.append(2 * tp / (np.sum(p == c) + np.sum(y == c)))
                rows.append({"run_id": rid, "phase": "main", "model": m, "regime": r, "aug": aug,
                             "seed": s, "lr": 1e-3, "n_train": int(16200 * f), "epochs": 1, "steps": 1,
                             "best_step": 1, "images_seen": int(16200 * f * (8 if r == "lp" else 20)),
                             "val_macro_f1": np.mean(f1), "train_time_s": 30 * (1 + 10 * f) * (0.1 if r == "lp" else 1),
                             "eval_time_s": 5.0, "params_total": 11e6, "params_trainable": 5e3 if r == "lp" else 11e6,
                             "gflops_fwd": 1.8, "input_size": 224, "weights": "x", "gpu": "FAKE",
                             "extract_s_per_img": 0.001 if r == "lp" else 0, "lp_views": 8 if r == "lp" else 0,
                             "final_loss": 0.1, "test_acc": np.mean(p == y), "test_macro_f1": np.mean(f1),
                             **{f"f1_{c}": v for c, v in zip(C.CLASSES, f1)}, "fraction": f,
                             "timestamp": "x"})
with open(out / "results.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(len(rows), "sahte koşu yazıldı")
