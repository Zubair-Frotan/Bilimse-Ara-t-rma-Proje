"""Keşifsel veri analizi (Adım 3). PyTorch gerektirmez.

Üretilenler (results/figures ve results/eda_summary.json):
- fig_class_dist: bölme başına sınıf dağılımı
- fig_samples: her sınıftan örnek görüntüler
- fig_class_color: sınıf bazında kanal ortalamaları (tarım sınıflarının benzerliği)
- kanal istatistikleri (yalnızca eğitim), kopya raporu, alt küme boyutları
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C
from . import data as D

TR = {"AnnualCrop": "Yıllık ekin", "Forest": "Orman",
      "HerbaceousVegetation": "Otsu bitki örtüsü", "Highway": "Otoyol",
      "Industrial": "Sanayi", "Pasture": "Mera", "PermanentCrop": "Kalıcı ekin",
      "Residential": "Konut", "River": "Nehir", "SeaLake": "Deniz/Göl"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight",
                         "savefig.dpi": 300, "font.family": "DejaVu Sans"})
    return plt


def run_eda(data_dir, results_dir, n_samples=5):
    plt = _style()
    out = Path(results_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data = D.load_arrays(data_dir)
    split = D.get_split(data, data_dir)
    X, y = data["X"], data["y"]

    # 1) sınıf dağılımı
    counts = {s: np.bincount(y[split[s]], minlength=C.NUM_CLASSES) for s in ("train", "val", "test")}
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    left = np.zeros(C.NUM_CLASSES)
    labels = {"train": "Eğitim", "val": "Doğrulama", "test": "Test"}
    colors = {"train": "#2a5580", "val": "#7ea6cc", "test": "#c9d9ea"}
    order = np.arange(C.NUM_CLASSES)[::-1]
    for s in ("train", "val", "test"):
        ax.barh(order, counts[s], left=left, color=colors[s], label=labels[s], height=0.7)
        left += counts[s]
    ax.set_yticks(order, [TR[c] for c in C.CLASSES])
    ax.set_xlabel("Görüntü sayısı")
    ax.legend(frameon=False, fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.45, 1.13))
    fig.savefig(out / "fig_class_dist.pdf")
    fig.savefig(out / "fig_class_dist.png")
    plt.close(fig)

    # 2) örnek görüntüler (yalnızca eğitim havuzundan)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(n_samples, C.NUM_CLASSES, figsize=(7.0, 0.75 * n_samples))
    tr = split["train"]
    for ci, cname in enumerate(C.CLASSES):
        pick = rng.choice(tr[y[tr] == ci], n_samples, replace=False)
        for r, i in enumerate(pick):
            a = axes[r, ci]
            a.imshow(X[i])
            a.set_xticks([])
            a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            if r == 0:
                a.set_title(TR[cname], fontsize=6.5)
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    fig.savefig(out / "fig_samples.pdf")
    fig.savefig(out / "fig_samples.png")
    plt.close(fig)

    # 3) kanal istatistikleri (yalnızca eğitim) ve sınıf bazında renk
    mean, std = D.channel_stats(X[tr])
    cls_mean = np.stack([X[tr][y[tr] == c].reshape(-1, 3).mean(0) / 255 for c in range(C.NUM_CLASSES)])
    cls_std = np.stack([X[tr][y[tr] == c].reshape(-1, 3).std(0) / 255 for c in range(C.NUM_CLASSES)])
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    w = 0.26
    for k, (ch, col) in enumerate(zip("RGB", ["#c0392b", "#27ae60", "#2e6db4"])):
        ax.bar(np.arange(C.NUM_CLASSES) + (k - 1) * w, cls_mean[:, k], w, color=col, label=ch)
    ax.set_xticks(np.arange(C.NUM_CLASSES), [TR[c] for c in C.CLASSES], rotation=50, ha="right")
    ax.set_ylabel("Ortalama yoğunluk [0–1]")
    ax.legend(frameon=False, ncol=3, fontsize=7)
    fig.savefig(out / "fig_class_color.pdf")
    fig.savefig(out / "fig_class_color.png")
    plt.close(fig)

    # 4) görüntü düzeyinde parlaklık aykırıları (renk kayması / bulut adayı)
    bright = X.reshape(len(X), -1).mean(1) / 255
    z = (bright - bright.mean()) / bright.std()
    outliers = np.flatnonzero(np.abs(z) > 4)
    if len(outliers):
        k = min(10, len(outliers))
        fig, axes = plt.subplots(1, k, figsize=(0.7 * k, 0.9))
        axes = np.atleast_1d(axes)
        for a, i in zip(axes, outliers[np.argsort(-np.abs(z[outliers]))][:k]):
            a.imshow(X[i])
            a.set_title(TR[C.CLASSES[y[i]]], fontsize=5)
            a.axis("off")
        fig.savefig(out / "fig_outliers.png")
        plt.close(fig)

    subsets = D.make_subsets(y[tr], 0)
    summary = {
        "n_total": int(len(X)), "split_source": split["source"],
        "split_sizes": {s: int(len(split[s])) for s in ("train", "val", "test")},
        "class_counts": {s: dict(zip(C.CLASSES, counts[s].tolist())) for s in counts},
        "imbalance_ratio_train": float(counts["train"].max() / counts["train"].min()),
        "train_channel_mean": mean, "train_channel_std": std,
        "class_channel_mean": {c: cls_mean[i].round(4).tolist() for i, c in enumerate(C.CLASSES)},
        "class_channel_std": {c: cls_std[i].round(4).tolist() for i, c in enumerate(C.CLASSES)},
        "brightness_outliers_|z|>4": int(len(outliers)),
        "duplicates": D.duplicate_report(X, split),
        "subset_sizes_seed0": {f"{f:g}": int(len(v)) for f, v in subsets.items()},
        "subset_min_per_class_seed0": {
            f"{f:g}": int(np.bincount(y[tr][v], minlength=C.NUM_CLASSES).min())
            for f, v in subsets.items()},
    }
    (Path(results_dir) / "eda_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary
