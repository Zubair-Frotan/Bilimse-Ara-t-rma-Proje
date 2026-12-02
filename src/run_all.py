"""Deney yöneticisi: aşamalar, devam ettirme (resume) ve sonuç kaydı.

Kullanım (Colab/Jupyter/terminal):
    python -m src.run_all --phase eda      --data_dir data --results_dir results
    python -m src.run_all --phase smoke    ...
    python -m src.run_all --phase tune     ...
    python -m src.run_all --phase main     ...   # LP + sıfırdan + FT, 7 tohum
    python -m src.run_all --phase ablation ...   # H4: artırma kapalı
    python -m src.run_all --phase all      ...   # hepsi sırayla

Her koşu bitince results/results.csv'ye bir satır ve results/preds/<run_id>.npy
(test tahminleri, McNemar için) yazılır. Aynı komut yeniden çalıştırıldığında
tamamlanmış koşular atlanır; Colab bağlantısı koparsa hücreyi yeniden çalıştırın.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config as C
from . import data as D


# ------------------------------------------------------------------ kayıt
class Store:
    def __init__(self, results_dir):
        self.dir = Path(results_dir)
        (self.dir / "preds").mkdir(parents=True, exist_ok=True)
        self.files = {"main": self.dir / "results.csv", "tune": self.dir / "tune.csv",
                      "smoke": self.dir / "smoke.csv"}

    def done(self, phase: str) -> set:
        f = self.files[phase]
        if not f.exists():
            return set()
        with open(f, newline="") as fh:
            return {r["run_id"] for r in csv.DictReader(fh)}

    def add(self, phase: str, rid: str, row: dict, preds=None, extra=None):
        row = {"run_id": rid, "phase": phase, **(extra or {}), **row,
               "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        f = self.files[phase]
        new = not f.exists()
        if not new:  # sütun sırasını mevcut başlıkla eşle
            with open(f, newline="") as fh:
                header = next(csv.reader(fh))
            for k in row:
                if k not in header:
                    raise RuntimeError(f"Yeni sütun {k}: CSV başlığıyla uyuşmuyor")
        else:
            header = list(row)
        with open(f, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=header)
            if new:
                w.writeheader()
            w.writerow(row)
        if preds is not None and phase == "main":
            np.save(self.dir / "preds" / f"{rid}.npy", preds)


class Budget:
    def __init__(self, max_minutes):
        self.t0, self.max = time.time(), max_minutes

    def exhausted(self):
        if self.max and (time.time() - self.t0) / 60 > self.max:
            print(f"\n>>> Süre bütçesi ({self.max} dk) doldu. Hücreyi yeniden çalıştırınca "
                  "kaldığı yerden devam eder.")
            return True
        return False


# ------------------------------------------------------------------ hazırlık
def prepare(data_dir, results_dir, device):
    from .train import Context
    data = D.load_arrays(data_dir)
    split = D.get_split(data, data_dir)
    res = Path(results_dir)
    res.mkdir(parents=True, exist_ok=True)
    subsets = {s: D.make_subsets(data["y"][split["train"]], s) for s in C.SEEDS}
    sp = res / "subsets.json"
    if not sp.exists():
        D.save_subsets(sp, subsets, split["source"])
        np.save(res / "y_test.npy", data["y"][split["test"]].astype(np.int8))
    else:  # kayıtlı alt kümelerle birebir aynı olmalı (tekrarlanabilirlik denetimi)
        saved = json.loads(sp.read_text())
        if saved["split_source"] != split["source"]:
            raise RuntimeError(
                f"Bölme kaynağı değişti ({saved['split_source']} → {split['source']}). "
                "Farklı bölmelerin sonuçları karıştırılamaz; bölme listesini indirmeyi tekrar deneyin.")
        for s in C.SEEDS:
            for f in C.FRACTIONS:
                assert saved["subsets"][str(s)][f"{f:g}"] == subsets[s][f].tolist(), \
                    "Kayıtlı alt kümeler yeniden üretilenlerle uyuşmuyor!"
    ctx = Context(data, split, device)
    ctx.data_dir = str(data_dir)
    _write_env(res, ctx, split["source"])
    return ctx, subsets


def _write_env(res: Path, ctx, split_source):
    import torch
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "gpu": ctx.gpu, "split_source": split_source, "cuda": torch.version.cuda}
    try:
        import torchvision
        import timm
        import sklearn
        env.update(torchvision=torchvision.__version__, timm=timm.__version__,
                   sklearn=sklearn.__version__)
    except Exception:  # noqa: BLE001
        pass
    envs = res / "env.json"
    hist = json.loads(envs.read_text()) if envs.exists() else []
    if not hist or hist[-1] != env:
        hist.append(env)
    envs.write_text(json.dumps(hist, indent=1))


def cached_features(ctx, model):
    """LP özellikleri model başına bir kez çıkarılır, yerel diske önbelleğe alınır
    (omurga donuk ve deterministik olduğu için tohumlar arasında aynıdır)."""
    import torch
    from . import train as T
    p = Path(ctx.data_dir) / "features" / f"{model}.pt"
    if p.exists():
        f = torch.load(p, map_location=ctx.device)
        print(f"  {model} özellikleri önbellekten yüklendi")
        return f
    f = T.extract_features(ctx, model)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(f, p)
    return f


def tuned_lrs(res: Path) -> dict:
    p = res / "tuned_lr.json"
    if not p.exists():
        raise RuntimeError("Önce 'tune' aşamasını çalıştırın (tuned_lr.json yok).")
    return json.loads(p.read_text())


# ------------------------------------------------------------------ aşamalar
def phase_eda(data_dir, results_dir):
    from .eda import run_eda
    run_eda(data_dir, results_dir)


def phase_smoke(ctx, subsets, store):
    """Uçtan uca hızlı denetim (~5 dk): her rejimden kısa birer koşu."""
    from . import train as T
    s = 0
    sub = subsets[s][0.05]
    for model, regime, epochs in [("small_cnn", "scratch", 2), ("resnet18", "ft", 1)]:
        t = time.time()
        row, _ = T.train_network(ctx, model, regime, sub, True, s, C.LR_GRID[regime][1], epochs)
        print(f"  {model}/{regime}: val F1={row['val_macro_f1']:.3f} test F1={row['test_macro_f1']:.3f}"
              f" ({time.time() - t:.0f} s)")
        store.add("smoke", f"smoke_{model}_{regime}_{int(time.time())}", row)
    feats = T.extract_features(ctx, "resnet18", n_views=2)
    row, _ = T.train_linear_probe(ctx, feats, "resnet18", sub, True, s, C.LR_GRID["lp"][1])
    print(f"  resnet18/lp: val F1={row['val_macro_f1']:.3f} test F1={row['test_macro_f1']:.3f}")
    store.add("smoke", f"smoke_resnet18_lp_{int(time.time())}", row)
    print("Duman testi tamam. Değerler düşükse sorun değil: koşular bilerek çok kısa.")


def phase_tune(ctx, subsets, store, budget):
    """Her (model, rejim) için 3 öğrenme oranı; %10 etiket, tohum 0, artırma açık."""
    from . import train as T
    res = store.dir
    done = store.done("tune")
    sub = subsets[C.TUNE_SEED][C.TUNE_FRACTION]
    feats_cache = {}
    for model, regime in C.CONFIGS:
        for lr in C.LR_GRID[regime]:
            rid = f"tune__{model}__{regime}__lr{lr:g}"
            if rid in done:
                continue
            if budget.exhausted():
                return
            if regime == "lp":
                if model not in feats_cache:
                    feats_cache = {model: cached_features(ctx, model)}
                row, _ = T.train_linear_probe(ctx, feats_cache[model], model, sub, True,
                                              C.TUNE_SEED, lr)
            else:
                ep = (C.SCRATCH_EPOCHS if regime == "scratch" else C.FT_EPOCHS)[C.TUNE_FRACTION]
                row, _ = T.train_network(ctx, model, regime, sub, True, C.TUNE_SEED, lr, ep)
            row["fraction"] = C.TUNE_FRACTION
            store.add("tune", rid, row)
            print(f"  {rid}: val F1={row['val_macro_f1']:.4f}")
    # en iyi lr seçimi (yalnızca doğrulama makro-F1)
    import pandas as pd
    df = pd.read_csv(store.files["tune"])
    best = {}
    for (model, regime), g in df.groupby(["model", "regime"]):
        best[f"{model}__{regime}"] = float(g.loc[g["val_macro_f1"].idxmax(), "lr"])
    if len(best) == len(C.CONFIGS):
        (res / "tuned_lr.json").write_text(json.dumps(best, indent=1))
        print("Seçilen öğrenme oranları:", best)


def _run_grid(ctx, subsets, store, budget, configs, aug: bool):
    """Tohum dış döngüde: süre biterse elde dengeli (aynı tohum sayılı) sonuçlar kalır."""
    from . import train as T
    lrs = tuned_lrs(store.dir)
    done = store.done("main")
    for seed in C.SEEDS:
        for model, regime in configs:
            todo = [f for f in C.FRACTIONS
                    if C.run_id(model, regime, f, aug, seed) not in done]
            if not todo:
                continue
            feats = None
            for f in todo:
                if budget.exhausted():
                    return False
                rid = C.run_id(model, regime, f, aug, seed)
                lr = lrs[f"{model}__{regime}"]
                t = time.time()
                if regime == "lp":
                    if feats is None:
                        feats = cached_features(ctx, model)
                    row, preds = T.train_linear_probe(ctx, feats, model, subsets[seed][f],
                                                      aug, seed, lr)
                else:
                    ep = (C.SCRATCH_EPOCHS if regime == "scratch" else C.FT_EPOCHS)[f]
                    row, preds = T.train_network(ctx, model, regime, subsets[seed][f],
                                                 aug, seed, lr, ep)
                row["fraction"] = f
                store.add("main", rid, row, preds)
                print(f"  [{datetime.now():%H:%M}] {rid}: test makro-F1={row['test_macro_f1']:.4f}"
                      f" ({time.time() - t:.0f} s)")
            del feats
    return True


def phase_main(ctx, subsets, store, budget):
    return _run_grid(ctx, subsets, store, budget, C.CONFIGS, aug=True)


def phase_ablation(ctx, subsets, store, budget):
    return _run_grid(ctx, subsets, store, budget, C.ABLATION_CONFIGS, aug=False)


def progress(results_dir):
    store = Store(results_dir)
    done = store.done("main")
    n_main = len(C.CONFIGS) * len(C.FRACTIONS) * len(C.SEEDS)
    n_abl = len(C.ABLATION_CONFIGS) * len(C.FRACTIONS) * len(C.SEEDS)
    m = sum(1 for r in done if "__aug1__" in r)
    a = sum(1 for r in done if "__aug0__" in r)
    print(f"Ana deney: {m}/{n_main} · Ablasyon: {a}/{n_abl} · "
          f"Ayarlama: {len(store.done('tune'))}/{len(C.CONFIGS) * 3}")


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True,
                    choices=["eda", "smoke", "tune", "main", "ablation", "all", "progress"])
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--max_minutes", type=float, default=0,
                    help="Bu süre dolunca temiz biçimde dur (0 = sınırsız)")
    a = ap.parse_args(argv)
    if a.phase == "progress":
        return progress(a.results_dir)
    if a.phase == "eda":
        return phase_eda(a.data_dir, a.results_dir)
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("UYARI: GPU yok. Deneyler CPU'da pratik değildir.")
    torch.backends.cudnn.benchmark = True
    ctx, subsets = prepare(a.data_dir, a.results_dir, device)
    store, budget = Store(a.results_dir), Budget(a.max_minutes)
    if a.phase == "smoke":
        phase_smoke(ctx, subsets, store)
    if a.phase in ("tune", "all"):
        phase_tune(ctx, subsets, store, budget)
    if a.phase in ("main", "all"):
        phase_main(ctx, subsets, store, budget)
    if a.phase in ("ablation", "all"):
        phase_ablation(ctx, subsets, store, budget)
    progress(a.results_dir)


if __name__ == "__main__":
    main()
