"""Eğitim ve değerlendirme: sıfırdan / tam ince ayar (FT) ve doğrusal sondalama (LP).

Ortak kurallar (ön kayıt):
- Model seçimi yalnızca doğrulama makro-F1'i ile yapılır (koşu başına N_EVALS nokta);
  test kümesi seçilen checkpoint ile yalnızca bir kez değerlendirilir.
- Tohum; alt küme seçimini, ağırlık başlatmayı (başlık dahil), artırma
  rastgeleliğini ve veri sırasını birlikte kontrol eder (Bouthillier vd., 2021).
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

from . import config as C
from . import data as D
from . import models as M


# ------------------------------------------------------------------ yardımcılar
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _cosine(total: int):
    warm = max(1, int(C.WARMUP_FRAC * total))

    def f(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    return f


def _eval_points(total_steps: int) -> set:
    return set(np.unique(np.linspace(total_steps / C.N_EVALS, total_steps, C.N_EVALS)
                         .round().astype(int)).tolist())


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    per = f1_score(y_true, y_pred, average=None, labels=list(range(C.NUM_CLASSES)),
                   zero_division=0)
    out = {"test_acc": accuracy_score(y_true, y_pred),
           "test_macro_f1": float(per.mean())}
    out.update({f"f1_{c}": float(v) for c, v in zip(C.CLASSES, per)})
    return out


class Context:
    """Tüm veri GPU'da: Xd (N,3,64,64) uint8, yd (N,) long, bölme indeksleri."""

    def __init__(self, data: dict, split: dict, device):
        self.device = device
        self.Xd = D.to_device_uint8(data["X"], device)
        self.yd = torch.from_numpy(data["y"]).to(device)
        self.y = data["y"]
        self.split = split
        self.idx = {s: torch.from_numpy(split[s]).to(device) for s in ("train", "val", "test")}
        self.y_train = data["y"][split["train"]]
        self.y_val = data["y"][split["val"]]
        self.y_test = data["y"][split["test"]]
        self.scratch_norm = D.channel_stats(data["X"][split["train"]])
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, ctx: Context, idx, size, mean, std) -> np.ndarray:
    was = model.training
    model.eval()
    out = []
    for i in range(0, len(idx), C.EVAL_BATCH):
        xb = ctx.Xd[idx[i:i + C.EVAL_BATCH]].float().div_(255.0)
        with torch.autocast("cuda", dtype=torch.float16, enabled=ctx.device.type == "cuda"):
            out.append(model(D.preprocess(xb, size, mean, std)).argmax(1))
    model.train(was)
    return torch.cat(out).cpu().numpy()


# ------------------------------------------------------------------ FT / sıfırdan
def train_network(ctx: Context, model_name: str, regime: str, subset_pos: np.ndarray,
                  aug: bool, seed: int, lr: float, epochs: int) -> tuple[dict, np.ndarray]:
    """regime: 'scratch' (yalnızca small_cnn) veya 'ft'. subset_pos: eğitim havuzundaki konumlar."""
    assert regime in ("scratch", "ft")
    set_seed(seed)
    model, head, size, norm = M.build(model_name)
    mean, std = norm if norm is not None else ctx.scratch_norm
    model = model.to(ctx.device)
    is_cnn = model_name != "vit_s16"
    if is_cnn and ctx.device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    p_total, p_train = M.count_params(model)
    gflops = M.forward_gflops(model, size, ctx.device)

    head_ids = {id(p) for p in head.parameters()}
    if regime == "ft":
        groups = [{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": lr},
                  {"params": list(head.parameters()), "lr": lr * C.HEAD_LR_MULT}]
    else:
        groups = [{"params": list(model.parameters()), "lr": lr}]
    opt = torch.optim.AdamW(groups, weight_decay=C.WEIGHT_DECAY)

    train_global = ctx.idx["train"][torch.from_numpy(subset_pos).to(ctx.device)]
    n = len(train_global)
    bs = min(C.BATCH_SIZE, n)
    steps_per_epoch = math.ceil(n / bs)
    total = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine(total))
    use_amp = ctx.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.CrossEntropyLoss()
    eval_at = _eval_points(total)

    g_cpu = torch.Generator().manual_seed(seed)
    g_dev = torch.Generator(device=ctx.device).manual_seed(seed)
    best_f1, best_state, best_step = -1.0, None, -1
    eval_time, step = 0.0, 0
    model.train()
    _sync()
    t0 = time.perf_counter()
    for _ in range(epochs):
        perm = train_global[torch.randperm(n, generator=g_cpu).to(ctx.device)]
        for i in range(0, n, bs):
            bidx = perm[i:i + bs]
            xb = ctx.Xd[bidx]
            xf = D.augment(xb, g_dev) if aug else xb.float().div_(255.0)
            xin = D.preprocess(xf, size, mean, std)
            if is_cnn and ctx.device.type == "cuda":
                xin = xin.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = loss_fn(model(xin), ctx.yd[bidx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step in eval_at:
                _sync()
                te = time.perf_counter()
                pv = predict(model, ctx, ctx.idx["val"], size, mean, std)
                f1 = f1_score(ctx.y_val, pv, average="macro")
                if f1 > best_f1:
                    best_f1, best_step = f1, step
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                _sync()
                eval_time += time.perf_counter() - te
    _sync()
    total_time = time.perf_counter() - t0
    model.load_state_dict(best_state)
    pt = predict(model, ctx, ctx.idx["test"], size, mean, std)
    row = {"model": model_name, "regime": regime, "aug": int(aug), "seed": seed, "lr": lr,
           "n_train": n, "epochs": epochs, "steps": total, "best_step": best_step,
           "images_seen": epochs * n,
           "val_macro_f1": best_f1, "train_time_s": total_time - eval_time,
           "eval_time_s": eval_time, "params_total": p_total, "params_trainable": p_train,
           "gflops_fwd": gflops, "input_size": size, "weights": M.WEIGHT_IDS[model_name],
           "gpu": ctx.gpu, "extract_s_per_img": 0.0, "lp_views": 0,
           "final_loss": float(loss.item())}
    row.update(metrics(ctx.y_test, pt))
    del model, opt, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row, pt.astype(np.int8)


# ------------------------------------------------------------------ doğrusal sondalama
@torch.no_grad()
def extract_features(ctx: Context, model_name: str, n_views: int = 8) -> dict:
    """Dondurulmuş omurgadan özellik çıkarır.

    Eğitim havuzu için D4 grubunun n_views dönüşümünün her biri ayrı çıkarılır
    (artırma açık LP = her adımda rastgele bir görünüm seçmek; artırma kapalı LP =
    yalnızca görünüm 0). Doğrulama/test için yalnızca görünüm 0.
    Parlaklık/kontrast oynaması LP'de uygulanmaz (bildiride belirtilir).
    """
    m, dim = M.feature_extractor(model_name)
    m = m.to(ctx.device)
    size, mean, std = 224, C.IMAGENET_MEAN, C.IMAGENET_STD  # tüm ön-eğitimli modeller
    gflops = M.forward_gflops(m, size, ctx.device)
    p_total, _ = M.count_params(m)

    def run(idx, view):
        out = []
        for i in range(0, len(idx), C.EVAL_BATCH):
            xb = D.d4_view(ctx.Xd[idx[i:i + C.EVAL_BATCH]], view).float().div_(255.0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=ctx.device.type == "cuda"):
                out.append(m(D.preprocess(xb, size, mean, std)).half())
        return torch.cat(out)

    _sync()
    t0 = time.perf_counter()
    train = torch.stack([run(ctx.idx["train"], v) for v in range(n_views)])  # V,Ntr,D
    _sync()
    per_img = (time.perf_counter() - t0) / (n_views * len(ctx.idx["train"]))
    feats = {"train": train, "val": run(ctx.idx["val"], 0), "test": run(ctx.idx["test"], 0),
             "dim": dim, "extract_s_per_img": per_img, "gflops_fwd": gflops,
             "params_total": p_total}
    pool = train[0].float()
    feats["mu"], feats["sd"] = pool.mean(0), pool.std(0).clamp_min(1e-6)  # etiketsiz havuz istatistiği
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return feats


def train_linear_probe(ctx: Context, feats: dict, model_name: str, subset_pos: np.ndarray,
                       aug: bool, seed: int, lr: float) -> tuple[dict, np.ndarray]:
    set_seed(seed)
    dev = ctx.device
    head = nn.Linear(feats["dim"], C.NUM_CLASSES).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=C.LP_WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _cosine(C.LP_STEPS))
    loss_fn = nn.CrossEntropyLoss()
    mu, sd = feats["mu"], feats["sd"]
    Ftr = feats["train"]
    V = Ftr.shape[0] if aug else 1
    sub = torch.from_numpy(subset_pos).to(dev)
    ytr = torch.from_numpy(ctx.y_train).to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    eval_at = _eval_points(C.LP_STEPS)

    def logits(F):
        return head((F.float() - mu) / sd)

    best_f1, best_state, best_step = -1.0, None, -1
    _sync()
    t0 = time.perf_counter()
    eval_time = 0.0
    for step in range(1, C.LP_STEPS + 1):
        b = sub[torch.randint(0, len(sub), (C.LP_BATCH,), device=dev, generator=g)]
        v = torch.randint(0, V, (C.LP_BATCH,), device=dev, generator=g)
        loss = loss_fn(logits(Ftr[v, b]), ytr[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in eval_at:
            te = time.perf_counter()
            with torch.no_grad():
                pv = logits(feats["val"]).argmax(1).cpu().numpy()
            f1 = f1_score(ctx.y_val, pv, average="macro")
            if f1 > best_f1:
                best_f1, best_step = f1, step
                best_state = {k: v_.detach().clone() for k, v_ in head.state_dict().items()}
            eval_time += time.perf_counter() - te
    _sync()
    total_time = time.perf_counter() - t0
    head.load_state_dict(best_state)
    with torch.no_grad():
        pt = logits(feats["test"]).argmax(1).cpu().numpy()
    n = len(subset_pos)
    row = {"model": model_name, "regime": "lp", "aug": int(aug), "seed": seed, "lr": lr,
           "n_train": n, "epochs": 0, "steps": C.LP_STEPS, "best_step": best_step,
           "images_seen": n * V,  # her etiketli görüntünün V görünümünün özelliği bir kez çıkarılır
           "val_macro_f1": best_f1, "train_time_s": total_time - eval_time,
           "eval_time_s": eval_time, "params_total": feats["params_total"] + feats["dim"] * 10 + 10,
           "params_trainable": feats["dim"] * C.NUM_CLASSES + C.NUM_CLASSES,
           "gflops_fwd": feats["gflops_fwd"], "input_size": 224,
           "weights": M.WEIGHT_IDS[model_name], "gpu": ctx.gpu,
           "extract_s_per_img": feats["extract_s_per_img"], "lp_views": V,
           "final_loss": float(loss.item())}
    row.update(metrics(ctx.y_test, pt))
    return row, pt.astype(np.int8)
