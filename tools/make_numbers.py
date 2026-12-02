"""Bildiride geçen tüm sayıları analiz çıktılarından üretir → paper/generated/numbers.tex

Metinde \\N{anahtar} biçiminde kullanılır; böylece sonuçlar güncellenince metin de
güncellenir ve elle kopyalama hatası olmaz.

    python tools/make_numbers.py results
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

res = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "results")
an = res / "analysis"
out = {}


def tr(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", "{,}").replace("-", "$-$")


def pct(f):
    return f"{f * 100:g}"


short = {"small_cnn": "cnn", "resnet18": "rn18", "resnet50": "rn50",
         "efficientnet_b0": "effb0", "vit_s16": "vit"}

d = pd.read_csv(res / "results.csv")
d["mf1"] = d["test_macro_f1"] * 100
g = d.groupby(["model", "regime", "aug", "fraction"])["mf1"].agg(["mean", "std", "count"]).reset_index()
for _, r in g.iterrows():
    k = f"{short[r['model']]}-{r['regime']}-{pct(r['fraction'])}" + ("" if r["aug"] else "-noaug")
    out["m-" + k] = tr(r["mean"])
    out["s-" + k] = tr(r["std"])
    out["n-" + k] = str(int(r["count"]))
d["acc"] = d["test_acc"] * 100
ga = d[d["aug"] == 1].groupby(["model", "regime", "fraction"])["acc"].mean().reset_index()
for _, r in ga.iterrows():
    out[f"acc-{short[r['model']]}-{r['regime']}-{pct(r['fraction'])}"] = tr(r["acc"], 2)
# sınıf bazında F1 (tohum ortalaması) ve karışıklık oranları
import numpy as np  # noqa: E402
y = np.load(res / "y_test.npy").astype(int)
K = C.NUM_CLASSES
for (m, rg, f), sub in d[d["aug"] == 1].groupby(["model", "regime", "fraction"]):
    for c in C.CLASSES:
        out[f"f1-{short[m]}-{rg}-{pct(f)}-{c}"] = tr(sub[f"f1_{c}"].mean() * 100)
    cm = np.zeros((K, K))
    for rid in sub["run_id"]:
        p = np.load(res / "preds" / f"{rid}.npy").astype(int)
        cm += np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    cm = cm / cm.sum(1, keepdims=True) * 100
    for i, ci in enumerate(C.CLASSES):
        for j, cj in enumerate(C.CLASSES):
            if i != j and cm[i, j] >= 1.0:
                out[f"cm-{short[m]}-{rg}-{pct(f)}-{ci}-{cj}"] = tr(cm[i, j])
out["nruns"] = str(len(d))
out["nseeds-min"] = str(int(g["count"].min()))
out["nseeds-max"] = str(int(g["count"].max()))

# hipotez testleri
for h in ("H1", "H2", "H3", "H4"):
    t = pd.read_csv(an / f"tests_{h}.csv")
    for _, r in t.iterrows():
        a = r["A"].replace(" (artırmasız)", "")
        model = next(m for m, (mm, rg) in [(c[0], c) for c in C.CONFIGS] if C.DISPLAY[(mm, rg)] == a)
        regime = next(rg for (mm, rg) in C.CONFIGS if C.DISPLAY[(mm, rg)] == a)
        if h == "H3":
            other = "rn50" if "ResNet-50" in r["B"] else "effb0"
            k = f"{h}-{other}-{pct(r['fraction'])}"
        elif h == "H4":
            k = f"{h}-{short[model]}-{regime}-{pct(r['fraction'])}"
        else:
            k = f"{h}-{short[model]}-{pct(r['fraction'])}"
        out["d-" + k] = tr(r["diff"])
        out["lo-" + k] = tr(r["ci_lo"])
        out["hi-" + k] = tr(r["ci_hi"])
        out["sa-" + k] = str(int(r["sig_A_better"]))
        out["sb-" + k] = str(int(r["sig_B_better"]))
        out["ns-" + k] = str(int(r["n_seeds"]))
        out["a-" + k] = tr(r["A12"], 2)
        out["v-" + k] = r["verdict"]
    # aralıklar (özet cümleler için)
    for f in C.FRACTIONS:
        sub = t[t["fraction"] == f]
        if len(sub):
            out[f"dmin-{h}-{pct(f)}"] = tr(sub["diff"].min())
            out[f"dmax-{h}-{pct(f)}"] = tr(sub["diff"].max())
    vc = t["verdict"].value_counts()
    out[f"vsup-{h}"] = str(int(sum(v for k, v in vc.items() if k.startswith("destekleniyor"))))
    out[f"vtot-{h}"] = str(int(sum(v for k, v in vc.items() if k != "betimsel")))

# maliyet
ct = pd.read_csv(an / "cost.csv")
for _, r in ct.iterrows():
    m, rg = eval(r["config"]) if isinstance(r["config"], str) else r["config"]
    k = f"{short[m]}-{rg}-{pct(r['fraction'])}"
    out["t-" + k] = tr(r["minutes"], 2)
    out["pf-" + k] = tr(r["pflop"], 3)
for m in C.MODELS:
    rr = ct[ct["config"].astype(str).str.contains(f"'{m}'")].iloc[0]
    out[f"params-{short[m]}"] = tr(rr["params"] / 1e6, 2)
    out[f"gflops-{short[m]}"] = tr(rr["gflops"], 2)
    lp = ct[ct["config"].astype(str) == str((m, "lp"))]
    if len(lp):
        out[f"ptrain-{short[m]}-lp"] = f"{int(lp['trainable'].iloc[0]):,}".replace(",", ".")
# süre oranları LP/FT
for m in C.PRETRAINED:
    for f in C.FRACTIONS:
        a = ct[(ct["config"].astype(str) == str((m, "lp"))) & (ct["fraction"] == f)]["minutes"].iloc[0]
        b = ct[(ct["config"].astype(str) == str((m, "ft"))) & (ct["fraction"] == f)]["minutes"].iloc[0]
        out[f"ratio-{short[m]}-{pct(f)}"] = tr(100 * a / b, 0)

nums = json.loads((an / "numbers.json").read_text())
fr = nums.get("friedman", {})
if fr:
    out["fr-chi2"] = tr(fr["chi2"], 2)
    out["fr-p"] = f"{fr['p']:.1e}".replace(".", "{,}").replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}"
    out["fr-cd"] = tr(fr["CD"], 2)
    for name, rk in fr["avg_rank"].items():
        key = [short[c[0]] + "-" + c[1] for c in C.CONFIGS if C.DISPLAY[c] == name][0]
        out["rk-" + key] = tr(rk)
out["gpuh"] = tr(nums["total_gpu_hours"], 1)
if "bootstrap_ci_width_median_pts" in nums:
    out["bw-med"] = tr(nums["bootstrap_ci_width_median_pts"], 1)
    out["bw-max"] = tr(nums["bootstrap_ci_width_max_pts"], 1)

eda = json.loads((res / "eda_summary.json").read_text())
out["eda-imb"] = tr(eda["imbalance_ratio_train"], 2)
out["eda-dup"] = str(eda["duplicates"]["duplicate_groups"])
out["eda-n1"] = str(eda["subset_sizes_seed0"]["0.01"])
out["eda-min1"] = str(eda["subset_min_per_class_seed0"]["0.01"])
env = json.loads((res / "env.json").read_text())[-1]
out["env-gpu"] = env["gpu"]
for k in ("torch", "torchvision", "timm", "sklearn", "python"):
    out["env-" + k] = env[k].split("+")[0]
lr = json.loads((res / "tuned_lr.json").read_text())
for k, v in lr.items():
    m, rg = k.split("__")
    e = int(math.floor(math.log10(v)))
    mant = v / 10 ** e
    out[f"lr-{short[m]}-{rg}"] = (f"{mant:g}\\cdot" if abs(mant - 1) > 1e-9 else "") + f"10^{{{e}}}"

lines = ["% Otomatik üretildi: tools/make_numbers.py — elle düzenlemeyin.",
         r"\providecommand{\N}[1]{\ifcsname num@#1\endcsname\csname num@#1\endcsname\else\textbf{??#1??}\fi}"]
for k, v in sorted(out.items()):
    lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{v}}}")
gen = ROOT / "paper" / "generated"
gen.mkdir(parents=True, exist_ok=True)
(gen / "numbers.tex").write_text("\n".join(lines) + "\n")
print(len(out), "sayı yazıldı →", gen / "numbers.tex")
