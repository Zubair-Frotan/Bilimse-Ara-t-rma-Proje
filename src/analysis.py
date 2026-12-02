"""Önceden kayıtlı analiz planı (öneri §7). PyTorch gerektirmez.

Girdi : results/results.csv, results/preds/*.npy, results/y_test.npy
Çıktı : results/analysis/  (LaTeX tabloları, şekiller, numbers.json)

Plan:
1. Birincil çıkarım: aynı test kümesinde, her tohumda ayrı McNemar testi
   (uyuşmazlık b+c < 25 ise tam binom), aile içinde Holm düzeltmesi.
2. Tohumlar arası: eşleştirilmiş ortalama fark, t-dağılımlı %95 GA, Vargha–Delaney A12.
3. Karar kuralı: tohumların ≥6/7'sinde beklenen yönde anlamlı VE ortalama farkın
   GA'sı sıfırı beklenen yönde dışlıyor → "destekleniyor".
   |fark| < 0,5 puan ve GA ±1 puan içinde → "pratikte eşdeğer".
4. Betimsel: Friedman + Nemenyi (bloklar = 5 etiket oranı, değer = tohum ortalaması).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

PTS = 100.0  # metrikleri yüzde puan olarak raporla


# ------------------------------------------------------------------ istatistik
def mcnemar(y, pa, pb):
    """İki modelin aynı test kümesindeki tahminleri. Döndürür (b, c, p).
    b: A doğru & B yanlış, c: A yanlış & B doğru."""
    ca, cb = pa == y, pb == y
    b, c = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
    n = b + c
    if n == 0:
        return b, c, 1.0
    if n < 25:
        p = min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5))
    else:
        p = float(stats.chi2.sf((abs(b - c) - 1) ** 2 / n, 1))
    return b, c, p


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def a12(x, y):
    """Vargha–Delaney A12 = P(X > Y) + 0,5·P(X = Y)."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def t_ci(d, level=0.95):
    d = np.asarray(d, float)
    n = len(d)
    m = d.mean()
    if n < 2:
        return m, np.nan, np.nan
    h = stats.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / math.sqrt(n)
    return m, m - h, m + h


def bootstrap_macro_f1(y, p, B=2000, seed=0):
    """Test kümesi üzerinde yeniden örnekleme ile makro-F1 için %95 GA."""
    rng = np.random.default_rng(seed)
    n, K = len(y), C.NUM_CLASSES
    codes = y.astype(np.int64) * K + p.astype(np.int64)
    vals = np.empty(B)
    for b in range(B):
        cm = np.bincount(codes[rng.integers(0, n, n)], minlength=K * K).reshape(K, K)
        tp = np.diag(cm)
        denom = cm.sum(0) + cm.sum(1)
        f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
        vals[b] = f1.mean()
    return np.percentile(vals, [2.5, 97.5])


def nemenyi_cd(k, n, alpha=0.05):
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return q * math.sqrt(k * (k + 1) / (6 * n))


# ------------------------------------------------------------------ veri
class Results:
    def __init__(self, results_dir):
        self.dir = Path(results_dir)
        df = pd.read_csv(self.dir / "results.csv")
        df["config"] = list(zip(df["model"], df["regime"]))
        df["name"] = df["config"].map(C.DISPLAY)
        df["mf1"] = df["test_macro_f1"] * PTS
        df["acc"] = df["test_acc"] * PTS
        self.df = df
        self.y = np.load(self.dir / "y_test.npy").astype(np.int64)
        self._preds = {}

    def preds(self, rid):
        if rid not in self._preds:
            self._preds[rid] = np.load(self.dir / "preds" / f"{rid}.npy").astype(np.int64)
        return self._preds[rid]

    def seeds_common(self, cfgs, f, aug_list):
        """Verilen tüm (yapılandırma, artırma) çiftlerinde tamamlanmış ortak tohumlar."""
        d = self.df
        sets = []
        for cfg, aug in zip(cfgs, aug_list):
            m = (d["model"] == cfg[0]) & (d["regime"] == cfg[1]) & (d["fraction"] == f) & (d["aug"] == aug)
            sets.append(set(d.loc[m, "seed"]))
        return sorted(set.intersection(*sets)) if sets else []

    def value(self, cfg, f, aug, seed, col="mf1"):
        d = self.df
        m = ((d["model"] == cfg[0]) & (d["regime"] == cfg[1]) & (d["fraction"] == f)
             & (d["aug"] == aug) & (d["seed"] == seed))
        return float(d.loc[m, col].iloc[0])


# ------------------------------------------------------------------ hipotez aileleri
def families():
    """(aile, açıklama, [(A, augA, B, augB, f, beklenen)]) — beklenen: 'A>B', 'B>A', 'eq'."""
    F = C.FRACTIONS
    fam = {}
    fam["H1"] = [((m, "ft"), 1, ("small_cnn", "scratch"), 1, f, "A>B")
                 for m in C.PRETRAINED for f in F]
    fam["H2"] = [((m, "ft"), 1, (m, "lp"), 1, f, "A>B" if f >= 0.10 else "B>=A")
                 for m in C.PRETRAINED for f in F]
    fam["H3"] = [(("vit_s16", "ft"), 1, (o, "ft"), 1, f,
                  "B>A" if f <= 0.05 else ("eq" if f == 1.0 else "none"))
                 for o in ("resnet50", "efficientnet_b0") for f in F]
    fam["H4"] = [(cfg, 1, cfg, 0, f, "A>B") for cfg in C.ABLATION_CONFIGS for f in F]
    return fam


def test_family(R: Results, comps):
    """Her tohumda McNemar + aile içi Holm; tohumlar arası özet."""
    seeds_all = sorted(set(R.df["seed"]))
    per_seed_p = {}
    rows = []
    for s in seeds_all:
        ps, idx = [], []
        for j, (A, aa, B, ab, f, exp) in enumerate(comps):
            if s not in R.seeds_common([A, B], f, [aa, ab]):
                continue
            ra, rb = C.run_id(*A, f, aa, s), C.run_id(*B, f, ab, s)
            b, c, p = mcnemar(R.y, R.preds(ra), R.preds(rb))
            ps.append(p)
            idx.append((j, b, c, p))
        if not ps:
            continue
        adj = holm(ps)
        for (j, b, c, p), pa in zip(idx, adj):
            per_seed_p.setdefault(j, []).append((s, b, c, p, pa))
    for j, (A, aa, B, ab, f, exp) in enumerate(comps):
        seeds = R.seeds_common([A, B], f, [aa, ab])
        if not seeds:
            continue
        xa = np.array([R.value(A, f, aa, s) for s in seeds])
        xb = np.array([R.value(B, f, ab, s) for s in seeds])
        d = xa - xb
        m, lo, hi = t_ci(d)
        recs = per_seed_p.get(j, [])
        sig_a = sum(1 for (_, b, c, _, pa) in recs if pa < 0.05 and b > c)
        sig_b = sum(1 for (_, b, c, _, pa) in recs if pa < 0.05 and c > b)
        n = len(seeds)
        need = math.ceil(n * 6 / 7)
        if exp == "A>B":
            verdict = "destekleniyor" if (sig_a >= need and lo > 0) else "desteklenmiyor"
        elif exp == "B>A":
            verdict = "destekleniyor" if (sig_b >= need and hi < 0) else "desteklenmiyor"
        elif exp == "B>=A":
            eq = abs(m) < 0.5 and lo > -1 and hi < 1
            verdict = ("destekleniyor (B üstün)" if (sig_b >= need and hi < 0) else
                       "destekleniyor (eşdeğer)" if eq else "desteklenmiyor")
        elif exp == "eq":
            verdict = "destekleniyor (eşdeğer)" if (abs(m) < 0.5 and lo > -1 and hi < 1) else "desteklenmiyor"
        else:
            verdict = "betimsel"
        rows.append({"A": C.DISPLAY[A] + ("" if aa else " (artırmasız)"),
                     "B": C.DISPLAY[B] + ("" if ab else " (artırmasız)"),
                     "fraction": f, "expected": exp, "n_seeds": n,
                     "mean_A": xa.mean(), "mean_B": xb.mean(), "diff": m, "ci_lo": lo, "ci_hi": hi,
                     "A12": a12(xa, xb), "sig_A_better": sig_a, "sig_B_better": sig_b,
                     "median_b": float(np.median([r[1] for r in recs])) if recs else np.nan,
                     "median_c": float(np.median([r[2] for r in recs])) if recs else np.nan,
                     "verdict": verdict})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ tablolar
def tr(x, d=1, sign=False):
    """Türkçe ondalık virgül."""
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace(".", ",").replace("-", "$-$")


def fmt_pm(m, s, d=1):
    return f"{tr(m, d)} $\\pm$ {tr(s, d)}"


def frac_tex(f):
    return f"\\%{f * 100:g}".replace(".", ",")


def main_table(R: Results):
    d = R.df[R.df["aug"] == 1]
    g = d.groupby(["config", "fraction"])["mf1"].agg(["mean", "std", "count"]).reset_index()
    lines = []
    best = g.loc[g.groupby("fraction")["mean"].idxmax()].set_index("fraction")["config"].to_dict()
    for cfg in C.CONFIGS:
        cells = []
        for f in C.FRACTIONS:
            r = g[(g["config"] == cfg) & (g["fraction"] == f)]
            if r.empty:
                cells.append("--")
                continue
            s = fmt_pm(r["mean"].iloc[0], r["std"].iloc[0])
            cells.append(f"\\textbf{{{s}}}" if best.get(f) == cfg else s)
        lines.append(f"{C.DISPLAY[cfg]} & " + " & ".join(cells) + r" \\")
    n_seeds = int(g["count"].max()) if len(g) else 0
    head = (r"\begin{tabular}{l" + "c" * len(C.FRACTIONS) + "}\n\\toprule\n"
            r"Yapılandırma & " + " & ".join(frac_tex(f) for f in C.FRACTIONS)
            + r" \\" + "\n\\midrule\n")
    body = "\n".join(lines)
    return head + body + "\n\\bottomrule\n\\end{tabular}\n", n_seeds


def hypothesis_table(fams: dict):
    out = []
    for name, df in fams.items():
        for _, r in df.iterrows():
            if r["verdict"] == "betimsel":
                continue
            ci = f"[{tr(r['ci_lo'])}; {tr(r['ci_hi'])}]"
            out.append(f"{name} & {r['A']} -- {r['B']} & {frac_tex(r['fraction'])} & "
                       f"{tr(r['diff'], sign=True)} {ci} & {tr(r['A12'], 2)} & "
                       f"{int(r['sig_A_better'])}/{int(r['sig_B_better'])}/{int(r['n_seeds'])} & "
                       f"{r['verdict']} \\\\")
    return ("\\begin{tabular}{llcccc l}\n\\toprule\n"
            "H & Karşılaştırma (A -- B) & Oran & Fark [GA] & $A_{12}$ & Tohum & Karar \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


# ------------------------------------------------------------------ şekiller
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight", "savefig.dpi": 300, "font.family": "DejaVu Sans",
                         "legend.frameon": False})
    return plt


MCOL = {"small_cnn": "#222222", "resnet18": "#1f77b4", "resnet50": "#d62728",
        "efficientnet_b0": "#2ca02c", "vit_s16": "#9467bd"}
LS = {"scratch": "-", "ft": "-", "lp": "--"}
MK = {"scratch": "s", "ft": "o", "lp": "^"}


def fig_efficiency(R: Results, out: Path):
    plt = _plt()
    d = R.df[R.df["aug"] == 1]
    fig, ax = plt.subplots(figsize=(3.45, 2.3))
    for cfg in C.CONFIGS:
        g = d[d["config"] == cfg].groupby("fraction")["mf1"].agg(["mean", "std"]).reindex(C.FRACTIONS)
        x = np.array(C.FRACTIONS) * 100
        ax.plot(x, g["mean"], LS[cfg[1]], marker=MK[cfg[1]], ms=3, lw=1.1, color=MCOL[cfg[0]],
                label=C.DISPLAY[cfg])
        ax.fill_between(x, g["mean"] - g["std"], g["mean"] + g["std"], color=MCOL[cfg[0]], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
    ax.set_xlabel("Etiketli eğitim verisi (%)")
    ax.set_ylabel("Test makro-F1 (%)")
    ax.legend(fontsize=5.8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24),
              handlelength=2.2, columnspacing=0.8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(out / "fig_efficiency.pdf")
    fig.savefig(out / "fig_efficiency.png")
    plt.close(fig)


def fig_gaps(fams: dict, out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharex=True)
    for ax, key, title in [(axes[0], "H1", "FT − sıfırdan CNN"), (axes[1], "H2", "FT − LP")]:
        df = fams[key]
        for m in C.PRETRAINED:
            lab = C.DISPLAY[(m, "ft")].replace(" FT", "")
            r = df[df["A"].str.startswith(lab)].sort_values("fraction")
            if r.empty:
                continue
            x = r["fraction"].values * 100
            ax.errorbar(x * (1 + 0.04 * C.PRETRAINED.index(m)), r["diff"], yerr=[r["diff"] - r["ci_lo"], r["ci_hi"] - r["diff"]],
                        marker="o", ms=3, lw=1, capsize=2, color=MCOL[m], label=lab)
        ax.axhline(0, color="#888", lw=0.7)
        ax.set_xscale("log")
        ax.set_xlim(0.8, 130)
        ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Etiketli eğitim verisi (%)")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Makro-F1 farkı (puan, %95 GA)")
    axes[1].legend(fontsize=6)
    fig.savefig(out / "fig_gaps.pdf")
    fig.savefig(out / "fig_gaps.png")
    plt.close(fig)


def cost_table(R: Results):
    """Koşu başına maliyet: süre (GPU-dk) ve donanımdan bağımsız eğitim hesabı (PFLOP).
    FT/sıfırdan: ≈ 3 × ileri GFLOP × görülen görüntü; LP: 1 × ileri GFLOP × (görüntü × görünüm)."""
    d = R.df[R.df["aug"] == 1].copy()
    lp = d["regime"] == "lp"
    d["minutes"] = (d["train_time_s"] + np.where(lp, d["extract_s_per_img"] * d["images_seen"], 0)) / 60
    d["pflop"] = np.where(lp, 1.0, 3.0) * d["gflops_fwd"] * d["images_seen"] / 1e6
    return d.groupby(["config", "fraction"]).agg(
        minutes=("minutes", "mean"), pflop=("pflop", "mean"), mf1=("mf1", "mean"),
        params=("params_total", "first"), trainable=("params_trainable", "first"),
        gflops=("gflops_fwd", "first")).reset_index()


def fig_cost(ct: pd.DataFrame, out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=False)
    handles = {}
    for ax, f in zip(axes, (0.01, 1.0)):
        g = ct[ct["fraction"] == f]
        for _, r in g.iterrows():
            m, reg = r["config"]
            h = ax.scatter(r["minutes"], r["mf1"], marker=MK[reg], s=30, linewidths=1.2,
                           edgecolors=MCOL[m], facecolors="none" if reg == "lp" else MCOL[m],
                           zorder=3)
            handles[C.DISPLAY[r["config"]]] = h
        # Pareto sınırı
        g2 = g.sort_values("minutes")
        best, px, py = -1, [], []
        for _, r in g2.iterrows():
            if r["mf1"] > best:
                best = r["mf1"]
                px.append(r["minutes"])
                py.append(r["mf1"])
        ax.step(px, py, where="post", color="#999", lw=0.8, ls=":")
        ax.set_xscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
        ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_xlabel("Koşu başına eğitim süresi (GPU-dakika, log)")
        ax.set_title(f"%{f * 100:g} etiket".replace(".", ","), fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Test makro-F1 (%)")
    order = [C.DISPLAY[c] for c in C.CONFIGS if C.DISPLAY[c] in handles]
    fig.legend([handles[k] for k in order], order, loc="lower center", ncol=5, fontsize=6,
               bbox_to_anchor=(0.5, -0.24), handletextpad=0.3, columnspacing=1.0)
    fig.savefig(out / "fig_cost.pdf")
    fig.savefig(out / "fig_cost.png")
    plt.close(fig)


def fig_confusion(R: Results, out: Path):
    """Her oranda en iyi yapılandırma için tohumlar üzerinden toplanmış normalize karışıklık matrisi (%1 ve %100)."""
    plt = _plt()
    from .eda import TR
    d = R.df[R.df["aug"] == 1]
    g = d.groupby(["config", "fraction"])["mf1"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))
    K = C.NUM_CLASSES
    for ax, f in zip(axes, (0.01, 1.0)):
        gf = g[g["fraction"] == f]
        if gf.empty:
            continue
        cfg = gf.loc[gf["mf1"].idxmax(), "config"]
        cm = np.zeros((K, K))
        for s in d[(d["config"] == cfg) & (d["fraction"] == f)]["seed"]:
            p = R.preds(C.run_id(*cfg, f, 1, s))
            cm += np.bincount(R.y * K + p, minlength=K * K).reshape(K, K)
        cm = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i in range(K):
            for j in range(K):
                if cm[i, j] >= 0.5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5,
                            color="white" if cm[i, j] > 60 else "black")
        names = [TR[c].replace("Otsu bitki örtüsü", "Otsu bitki") for c in C.CLASSES]
        ax.set_xticks(range(K), names, rotation=60, ha="right", fontsize=5.5)
        ax.set_yticks(range(K), names, fontsize=5.5)
        ax.set_title(f"{C.DISPLAY[cfg]}, %{f * 100:g} etiket".replace(".", ","), fontsize=7.5)
        ax.set_xlabel("Tahmin")
    axes[0].set_ylabel("Gerçek")
    fig.savefig(out / "fig_confusion.pdf")
    fig.savefig(out / "fig_confusion.png")
    plt.close(fig)


def fig_aug(fam4: pd.DataFrame, out: Path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    for k, cfg in enumerate(C.ABLATION_CONFIGS):
        r = fam4[fam4["A"] == C.DISPLAY[cfg]].sort_values("fraction")
        if r.empty:
            continue
        x = r["fraction"].values * 100 * (1 + 0.05 * k)
        ax.errorbar(x, r["diff"], yerr=[r["diff"] - r["ci_lo"], r["ci_hi"] - r["diff"]], marker=MK[cfg[1]],
                    ms=3, lw=1, capsize=2, color=["#222", "#1f77b4", "#d62728"][k], label=C.DISPLAY[cfg])
    ax.axhline(0, color="#888", lw=0.7)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 130)
    ax.set_xticks([1, 5, 10, 25, 100], ["1", "5", "10", "25", "100"])
    ax.set_xlabel("Etiketli eğitim verisi (%)")
    ax.set_ylabel("Artırmanın kazancı (puan, %95 GA)")
    ax.legend(fontsize=6)
    ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(out / "fig_aug.pdf")
    fig.savefig(out / "fig_aug.png")
    plt.close(fig)


def friedman(R: Results):
    d = R.df[R.df["aug"] == 1]
    piv = d.groupby(["fraction", "config"])["mf1"].mean().unstack()
    piv = piv[[c for c in C.CONFIGS if c in piv.columns]].dropna()
    if len(piv) < 2 or piv.shape[1] < 3:
        return None
    stat, p = stats.friedmanchisquare(*[piv[c].values for c in piv.columns])
    ranks = piv.rank(axis=1, ascending=False).mean()
    cd = nemenyi_cd(piv.shape[1], len(piv))
    return {"chi2": float(stat), "p": float(p), "N_blocks": int(len(piv)), "k": int(piv.shape[1]),
            "CD": cd, "avg_rank": {C.DISPLAY[c]: float(r) for c, r in ranks.sort_values().items()}}


def fig_cd(fr: dict, out: Path):
    plt = _plt()
    items = sorted(fr["avg_rank"].items(), key=lambda t: t[1])
    k = fr["k"]
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.hlines(0.85, 1, k, color="k", lw=0.8)
    for t in range(1, k + 1):
        ax.vlines(t, 0.83, 0.87, color="k", lw=0.8)
        ax.text(t, 0.9, str(t), ha="center", fontsize=6)
    ax.hlines(0.97, 1, 1 + fr["CD"], color="#d62728", lw=1.5)
    ax.text(1 + fr["CD"] / 2, 0.99, f"CD = {fr['CD']:.2f}".replace(".", ","), ha="center", fontsize=6,
            color="#d62728")
    for i, (name, r) in enumerate(items):
        y = 0.75 - i * (0.7 / max(1, len(items) - 1))
        left = i < len(items) / 2
        x_text = 0.6 if left else k + 0.4
        ax.plot([r, r, x_text], [0.85, y, y], color="#555", lw=0.6)
        ax.text(x_text + (-0.05 if left else 0.05), y, f"{name} ({r:.1f})".replace(".", ","),
                ha="right" if left else "left", va="center", fontsize=5.5)
    fig.savefig(out / "fig_cd.pdf")
    fig.savefig(out / "fig_cd.png")
    plt.close(fig)


# ------------------------------------------------------------------ ana
def run(results_dir, bootstrap=True):
    R = Results(results_dir)
    out = Path(results_dir) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    nums = {"n_runs": int(len(R.df)), "seeds": sorted(int(s) for s in set(R.df["seed"])),
            "gpus": sorted(set(R.df["gpu"].astype(str)))}

    tab, n_seeds = main_table(R)
    (out / "tab_main.tex").write_text(tab)
    nums["n_seeds_main"] = n_seeds
    summ = (R.df.groupby(["model", "regime", "aug", "fraction"])[["mf1", "acc"]]
            .agg(["mean", "std", "count"]))
    summ.to_csv(out / "summary.csv")

    fams = {}
    for name, comps in families().items():
        fams[name] = test_family(R, comps)
        fams[name].to_csv(out / f"tests_{name}.csv", index=False)
    (out / "tab_hypotheses.tex").write_text(hypothesis_table(fams))
    # Bildiri için seçilmiş satırlar (tam liste tab_hypotheses.tex ve tests_H*.csv'de)
    keep = {"H1": (0.01, 1.0), "H2": (0.01, 1.0), "H3": (0.01, 1.0), "H4": (0.01,)}
    sel = {k: v[v["fraction"].isin(keep[k])] for k, v in fams.items()}
    (out / "tab_hypotheses_selected.tex").write_text(hypothesis_table(sel))

    fig_efficiency(R, out)
    fig_gaps(fams, out)
    ct = cost_table(R)
    ct.to_csv(out / "cost.csv", index=False)
    fig_cost(ct, out)
    fig_confusion(R, out)
    if len(fams["H4"]):
        fig_aug(fams["H4"], out)
    fr = friedman(R)
    if fr:
        fig_cd(fr, out)
        nums["friedman"] = fr

    if bootstrap:
        widths = []
        for _, r in R.df[R.df["aug"] == 1].iterrows():
            lo, hi = bootstrap_macro_f1(R.y, R.preds(r["run_id"]), B=1000)
            widths.append((hi - lo) * PTS)
        nums["bootstrap_ci_width_median_pts"] = float(np.median(widths))
        nums["bootstrap_ci_width_max_pts"] = float(np.max(widths))

    nums["total_gpu_hours"] = float((R.df["train_time_s"] + R.df["eval_time_s"]).sum() / 3600)
    nums["verdicts"] = {k: v["verdict"].value_counts().to_dict() for k, v in fams.items()}
    (out / "numbers.json").write_text(json.dumps(nums, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(nums, indent=1, ensure_ascii=False, default=str))
    return R, fams, ct, fr


if __name__ == "__main__":
    import sys
    run(sys.argv[1] if len(sys.argv) > 1 else "results")
