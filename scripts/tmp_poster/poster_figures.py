import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path("outputs/poster")
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
font_manager.fontManager.addfont(str(ROOT / "fonts/GoogleSans.ttf"))
STATS = json.load(open(ROOT / "chunk_stats.json"))
MARK = json.load(open(ROOT / "marker_stats.json"))
POS = json.load(open(ROOT / "pos_stats.json"))

INK, ACCENT, MUTED, LIGHT = "#1E293B", "#A51C30", "#94A3B8", "#E2E8F0"
W, M, WIDE = 6.4, 4.25, 9.0
plt.rcParams.update({
    "font.family": "Google Sans",
    "font.size": 16,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", transparent=True)
    plt.close(fig)


def canvas(w, h, width=W):
    fig, ax = plt.subplots(figsize=(width, width * h / w))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill="white", edge=MUTED, color=INK, size=14):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fill, ec=edge, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=size)


def arrow(ax, a, b, color=MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.2, shrinkA=0, shrinkB=0))


def clean(ax, keep_x=True):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if not keep_x:
        ax.spines["bottom"].set_visible(False)


def hbars(ax, labels, values, lows=None, highs=None, colors=None, fmt="{:+.2f}"):
    ys = list(range(len(labels)))[::-1]
    ax.barh(ys, values, height=0.55, color=colors)
    if lows:
        ax.errorbar(values, ys, xerr=[[v - l for v, l in zip(values, lows)], [h - v for v, h in zip(values, highs)]],
                    fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for y, v, h in zip(ys, values, highs or values):
        ax.text(max(h, v, 0) + 0.03 * ax.get_xlim()[1], y, fmt.format(v), va="center")
    ax.set_yticks(ys, labels)
    clean(ax)
    ax.axvline(0, color=INK, lw=0.8)


# Background: GRPO gives one advantage to the whole rollout; chunk credit varies per chunk.
fig, ax = canvas(12, 2.6)
for row, (name, vals) in enumerate([("GRPO", [0.6] * 5), ("chunk credit", [0.3, -0.5, 0.9, 0.0, 0.6])]):
    y = 1.5 - 1.3 * row
    ax.text(0, y + 0.45, name, va="center", fontsize=16)
    for i, v in enumerate(vals):
        c = ACCENT if v > 0.05 else INK if v < -0.05 else LIGHT
        ax.add_patch(FancyBboxPatch((3.5 + 1.7 * i, y), 1.5, 0.9, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc=c, ec="none", alpha=0.35 + 0.65 * abs(v) if c != LIGHT else 1))
        ax.text(4.25 + 1.7 * i, y + 0.45, f"{v:+.1f}", ha="center", va="center", fontsize=15,
                color="white" if abs(v) > 0.4 else INK)
save(fig, "bg_credit")

# Method: chunking ablation.
fig, ax = plt.subplots(figsize=(M, 1.6))
names = ["lines", "high attention", "paragraphs"]
for y, n in enumerate(names):
    s_ = STATS[n]
    left = 0
    for k, c in [("hurt", INK), ("neutral", LIGHT), ("help", ACCENT)]:
        ax.barh(y, 100 * s_[k], left=left, height=0.55, color=c)
        left += 100 * s_[k]
ax.set_yticks(range(3), [f"{n.replace('high ', '')} · {STATS[n]['chunks'] / STATS[n]['traces']:.0f}" for n in names])
ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100], ["0", "50", "100%"])
clean(ax)
for x, k, c in [(6, "hurt", INK), (50, "neutral", MUTED), (92, "help", ACCENT)]:
    ax.text(x, 2.5, k, ha="center", color=c, fontsize=15)
save(fig, "method_chunking")

# Method: dataset delta distribution (paragraphs, 64 samples).
s = STATS["paragraphs (64 samples)"]
edges = np.linspace(-1, 1, 41)
mids = (edges[:-1] + edges[1:]) / 2
colors = [INK if m < -0.05 else ACCENT if m > 0.05 else MUTED for m in mids]
fig, ax = plt.subplots(figsize=(M, 1.85))
ax.bar(mids, s["hist"], width=0.045, color=colors)
ax.set_yscale("log")
ax.set_yticks([])
ax.minorticks_off()
clean(ax)
ax.set_xlabel("Δ per paragraph")
for x, k, c in [(-0.65, "hurt", INK), (0, "neutral", MUTED), (0.65, "help", ACCENT)]:
    ax.text(x, max(s["hist"]) * 1.5, f"{k}\n{100 * s[k]:.0f}%", ha="center", color=c, fontsize=15)
save(fig, "method_delta")

# Result: GRPO with chunk credit.
fig, ax = plt.subplots(figsize=(W, 1.3))
ax.set_xlim(0, 8.5)
hbars(ax, ["GRPO", "+ chunk credit"], [4.29, 4.96], colors=[LIGHT, ACCENT])
ax.set_xlabel("accuracy gain over base model (pts)")
ax.text(7.2, 0, "1.15×", va="center", fontsize=22, color=ACCENT)
save(fig, "result_grpo")

# Next steps: credit at ~10x fewer rollouts.
fig, ax = plt.subplots(figsize=(W, 1.05))
ax.set_xlim(0, 125)
hbars(ax, ["all · 1×", "selected · 10.4×"], [100, 57], [100, 40], [100, 74],
      [INK, ACCENT], fmt="{:.0f}%")
ax.set_xticks([0, 50, 100], ["0", "50", "100% of credit gain"])
save(fig, "result_efficiency")

# Next steps: probe accuracy falls with response length.
fig, ax = plt.subplots(figsize=(W, 2.0))
ax.set_xlim(0, 0.5)
hbars(ax, ["≤ 512 tokens", "≤ 2,048 tokens", "> 2,048 tokens"], [0.39, 0.32, 0.14], colors=[ACCENT, MUTED, LIGHT], fmt="{:.2f}")
ax.set_xlabel("probe Spearman ρ with true Δ")
save(fig, "result_length")


# (a) Upper bound: resampled chunk credit, and gradient quality of step credit.
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(WIDE, 2.3), gridspec_kw={"wspace": 0.9})
ax1.set_xlim(0, 9)
hbars(ax1, ["GRPO", "1 rollout", "8 rollouts"], [0.0, 2.29, 5.66], [0.0, 1.24, 3.63], [0.0, 3.45, 7.62],
      [LIGHT, MUTED, ACCENT])
ax1.set_xlabel("gain picking the better chunk (pts)")
ax2.set_xlim(0, 7.5)
hbars(ax2, ["GRPO", "learned reader", "resampled credit"], [1.0, 1.15, 4.61], [1.0, 1.03, 3.36], [1.0, 1.28, 6.21],
      [LIGHT, MUTED, ACCENT], fmt="{:.2f}×")
ax2.set_xlabel("gradient quality (× GRPO)")
save(fig, "method_upper_bound")

# (b) Causal attribution: cue before and after a chunk.
fig, ax = canvas(7, 3.7, M)
box(ax, 0.0, 2.8, 1.6, 0.8, "question", fill=LIGHT, edge=LIGHT, size=13)
box(ax, 1.8, 2.8, 1.8, 0.8, "chunk 1", size=13)
box(ax, 3.9, 2.8, 1.8, 0.8, "chunk 2", edge=ACCENT, color=ACCENT, size=13)
for x, p in [(3.75, "0.25"), (5.85, "0.75")]:
    ax.plot([x, x], [3.7, 1.9], color=ACCENT, lw=1.4)
    box(ax, x - 0.8, 0.9, 1.6, 1.0, f"+ cue\nP = {p}", edge=ACCENT, color=INK, size=13)
ax.text(4.8, 0.2, "Δ(chunk 2) = 0.75 − 0.25 = +0.50", ha="center", color=ACCENT, fontsize=15)
save(fig, "method_cue")

# (b) Cue predictability of the outcome along the rollout, at marker tokens.
fig, ax = plt.subplots(figsize=(M, 3.0))
x = np.array(MARK["bins"])
for name, c, ls in [("all positions", INK, "-"), ("high entropy", ACCENT, "-"), ("high attention", MUTED, "--"), ("normalised attention", MUTED, ":")]:
    y = np.array(MARK[name]["auroc"], dtype=float)
    n = np.array(MARK[name]["n"])
    xs = x[-len(y):]
    keep = n >= 50
    ax.plot(xs[keep], y[keep], color=c, ls=ls, lw=2, marker="o", ms=4, label=name)
ax.axhline(0.5, color=LIGHT, lw=1)
ax.set_xlim(0, 1)
ax.set_ylim(0.45, 0.95)
ax.set_xticks([0, 0.5, 1], ["start", "middle", "end"])
ax.set_ylabel("cue AUROC for outcome")
ax.legend(frameon=False, fontsize=13, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.02), handlelength=1.5, columnspacing=1.0)
save(fig, "method_markers")

# (c) Credit distribution by position along the rollout.
fig, ax = plt.subplots(figsize=(M, 3.0))
x = np.array(POS["bins"])
bottom = np.zeros_like(x)
for k, c in [("hurt", INK), ("neutral", LIGHT), ("help", ACCENT)]:
    v = 100 * np.array(POS[k])
    ax.bar(x, v, bottom=bottom, width=0.17, color=c, label=k)
    bottom += v
ax.set_xticks([0.1, 0.5, 0.9], ["start", "middle", "end"])
ax.set_yticks([0, 50, 100], ["0", "50", "100%"])
clean(ax)
ax.legend(frameon=False, fontsize=13, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "method_delta_pos")

# (c) Classify or regress from hidden states.
fig, ax = canvas(6, 3.2, M)
box(ax, 0.0, 1.1, 2.2, 1.0, "hidden states\nbefore · after", fill=LIGHT, edge=LIGHT, size=13)
box(ax, 2.7, 1.1, 1.2, 1.0, "probe", size=13)
arrow(ax, (2.2, 1.6), (2.7, 1.6))
box(ax, 4.4, 2.1, 1.6, 0.9, "classify\n− · 0 · +", edge=ACCENT, color=ACCENT, size=13)
box(ax, 4.4, 0.2, 1.6, 0.9, "regress\nΔ", edge=ACCENT, color=ACCENT, size=13)
arrow(ax, (3.9, 1.75), (4.4, 2.55))
arrow(ax, (3.9, 1.45), (4.4, 0.65))
save(fig, "method_probes")

# Results: delta-reader ablations (ssl-diag-spr-combo*), validation Spearman with delta at the selected epoch.
RUNS = json.load(open(ROOT / "probe_runs.json"))
fig, ax = plt.subplots(figsize=(W, 1.4))
arch = [("LoRA + linear", "ssl-diag-spr-combo-onceread", "ssl-diag-spr-combo-balanced"),
        ("MLP", "ssl-diag-spr-combo-mlp", "ssl-diag-spr-combo-mlp-balanced"),
        ("MLP + PCA", "ssl-diag-spr-combo-mlp-pca", "ssl-diag-spr-combo-mlp-pca-balanced")]
best = lambda r: max(e["val"]["spearman"] for e in RUNS[r]["epochs"])
xs = np.arange(3)
for off, idx, c, name in [(-0.19, 1, MUTED, "original"), (0.19, 2, ACCENT, "balanced")]:
    vals = [best(a_[idx]) for a_ in arch]
    ax.bar(xs + off, vals, width=0.36, color=c, label=name)
    for x, v in zip(xs + off, vals):
        ax.text(x, v + 0.005, f"{v:.2f}", ha="center", va="bottom", fontsize=14)
ax.axhline(RUNS["ssl-diag-spr-combo-mlp"]["baseline_position_P_before"]["spearman"], color=INK, lw=1, ls="--", label="position + P(correct)")
ax.set_xticks(xs, [a_[0] for a_ in arch])
ax.set_ylim(0.25, 0.43)
ax.set_yticks([0.3, 0.4])
ax.set_ylabel("Spearman")
ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, fontsize=13, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.4, columnspacing=1.0)
save(fig, "result_probe_ablation")

# Next steps: MLP reader overfits (train vs validation Spearman by epoch).
fig, ax = plt.subplots(figsize=(W, 1.35))
for r, c, name in [("ssl-diag-spr-combo-mlp", INK, "MLP"), ("ssl-diag-spr-combo-mlp-balanced", ACCENT, "MLP balanced")]:
    ep = [e["epoch"] for e in RUNS[r]["epochs"]]
    ax.plot(ep, [e["train"]["spearman"] for e in RUNS[r]["epochs"]], color=c, lw=2, label=f"{name} train")
    ax.plot(ep, [e["val"]["spearman"] for e in RUNS[r]["epochs"]], color=c, lw=2, ls="--", label=f"{name} val")
ax.set_ylabel("Spearman")
ax.set_xticks([1, 5, 10], ["epoch 1", "5", "10"])
ax.legend(frameon=False, fontsize=12, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.5)
save(fig, "result_overfit")

# Results: probe-weighted GRPO (spr-grpo-chunkweight) vs plain GRPO, change over base model.
fig, ax = plt.subplots(figsize=(W, 1.4))
bench = ["MATH-500", "GSM8K", "AIME 24", "AIME 25"]
base = np.array([95.75, 93.35, 67.71, 48.75])
plain = np.array([96.45, 93.85, 72.08, 50.83]) - base
chunk = np.array([95.50, 93.95, 69.38, 52.08]) - base
xs = np.arange(4)
ax.bar(xs - 0.19, plain, width=0.36, color=LIGHT, label="GRPO")
ax.bar(xs + 0.19, chunk, width=0.36, color=ACCENT, label="GRPO + probe credit")
for x, a_, b_ in zip(xs, plain, chunk):
    ax.text(x - 0.19, max(a_, 0) + 0.15, f"{a_:+.1f}", ha="center", va="bottom", fontsize=14)
    ax.text(x + 0.19, max(b_, 0) + 0.15, f"{b_:+.1f}", ha="center", va="bottom", fontsize=14)
ax.set_xticks(xs, bench)
ax.axhline(0, color=INK, lw=0.8)
ax.set_ylim(-0.8, 5.6)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_ylabel("pts vs base")
ax.legend(frameon=False, fontsize=14, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
save(fig, "result_chunkgrpo")
