from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path("outputs/poster_figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 12})
BLUE, TEAL, RED, GREY, ORANGE = "#2a6f97", "#2a9d8f", "#c1121f", "#adb5bd", "#e76f51"


def box(ax, x, y, w, h, text, color, fs=11, tc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=color, ec="black", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)


def arrow(ax, a, b, color="black", ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.3, ls=ls))


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


# Method 1: sampling credit at paragraph boundaries and choosing between equal-reward siblings.
fig, ax = canvas(14, 7)
ax.text(7, 6.6, "Sampled credit: branch continuations at paragraph boundaries", ha="center", fontsize=16, weight="bold")

box(ax, 0.3, 4.4, 1.6, 0.9, "Question", GREY, tc="black")
xs = [2.3, 4.6, 6.9]
for i, x in enumerate(xs):
    box(ax, x, 4.4, 1.9, 0.9, f"Paragraph {i + 1}", BLUE)
    arrow(ax, (x - 0.4, 4.85), (x, 4.85))
box(ax, 9.2, 4.4, 1.6, 0.9, r"\boxed{ans}", GREY, tc="black")
arrow(ax, (8.8, 4.85), (9.2, 4.85))

values = ["0.50", "0.38", "0.75", "0.88"]
for j, x in enumerate([2.1, 4.4, 6.7, 9.0]):
    ax.plot([x, x], [4.2, 5.5], color=ORANGE, lw=2, ls="--")
    for k, dy in enumerate([-0.25, 0.0, 0.25]):
        arrow(ax, (x, 4.2), (x + 0.35 + 0.1 * k, 3.4 + dy), color=ORANGE)
    ax.text(x + 0.2, 2.9, f"K draws\nV = {values[j]}", ha="center", fontsize=10, color=ORANGE)
for i, x in enumerate(xs):
    d = float(values[i + 1]) - float(values[i])
    ax.text(x + 0.95, 5.55, f"Δ = {d:+.2f}", ha="center", fontsize=11, color=RED if d < 0 else TEAL, weight="bold")

ax.text(
    0.3, 1.9,
    "V(p) = fraction of K = 8 sampled continuations from prefix p whose first boxed answer is correct\n"
    "Paragraph credit  Δ = V(prefix + paragraph) − V(prefix)     (GRPO instead gives every token the same outcome advantage)",
    fontsize=11, va="top",
)

box(ax, 0.3, 0.2, 3.2, 0.9, "Equal-reward siblings a, b\n(same parent, same grade)", GREY, fs=10, tc="black")
arrow(ax, (3.5, 0.65), (4.3, 0.65))
box(ax, 4.3, 0.2, 3.6, 0.9, "Rank by sampled V(pa) vs V(pb)\n(dense: every boundary)", ORANGE, fs=10)
arrow(ax, (7.9, 0.65), (8.7, 0.65))
box(ax, 8.7, 0.2, 5.0, 0.9, "Sparse: sample only selected boundaries\n≈10× fewer generated tokens", BLUE, fs=10)
fig.savefig(OUT / "method_1_sampled_credit.png", dpi=300, bbox_inches="tight")

# Method 2: paragraph attribution labels and the credit-predictor architectures.
fig, ax = canvas(14, 9)
ax.text(7, 8.6, "Paragraph attribution and credit predictors", ha="center", fontsize=16, weight="bold")

ax.text(0.3, 8.0, "(a) Labelling a paragraph", fontsize=13, weight="bold")
box(ax, 0.3, 6.6, 2.4, 0.9, "Question +\nreasoning so far", GREY, fs=10, tc="black")
box(ax, 3.0, 6.6, 2.0, 0.9, "Paragraph t", BLUE)
box(ax, 5.3, 6.6, 2.6, 0.9, "Answer cue:\n\"final answer is \\boxed{\"", GREY, fs=10, tc="black")
arrow(ax, (7.9, 7.05), (8.6, 7.05))
box(ax, 8.6, 6.6, 2.4, 0.9, "64 sampled answers\n→ P(correct)", ORANGE, fs=10)
arrow(ax, (11.0, 7.05), (11.6, 7.05))
box(ax, 11.6, 6.6, 2.1, 0.9, "Δ_t =\nP_after − P_before", TEAL, fs=10)
for x in [2.7, 5.0]:
    ax.text(x + 0.15, 7.05, "+", ha="center", va="center", fontsize=16)
ax.text(0.3, 6.1, "Cue appended before and after each paragraph; labels: hurt Δ ≤ −0.25 · neutral |Δ| ≤ 0.05 · help Δ ≥ 0.25 (regression keeps all Δ)", fontsize=10)

ax.text(0.3, 5.4, "(b) Predictors on frozen Qwen3.5-4B last-layer states", fontsize=13, weight="bold")
box(ax, 0.3, 1.1, 2.0, 3.7, "Boundary states\n\nh_before\nh_after\nh_after − h_before", GREY, fs=10, tc="black")
rows = [
    ("Contrastive", "InfoNCE projection\n(same class = positive)", "Linear readout\nhurt / neutral / help", BLUE),
    ("SPR", "BYOL predictor of next\nparagraph's latent state", "Ridge readout\nor class head", TEAL),
    ("Delta SPR / LoRA reader", "Cue-state LoRA encoder\n(ssl-diag)", "Huber / MSE\nregression on Δ", ORANGE),
]
for i, (name, enc, head, c) in enumerate(rows):
    y = 3.9 - 1.4 * i
    ax.text(2.9, y + 1.0, name, fontsize=11, weight="bold")
    box(ax, 2.9, y, 3.6, 0.9, enc, c, fs=10)
    box(ax, 7.1, y, 3.0, 0.9, head, c, fs=10)
    arrow(ax, (2.3, y + 0.45), (2.9, y + 0.45))
    arrow(ax, (6.5, y + 0.45), (7.1, y + 0.45))
    arrow(ax, (10.1, y + 0.45), (10.7, 2.95))
box(ax, 10.7, 2.5, 3.0, 0.9, "Predicted Δ̂_t\n→ weight GRPO advantage", RED, fs=10)
ax.text(10.7, 1.9, "sign-aware weight:\nmax(0, 1 + sign(A)·Δ̂_t)", fontsize=10, va="top")
ax.text(0.3, 0.4, "Split by prompt; baselines: position + prior P(correct) ridge, raw-state ridge.", fontsize=10)
fig.savefig(OUT / "method_2_attribution_and_predictors.png", dpi=300, bbox_inches="tight")
