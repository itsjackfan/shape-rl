from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("outputs/poster_figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def bars(ax, labels, means, lows, highs, colors):
    err = [[m - l for m, l in zip(means, lows)], [h - m for m, h in zip(means, highs)]]
    ax.bar(labels, means, yerr=err, capsize=6, color=colors)
    for i, m in enumerate(means):
        ax.text(i + 0.08, max(m, 0) + 0.15, f"{m:+.2f}", ha="left", va="bottom")


# 1. Sampled credit sees signal that GRPO's outcome reward misses (SIGNED_CREDIT_RESULTS.md, 323 equal-grade pairs).
fig, ax = plt.subplots(figsize=(7, 5))
bars(
    ax,
    ["8 sampled\ncontinuations", "1 continuation\n+ group prior", "Learned hidden\nreader"],
    [5.66, 2.29, -0.09],
    [3.63, 1.24, -1.80],
    [7.62, 3.45, 1.68],
    ["#2a6f97", "#61a5c2", "#adb5bd"],
)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Success gain over random choice (pp)")
ax.set_title("Choosing between equal-reward sibling steps\n(GRPO gives both the same advantage)")
fig.tight_layout()
fig.savefig(OUT / "1_sampled_credit_upper_bound.png", dpi=300)

# 2. Paragraph attribution at scale (spr / ssl-diag delta labels, 64 answers per stopping point).
fig, ax = plt.subplots(figsize=(7, 5))
shares = [8, 66, 26]
ax.bar(["Hurts\n(Δ < −0.05)", "Neutral\n(|Δ| ≤ 0.05)", "Helps\n(Δ > 0.05)"], shares, color=["#c1121f", "#adb5bd", "#2a9d8f"])
for i, s in enumerate(shares):
    ax.text(i, s + 1, f"{s}%", ha="center")
ax.set_ylabel("Share of paragraphs (%)")
ax.set_title("Paragraph credit Δ = P(correct after) − P(correct before)\n147,886 paragraphs, 2,476 GSM8K + MATH problems")
fig.tight_layout()
fig.savefig(OUT / "2_paragraph_attribution.png", dpi=300)

# 3. Sparse sampling keeps most of the dense gain at ~10x lower cost (inclusive timing, 32 paths; 512 splits).
fig, ax = plt.subplots(figsize=(7, 5))
ax.errorbar([1.0], [100], fmt="o", ms=10, color="#2a6f97", label="Dense (8 draws at every boundary)")
ax.errorbar([10.40], [57], yerr=[[17], [17]], fmt="s", ms=10, capsize=6, color="#e76f51", label="Sparse (MC8/14)")
ax.annotate("57% of gain\nat 10.4× cheaper", (10.40, 57), xytext=(5.2, 30), arrowprops={"arrowstyle": "->"})
ax.set_xscale("log")
ax.set_xticks([1, 2, 5, 10])
ax.set_xticklabels(["1×", "2×", "5×", "10×"])
ax.set_xlim(0.7, 15)
ax.set_ylim(0, 115)
ax.set_xlabel("Credit computation speedup vs dense (warm, inclusive)")
ax.set_ylabel("Selection gain recovered (% of dense)")
ax.set_title("Sample efficiency of sparse credit")
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "3_sparse_credit_efficiency.png", dpi=300)
