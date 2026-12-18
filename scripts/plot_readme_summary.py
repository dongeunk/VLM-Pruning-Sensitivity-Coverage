"""Draw the README overview from the released aggregate results (requires matplotlib)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "Random", "Sensitivity-only", "Diversity-only Post", "ZOO-Prune Post",
    "Coverage-only Pre", "Ours Pre", "Coverage-only Post", "Ours Post",
]
BUDGETS = ("11.1", "22.2")
HIGHLIGHTED = {"ZOO-Prune Post", "Ours Post"}

with (ROOT / "results/FINAL_PERFORMANCE.csv").open(encoding="utf-8", newline="") as f:
    data = {(r["budget"], r["method"]): 100 * float(r["avg_rel"])
            for r in csv.DictReader(f) if r["evaluation"] == "corrected"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelcolor": "#334155",
    "text.color": "#172b3a",
    "xtick.color": "#526475",
    "ytick.color": "#172b3a",
})
fig, ax = plt.subplots(figsize=(11, 6.3), facecolor="white")
fig.subplots_adjust(left=0.255, right=0.945, bottom=0.13, top=0.81)
fig.text(0.055, 0.942, "Performance after visual token pruning",
         fontsize=18, weight="bold", va="center")
fig.text(0.055, 0.895, "Mean relative performance across POPE-style, GQA and TextVQA",
         fontsize=10.8, color="#526475", va="center")
positions = list(range(len(METHODS)))
for i, y in enumerate(positions):
    if METHODS[i] in HIGHLIGHTED:
        ax.axhspan(y - 0.49, y + 0.49, color="#eef7f5", zorder=0)
for b, color, offset in zip(BUDGETS, ("#8da8c4", "#007f79"), (-0.19, 0.19)):
    values = [data[(b, m)] for m in METHODS]
    bars = ax.barh([y + offset for y in positions], values, height=0.32,
                   color=color, label=f"{b}% tokens retained", zorder=3)
    for method, bar, v in zip(METHODS, bars, values):
        inside = v >= 93
        ax.text(v - 1 if inside else v + 0.8,
                bar.get_y() + bar.get_height() / 2, f"{v:.2f}",
                va="center", ha="right" if inside else "left", fontsize=10,
                color="white" if inside else "#172b3a",
                weight="bold" if method in HIGHLIGHTED else "normal", zorder=4)
ax.set_yticks(positions, METHODS)
for label in ax.get_yticklabels():
    if label.get_text() in HIGHLIGHTED:
        label.set_weight("bold")
ax.set_ylim(len(METHODS) - 0.5, -0.5)
ax.set_xlim(0, 107)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
ax.grid(axis="x", color="#e1e7ed", linewidth=0.8, zorder=1)
ax.axvline(100, color="#526475", linestyle="--", linewidth=1.1, zorder=2)
ax.text(100, -0.61, "Full = 100%", ha="center", va="bottom",
        fontsize=9.5, color="#526475")
ax.set_xlabel("Average relative performance (Full = 100%)", labelpad=9, fontsize=10.5)
ax.tick_params(axis="both", length=0, pad=8)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.legend(loc="upper left", bbox_to_anchor=(0.048, 0.872), ncol=2,
           frameon=False, fontsize=11)
target = ROOT / "figures/overview/average_relative.png"
target.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(target, dpi=180, facecolor="white")
plt.close(fig)
print(target)
