"""Draw results/speedup.png: uv run --no-project --with matplotlib python plot.py"""

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, GREY, INK = "#2a78d6", "#b4b4ae", "#333333"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c4",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
cells = [c for c in json.loads((HERE / "results/claim_results.json").read_text())["cells"] if c["sparsity"] == 0.75]
fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), dpi=150, sharey=True)

for ax, mode, title in zip(axes, ("prefill", "decode"), ("Prefill: slower, not faster", "Decode: faster, as claimed")):
    rows = sorted((c for c in cells if c["mode"] == mode), key=lambda c: c["N"])
    assert len(rows) == 4
    for i, c in enumerate(rows):
        runs = list(c["measured"].values())
        assert len(runs) == 3
        ours = st.median(runs)
        for x, y, color, label in ((i - .2, c["reported"], GREY, "paper (GH200)"),
                                   (i + .2, ours, BLUE, "ours (H100), median and range of 3 runs")):
            ax.bar(x, y, .37, color=color, label=label if i == 0 else None, zorder=2)
        ax.plot([i + .2] * 2, [min(runs), max(runs)], color=INK, lw=1.2, zorder=4)
        ax.text(i - .2, c["reported"] + .03, f"{c['reported']:.2f}", ha="center", fontsize=8.5)
        ax.text(i + .2, max(runs) + .03, f"{ours:.2f}", ha="center", fontsize=8.5)
    ax.axhline(1, color=INK, lw=1, ls="--", zorder=3)
    ax.set_xticks(range(4), [f"{c['N'] // 1024}K" for c in rows])
    ax.set(xlabel="context length (tokens)", ylim=(0, 2.2), yticks=(0, .5, 1, 1.5, 2))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", color="#e6e6e2", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
axes[0].set_ylabel("speedup over FlashAttention-3 (×)\n75% sparsity, dashed line = same speed")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
fig.tight_layout(rect=(0, .06, 1, 1))
fig.savefig(HERE / "results/speedup.png")
