"""Draw results/speedup.png: uv run --no-project --with matplotlib python plot.py"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, GREY, INK = "#2a78d6", "#b4b4ae", "#333333"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c4",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
RUNS = {"H100": "modal-h100-current-20261203-230952", "H200": "modal-h200-current-20261203-231147"}
PAPER = {"H100": {"compile": 1.83, "jax_xla": 2.06}, "H200": {"compile": 1.78, "jax_xla": 1.99}}  # as printed in Table 6
NAMES = {"compile": "torch.compile", "jax_xla": "JAX/XLA"}
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)

ticks = []
for gpu, run in RUNS.items():
    speedups = json.loads((HERE / f"results/{run}/results.json").read_text())["speedups"]
    for base, name in NAMES.items():
        i = len(ticks)
        ticks.append(f"vs {name}\n{gpu}")
        for x, y, color, label in ((i - .18, PAPER[gpu][base], GREY, "paper"), (i + .18, speedups[f"fuselse_vs_{base}"], BLUE, "ours")):
            ax.bar(x, y, .34, color=color, label=label if i == 0 else None, zorder=2)
            ax.text(x, y + .03, f"{y:.2f}", ha="center", fontsize=9)
ax.axhline(1, color=INK, lw=1, ls="--", zorder=3)
ax.set_xticks(range(len(ticks)), ticks)
ax.set(ylim=(0, 2.4), ylabel="FuseLSE speedup (×)\ndashed line = same speed")
ax.set_title("One pass over the data is nearly twice as fast", loc="left", fontweight="bold")
ax.grid(axis="y", color="#e6e6e2", lw=.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
fig.tight_layout()
fig.savefig(HERE / "results/speedup.png")
