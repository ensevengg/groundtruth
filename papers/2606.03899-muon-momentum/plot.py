"""Plot validation-loss curves of the three pipelines with the paper's Table 6 endpoints."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "modal" / "runs"
PAPER = {"pre": 2.9696, "post": 3.1568, "flat": 3.2402}
STYLE = {"pre": ("average, then orthogonalize (standard Muon)", "#2a78d6"),
         "post": ("orthogonalize, then average", "#eb6834"),
         "flat": ("orthogonalize only, no momentum", "#77776f")}
INK = "#333333"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c4",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
def evals(run):
    ev = {}
    for line in (RUNS / run / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "eval":
            ev[r["step"]] = r["val_loss"]
    return ev


for p, (label, color) in STYLE.items():
    seeds = sorted(d.name for d in RUNS.glob(f"{p}_s*") if 3000 in evals(d.name))
    runs = [evals(r) for r in seeds]
    s = sorted(set.intersection(*(set(e) for e in runs)))
    for e in runs:
        ax.plot(s, [e[k] for k in s], "-", color=color, alpha=0.3, lw=1)
    mean = [sum(e[k] for e in runs) / len(runs) for k in s]
    ax.plot(s, mean, "o-", color=color, lw=2, label=f"{label}: {mean[-1]:.3f}")
    ax.plot([3000], [PAPER[p]], marker="*", ms=13, color=color, ls="none")
ax.plot([], [], "*", color=INK, ms=11, ls="none", label="paper's final values, same colours")
ax.set_xlabel("training step")
ax.set_ylabel("validation loss on C4 (lower is better)")
ax.set_ylim(2.9, 4.4)
ax.set_title("Standard Muon stays lowest throughout", loc="left", fontweight="bold")
ax.grid(axis="y", color="#e6e6e2", lw=.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, title="our runs, mean of 3 seeds: final loss", title_fontsize=9, alignment="left")
fig.tight_layout()
fig.savefig(HERE / "results" / "val_loss_curves.png")
print("wrote results/val_loss_curves.png")
