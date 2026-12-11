"""Plot validation-loss curves of the three pipelines with the paper's Table 6 endpoints."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results" / "modal" / "runs"
PAPER = {"pre": 2.9696, "post": 3.1568, "flat": 3.2402}
STYLE = {"pre": ("Pre-polar O(M_t), standard Muon", "#2a6fdb"),
         "post": ("Post-polar, momentum over O(G_t)", "#e8743b"),
         "flat": ("Polar-only O(G_t), no momentum", "#7a7a7a")}

fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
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
    ax.plot(s, mean, "o-", color=color, label=f"{label} (ours, mean of {len(runs)} seeds: {mean[-1]:.3f})")
    ax.plot([3000], [PAPER[p]], marker="*", ms=13, color=color, ls="none")
ax.plot([], [], "*", color="k", ms=11, ls="none", label="paper, Table 6 (step 3000)")
ax.set_xlabel("training step")
ax.set_ylabel("C4 validation loss (true token mean)")
ax.set_ylim(2.9, 4.4)
ax.set_title("LLaMA-350M on C4, H100: mean of 3 seeds (faint: each seed)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "results" / "val_loss_curves.png")
print("wrote results/val_loss_curves.png")
