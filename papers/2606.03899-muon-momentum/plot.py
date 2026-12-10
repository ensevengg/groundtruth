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
for p, (label, color) in STYLE.items():
    ev = {}
    for line in (RUNS / f"{p}_s0" / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "eval":
            ev[r["step"]] = r["val_loss"]
    s = sorted(ev)
    ax.plot(s, [ev[k] for k in s], "o-", color=color, label=f"{label} (ours: {ev[3000]:.3f})")
    ax.plot([3000], [PAPER[p]], marker="*", ms=13, color=color, ls="none")
ax.plot([], [], "*", color="k", ms=11, ls="none", label="paper, Table 6 (step 3000)")
ax.set_xlabel("training step")
ax.set_ylabel("C4 validation loss (true token mean)")
ax.set_ylim(2.9, 4.4)
ax.set_title("LLaMA-350M on C4: three Muon pipelines, seed 0, H100")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(HERE / "results" / "val_loss_curves.png")
print("wrote results/val_loss_curves.png")
