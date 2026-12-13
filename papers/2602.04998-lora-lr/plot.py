"""Draw results/lr_matters.png, and its left panel alone as results/lr_sweep.png: uv run --no-project --with matplotlib python plot.py"""

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
LR = [2e-6, 3.5566e-6, 6.3246e-6, 1.1247e-5, 2e-5, 3.5566e-5, 6.3246e-5, 1.1247e-4, 2e-4, 3.5566e-4, 6.3246e-4, 1.1247e-3, 2e-3]
SWEEP = {  # the paper's Table 7, mean of 3 seeds
    "DoRA": [36.84, 38.19, 39.29, 44.72, 48.09, 49.01, 49.25, 49.45, 49.33, 49.32, 46.92, 40.24, 10.14],
    "InitAB": [33.40, 35.81, 41.20, 47.27, 49.27, 49.02, 48.81, 49.29, 48.51, 47.37, 44.81, 39.41, .93],
    "MiLoRA": [33.62, 38.35, 43.37, 48.30, 49.08, 48.74, 49.17, 49.08, 48.22, 46.57, 43.91, 38.70, 9.48],
    "LoRA": [21.48, 24.52, 31.94, 43.07, 48.37, 48.81, 49.27, 49.46, 49.60, 48.95, 47.08, 40.76, 1.27],
    "PiSSA": [38.13, 44.51, 48.11, 48.77, 49.43, 49.09, 48.44, 47.10, 43.84, 39.66, 34.37, 27.18, 17.35],
}
BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#b4b4ae", "#333333"
COLOR = {"LoRA": BLUE, "PiSSA": ORANGE}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c8c8c4",
                     "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

def draw_sweep(a):
    for m, y in SWEEP.items():
        a.plot(LR, y, color=COLOR.get(m, GREY), lw=2 if m in COLOR else 1.3, zorder=3 if m in COLOR else 2,
               label=f"{m}, paper" if m in COLOR else ("DoRA, Init[AB], MiLoRA, paper" if m == "DoRA" else None))
    for i, (k, v) in enumerate(json.loads((HERE / "results/claim_results.json").read_text())["measured"].items()):
        m, lr = k.split("@")
        a.plot(float(lr), v["accuracy"], "o", ms=9, color=COLOR.get(m, "#77776f"), mec="white", mew=1.5, zorder=5)
    a.plot([], [], "o", ms=8, color="#77776f", label="our runs (one seed), same colours")
    a.set(xscale="log", xlim=(1e-5, 8e-4), ylim=(34, 52), xlabel="learning rate (log scale)",
          ylabel="accuracy, mean of GSM8K and MATH (%)")
    a.set_title("Same peak height, different learning rate", loc="left", fontweight="bold")
    a.legend(frameon=False, loc="lower left", fontsize=9)
    a.grid(axis="y", color="#e6e6e2", lw=.8)
    a.set_axisbelow(True)


fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150, gridspec_kw={"width_ratios": [1.25, 1]})
draw_sweep(a)

W = 25
for name, color, style, label in (("PiSSA-lr2.0000e-4", ORANGE, "-", "PiSSA at 2e-4, scores 43.90"),
                                  ("PiSSA-lr2.0000e-5", ORANGE, ":", "PiSSA at 2e-5, scores 49.05"),
                                  ("LoRA-lr2.0000e-4", BLUE, "-", "LoRA at 2e-4, scores 49.97")):
    x = [r["loss"] for r in json.loads((HERE / f"results/modal/runs/{name}-s1/train_loss.json").read_text()) if "loss" in r]
    b.plot([i + W / 2 for i in range(0, len(x) - W, W)], [st.mean(x[i:i + W]) for i in range(0, len(x) - W, W)],
           color=color, ls=style, lw=2, label=label)
b.set(ylim=(.14, .34), xlabel="training step (each point averages 25 steps)", ylabel="training loss")
b.set_title("PiSSA at LoRA's rate jumps early on (our runs)", loc="left", fontweight="bold")
b.legend(frameon=False, fontsize=9)
b.grid(axis="y", color="#e6e6e2", lw=.8)
b.set_axisbelow(True)
fig.tight_layout()
fig.savefig(HERE / "results/lr_matters.png")

fig, a = plt.subplots(figsize=(8, 4.6), dpi=150)
draw_sweep(a)
fig.tight_layout()
fig.savefig(HERE / "results/lr_sweep.png")
