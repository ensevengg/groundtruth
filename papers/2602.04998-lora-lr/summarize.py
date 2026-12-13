"""Compare the finished cells with the paper's Table 7: python summarize.py [results/modal/runs]"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Table 7 (p. 37): Qwen3-0.6B, rank 128, batch 64. Mean, std over 3 seeds.
PAPER = {
    ("LoRA", "2.0000e-5"): (48.37, 0.19), ("LoRA", "2.0000e-4"): (49.60, 0.18),
    ("PiSSA", "2.0000e-5"): (49.43, 0.19), ("PiSSA", "2.0000e-4"): (43.84, 0.28),
    ("DoRA", "1.1247e-4"): (49.45, 0.25), ("InitAB", "1.1247e-4"): (49.29, 0.23),
    ("MiLoRA", "6.3246e-5"): (49.17, 0.38),
}

runs = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results/modal/runs"
cells = defaultdict(list)
for f in sorted(runs.glob("*/run.json")):
    r = json.loads(f.read_text())
    if "perf" in r:
        assert r["task"] == "metamath", f"{f} is not a full run"
        cells[r["method"], r["lr"]].append(r)

lines = ["| Method | LR | GSM8K | MATH | Ours | Paper | Diff | Seeds |", "|---|---|---|---|---|---|---|---|"]
for key, (pm, ps) in PAPER.items():
    rs = cells.get(key, [])
    if not rs:
        lines.append(f"| {key[0]} | {key[1]} | – | – | – | {pm:.2f} ± {ps:.2f} | – | 0 |")
        continue
    acc = [r["accuracy"] for r in rs]
    m, g, h = st.mean(acc), *(st.mean(r["perf"][k] for r in rs) * 100 for k in ("gsm8k", "math"))
    sd = f" ± {st.stdev(acc):.2f}" if len(acc) > 1 else ""
    lines.append(f"| {key[0]} | {key[1]} | {g:.2f} | {h:.2f} | {m:.2f}{sd} | {pm:.2f} ± {ps:.2f} | {m - pm:+.2f} | {len(acc)} |")
print("\n".join(lines))

# the claim card's criterion, applied to the finished cells
BEST = {"LoRA": "2.0000e-4", "DoRA": "1.1247e-4", "InitAB": "1.1247e-4", "PiSSA": "2.0000e-5", "MiLoRA": "6.3246e-5"}
if all(cells.get(k) for k in PAPER):
    acc = {k: st.mean(r["accuracy"] for r in cells[k]) for k in PAPER}
    lora = acc["LoRA", BEST["LoRA"]]
    gaps = {m: round(acc[m, lr] - lora, 2) for m, lr in BEST.items() if m != "LoRA"}
    drop = round(acc["PiSSA", "2.0000e-4"] - acc["PiSSA", "2.0000e-5"], 2)
    result = {
        "arxiv_id": "2602.04998",
        "claim_source": "Table 7, page 37",
        "metric": "mean of GSM8K and MATH accuracy (%), Qwen3-0.6B-Base, rank 128, batch 64, 100k MetaMathQA examples",
        "criterion": "refuted if a tuned variant differs from LoRA's peak by clearly more than about 1 point, "
                     "or if PiSSA at 2e-4 is within seed noise of its own peak",
        "reported": {f"{m}@{lr}": {"accuracy": a, "std": s, "seeds": 3} for (m, lr), (a, s) in PAPER.items()},
        "measured": {f"{m}@{lr}": {"accuracy": round(acc[m, lr], 2), "seeds": len(cells[m, lr]),
                                   "gsm8k": round(100 * st.mean(r["perf"]["gsm8k"] for r in cells[m, lr]), 2),
                                   "math": round(100 * st.mean(r["perf"]["math"] for r in cells[m, lr]), 2)}
                     for m, lr in PAPER},
        "gap_to_lora_at_best_lr": gaps,
        "pissa_2e-4_minus_2e-5": drop,
        "verdict_by_criterion": "verified" if max(map(abs, gaps.values())) <= 1 and drop < -1 else "check by hand",
    }
    (HERE / "results/claim_results.json").write_text(json.dumps(result, indent=2) + "\n")
    (HERE / "results/summary.md").write_text("\n".join(lines) + "\n")
    print(gaps, drop, result["verdict_by_criterion"])
