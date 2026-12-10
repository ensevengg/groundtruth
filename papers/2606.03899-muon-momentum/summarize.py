"""Compare our runs with the paper's Table 6 and apply the claim card's falsification criterion.

    python summarize.py                      # reads results/modal/runs/*/log.jsonl
    python summarize.py --runs runs_dev      # any directory of run folders

Writes results/summary.md and results/claim_results.json.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

PAPER = {  # Table 6, p.34: LR, beta, final val loss mean, sample std (3 seeds)
    "pre": dict(name="Pre-polar O(M_t) (standard Muon)", lr=0.020, beta=0.95, loss=2.9696, std=0.0002),
    "post": dict(name="Post-polar (momentum over O(G_t))", lr=0.020, beta=0.95, loss=3.1568, std=0.0058),
    "flat": dict(name="Polar-only O(G_t)", lr=0.035, beta=None, loss=3.2402, std=0.0076),
}
GAP_MARGIN = 0.05  # claim card: falsified if Post-polar is within ~0.05 of Pre-polar (or lower) ...


def load_run(d: Path):
    cfg = json.loads((d / "config.json").read_text())
    evals, steps = {}, {}
    for line in (d / "log.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("event") == "eval":
            evals[r["step"]] = r  # last occurrence wins (resumed runs repeat steps)
        elif "loss" in r:
            steps[r["step"]] = r
    return cfg, evals, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "results" / "modal" / "runs")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    a = ap.parse_args()

    runs = {}
    for d in sorted(p for p in a.runs.iterdir() if (p / "log.jsonl").exists()):
        cfg, evals, steps = load_run(d)
        if cfg["steps"] != a.steps or a.steps not in evals:
            print(f"skip {d.name}: not a finished {a.steps}-step run")
            continue
        runs.setdefault(cfg["pipeline"], []).append(dict(
            run=d.name, seed=cfg["seed"], lr=cfg["lr_muon"], beta=cfg["beta"] if cfg["pipeline"] != "flat" else None,
            param_dtype=cfg["param_dtype"], final=evals[a.steps], curve={s: e["val_loss"] for s, e in sorted(evals.items())},
            hours=sum(s["step_s"] for s in steps.values()) / 3600, tok_per_s=float(np.median([s["tok_per_s"] for s in steps.values()]))))

    def stat(xs):
        xs = np.asarray(xs, float)
        return float(xs.mean()), (float(xs.std(ddof=1)) if len(xs) > 1 else float("nan"))

    rows, measured = [], {}
    for p, ref in PAPER.items():
        rs = runs.get(p, [])
        if not rs:
            continue
        m = {k: stat([r["final"][k] for r in rs]) for k in ("val_loss", "val_loss_batch", "val_loss_galore")}
        measured[p] = dict(seeds=[r["seed"] for r in rs], runs=[r["run"] for r in rs], **{k: v[0] for k, v in m.items()},
                           val_loss_std=m["val_loss"][1], gpu_hours=sum(r["hours"] for r in rs))
        rows.append((p, ref, rs, m))

    lines = ["# Table 6 reproduction: LLaMA-350M on C4, validation loss at step 3000", "",
             "| Pipeline | LR | β | Paper loss | Ours: val loss (true mean) | Ours: GaLore eval formula | Seeds | Δ vs paper (true) |",
             "|---|---|---|---|---|---|---|---|"]
    for p, ref, rs, m in rows:
        vl, sd = m["val_loss"]
        sd_s = f" ± {sd:.4f}" if not math.isnan(sd) else ""
        lines.append(f"| {ref['name']} | {ref['lr']} | {ref['beta'] or '–'} | {ref['loss']:.4f} ± {ref['std']:.4f} | "
                     f"**{vl:.4f}**{sd_s} | {m['val_loss_galore'][0]:.4f} | {len(rs)} | {vl - ref['loss']:+.4f} |")

    verdict, reasons = None, []
    if "pre" in measured and "post" in measured and "flat" in measured:
        pre, post, flat = (measured[k]["val_loss"] for k in ("pre", "post", "flat"))
        gap_post, gap_flat = post - pre, flat - pre
        lines += ["", "## Gaps (the claim)", "",
                  "| Gap | Paper | Ours (true mean) | Ours (GaLore formula) |", "|---|---|---|---|",
                  f"| Post-polar − Pre-polar | {PAPER['post']['loss'] - PAPER['pre']['loss']:+.4f} | {gap_post:+.4f} | "
                  f"{measured['post']['val_loss_galore'] - measured['pre']['val_loss_galore']:+.4f} |",
                  f"| Polar-only − Pre-polar | {PAPER['flat']['loss'] - PAPER['pre']['loss']:+.4f} | {gap_flat:+.4f} | "
                  f"{measured['flat']['val_loss_galore'] - measured['pre']['val_loss_galore']:+.4f} |"]
        falsified = gap_post <= GAP_MARGIN or gap_flat <= GAP_MARGIN
        ordering = pre < post < flat
        reasons.append(f"Post-polar − Pre-polar = {gap_post:+.4f} (criterion: falsified if ≤ {GAP_MARGIN})")
        reasons.append(f"Polar-only − Pre-polar = {gap_flat:+.4f} (criterion: falsified if Polar-only matches Pre-polar)")
        reasons.append(f"ordering Pre < Post < Polar-only: {ordering}")
        verdict = "falsified" if falsified else "verified"
        lines += ["", f"**Criterion check:** {'; '.join(reasons)} → **{verdict}** (by the claim card's criterion)."]

    lines += ["", "## Validation loss curves (true mean)", "", "| Run | " + " | ".join(
        str(s) for s in sorted({s for _, _, rs, _ in rows for r in rs for s in r["curve"]})) + " |"]
    all_steps = sorted({s for _, _, rs, _ in rows for r in rs for s in r["curve"]})
    lines.append("|---|" + "---|" * len(all_steps))
    for _, _, rs, _ in rows:
        for r in rs:
            lines.append(f"| {r['run']} | " + " | ".join(f"{r['curve'].get(s, float('nan')):.4f}" for s in all_steps) + " |")
    lines += ["", "## Compute", "", "| Run | GPU hours (train steps) | median tokens/s | param dtype |", "|---|---|---|---|"]
    for _, _, rs, _ in rows:
        for r in rs:
            lines.append(f"| {r['run']} | {r['hours']:.2f} | {r['tok_per_s']:.0f} | {r['param_dtype']} |")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")
    claim = dict(arxiv_id="2606.03899", claim_source="Table 6, page 34", metric="C4 validation loss at step 3000",
                 reported={k: dict(loss=v["loss"], std=v["std"], lr=v["lr"], beta=v["beta"]) for k, v in PAPER.items()},
                 measured=measured, criterion=f"falsified if Post-polar within {GAP_MARGIN} of Pre-polar or Polar-only matches Pre-polar",
                 verdict_by_criterion=verdict, reasons=reasons)
    (a.out / "claim_results.json").write_text(json.dumps(claim, indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
