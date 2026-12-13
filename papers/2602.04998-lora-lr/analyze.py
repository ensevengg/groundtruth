"""Look inside the raw answers: paired bootstrap vs LoRA, how answers fail, and training loss. CPU only.

    .venv/bin/python analyze.py        # writes results/analysis.json
"""

import ast
import json
import random
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "results/modal/runs"
SCORER = HERE / "third_party/lr-matters-lora/run-lora/utils/test_acc.py"
BEST = {"LoRA": "2.0000e-4", "DoRA": "1.1247e-4", "InitAB": "1.1247e-4", "PiSSA": "2.0000e-5", "MiLoRA": "6.3246e-5"}

# the authors' scorer is a script; take only its functions and imports
tree = ast.parse(SCORER.read_text())
tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
S = {}
exec(compile(tree, str(SCORER), "exec"), S)


def score(d):
    if d["type"] == "gsm8k":
        p = S["extract_answer_number"](d["output"])
        return p is not None and float(p) == float(d["answer"])
    return bool(S["process_math_results"](d["output"], d["answer"]))


ok, fmt, keys, out = {}, {}, None, {"runs": {}, "vs_lora_best": {}, "same_lr": {}}
for d in sorted(RUNS.iterdir()):
    name = d.name.removesuffix("-s1")
    rows = [json.loads(x) for x in open(d / "responses.jsonl")]
    k = [(r["type"], r["query"]) for r in rows]
    assert keys in (None, k), "questions are not in the same order"
    keys = k
    ok[name] = {t: [score(r) for r in rows if r["type"] == t] for t in ("gsm8k", "math")}
    perf = json.loads((d / "perf.json").read_text())
    for t in perf:
        assert abs(sum(ok[name][t]) / len(ok[name][t]) - perf[t]) < 1e-4, (name, t)
    tag = {t: [("The answer is: " in r["output"]) for r in rows if r["type"] == t] for t in ok[name]}
    loss = json.loads((d / "train_loss.json").read_text())
    loss = [x for x in loss if "loss" in x]
    out["runs"][name] = {
        "gsm8k": perf["gsm8k"] * 100, "math": perf["math"] * 100,
        "answer_line_pct": {t: 100 * sum(v) / len(v) for t, v in tag.items()},
        "accuracy_when_answered_pct": {t: 100 * sum(ok[name][t]) / max(1, sum(tag[t])) for t in tag},
        "first_grad_norm": loss[0]["grad_norm"], "max_grad_norm": max(x["grad_norm"] for x in loss),
        "loss_last_100": st.mean(x["loss"] for x in loss[-100:]), "loss_max_after_20": max(x["loss"] for x in loss[20:]),
        "loss_curve_50step": [round(st.mean(x["loss"] for x in loss[i:i + 50]), 4) for i in range(0, len(loss) - 12, 50)],
    }


def paired(a, b, n=4000, seed=0):
    """a minus b in points on the GSM8K/MATH average, with a 95% interval from resampling questions."""
    rng = random.Random(seed)
    diff = {t: [int(x) - int(y) for x, y in zip(ok[a][t], ok[b][t])] for t in ("gsm8k", "math")}
    point = 50 * sum(sum(v) / len(v) for v in diff.values())
    boots = sorted(50 * sum(sum(rng.choices(v, k=len(v))) / len(v) for v in diff.values()) for _ in range(n))
    return {"diff": round(point, 2), "ci95": [round(boots[int(n * .025)], 2), round(boots[int(n * .975)], 2)]}


ref = f"LoRA-lr{BEST['LoRA']}"
for m, lr in BEST.items():
    if m != "LoRA":
        out["vs_lora_best"][m] = paired(f"{m}-lr{lr}", ref)
for lr in ("2.0000e-5", "2.0000e-4"):
    out["same_lr"][lr] = paired(f"PiSSA-lr{lr}", f"LoRA-lr{lr}")
out["pissa_2e-4_vs_own_best"] = paired("PiSSA-lr2.0000e-4", "PiSSA-lr2.0000e-5")
(HERE / "results/analysis.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
for n, r in out["runs"].items():
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "loss_curve_50step"})

a, b = ok["LoRA-lr2.0000e-4"]["math"], ok["PiSSA-lr2.0000e-4"]["math"]
print("MATH: LoRA right and PiSSA@2e-4 wrong", sum(x and not y for x, y in zip(a, b)), "| reverse", sum(y and not x for x, y in zip(a, b)))
