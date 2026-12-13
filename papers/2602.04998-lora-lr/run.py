"""Train and evaluate one Table 7 cell with the authors' own scripts (run-lora/scripts/{train,test}.sh).

    uv run python run.py --method PiSSA --lr 2.0000e-4 --seed 1
    uv run python run.py --method LoRA --lr 2.0000e-4 --seed 1 --task metamath:640 --per-bs 4 --out results/laptop_dev

This is the body of the loop in the authors' scripts/qwen/math.sh, with one GPU instead of four.
The global batch stays 64: the HF Trainer averages the loss over all tokens in the 64 examples
however they are split across GPUs and accumulation steps.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ABBR = "qwen-3-0.6b"


def sh(cmd, cwd, env, log):
    print("$", " ".join(cmd), flush=True)
    log.write("$ " + " ".join(cmd) + "\n")
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace")
    for line in p.stdout:
        sys.stdout.write(line)
        log.write(line)
        log.flush()
    if p.wait() != 0:
        raise SystemExit(f"{cmd[1]} exited {p.returncode}")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["LoRA", "PiSSA", "MiLoRA", "InitAB", "DoRA"])
    ap.add_argument("--lr", required=True, help="as in the authors' grid, e.g. 2.0000e-4")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--per-bs", type=int, default=64, help="micro-batch; memory only, not the result")
    ap.add_argument("--task", default="metamath", help="metamath = first 100k examples; metamath:N for a short run")
    ap.add_argument("--eval-bs", type=int, default=800)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--upstream", default=str(HERE / "third_party/lr-matters-lora/run-lora"))
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--work", default=str(HERE / "work"), help="scratch: residual models, adapters")
    ap.add_argument("--out", default=str(HERE / "results/runs"))
    a = ap.parse_args()

    assert a.bs % a.per_bs == 0
    name = f"{a.method}-lr{a.lr}-s{a.seed}"
    out = Path(a.out).resolve() / name
    if (out / "perf.json").exists():
        print(f"{name}: already done, skipping")
        return
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work).resolve()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = work / "output" / name
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    # the upstream scripts call bare `python`, `python3` and `deepspeed`
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}", WANDB_MODE="disabled",
               TOKENIZERS_PARALLELISM="false")
    model, data = f"{a.data}/qwen3-0.6b-base", f"{a.data}/pissa-dataset"
    common = ["--model", model, "--model_abbr", ABBR, "--task", a.task, "--peft", a.method, "--rank", str(a.rank),
              "--gpus", "0", "--output_home", str(work), "--output_path", str(run_dir), "--timestamp", stamp]

    info = vars(a) | {"started": stamp}
    with open(out / "stdout.log", "w") as log:
        info["train_seconds"] = sh(
            ["bash", "scripts/train.sh", *common, "--data", data, "--lr", a.lr, "--bs", str(a.bs),
             "--per_bs", str(a.per_bs), "--trial_id", str(a.seed), "--model_max_length", "512"],
            a.upstream, env, log)
        assert (run_dir / "completed").exists(), "training did not finish"
        shutil.copy(run_dir / "train_loss.json", out)
        if not a.skip_eval:
            info["eval_seconds"] = sh(
                ["bash", "scripts/test.sh", *common, "--data_path", data, "--bs", str(a.eval_bs),
                 "--temp_path", str(work / "output" / f"merged-{name}")],
                a.upstream, env, log)
            shutil.copy(next(run_dir.glob("*_response.jsonl")), out / "responses.jsonl")
            perf = json.loads((run_dir / "perf.json").read_text())
            info["perf"] = perf
            info["accuracy"] = round((perf["gsm8k"] + perf["math"]) / 2 * 100, 4)  # as in exp_record/summary.py
    (out / "run.json").write_text(json.dumps(info, indent=2))
    if not a.skip_eval:
        shutil.copy(run_dir / "perf.json", out)  # last: marks the run as done
    shutil.rmtree(run_dir)
    shutil.rmtree(work / "output" / f"InitAB-{ABBR}-r{a.rank}-{stamp}", ignore_errors=True)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
