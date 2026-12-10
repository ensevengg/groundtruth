"""Run the Table 6 reproduction on Modal (H100). Data and runs live in the Volume `muon-repro`.

    uv run --group cloud modal run modal_app.py --task data                      # CPU: tokenize C4 into the volume
    uv run --group cloud modal run modal_app.py --task tests                     # equivalence tests on H100
    uv run --group cloud modal run modal_app.py --task smoke --run pre_smoke --args "--pipeline pre --lr-muon 0.02 --max-steps-this-run 30 --eval-max-batches 2"
    uv run --group cloud modal run --detach modal_app.py --task train --run pre_s0  --args "--pipeline pre  --lr-muon 0.020 --beta 0.95 --seed 0"
    uv run --group cloud modal run --detach modal_app.py --task train --run post_s0 --args "--pipeline post --lr-muon 0.020 --beta 0.95 --seed 0"
    uv run --group cloud modal run --detach modal_app.py --task train --run flat_s0 --args "--pipeline flat --lr-muon 0.035 --seed 0"
    uv run --group cloud modal run modal_app.py --task fetch                     # pull every run's logs into results/

Long runs: `modal run --detach` got stopped when the local client died, so the real runs use
`modal deploy modal_app.py` + `python spawn.py RUN "ARGS"` (see spawn.py).

The paper trained on 8x L40S with DDP; the claim is about validation loss, not speed, so one H100
running the same objective (see train.py: loss weights emulate the 8-rank average) is a fair stand-in.
Training resumes from the last checkpoint in the volume if the container is preempted.
"""

import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE = "/root/repro"
VOL = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(HERE / "requirements-modal.txt"),
                                   extra_index_url="https://download.pytorch.org/whl/cu130")
    .env({"HF_HOME": "/root/hf", "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_XET": "1",
          "TORCHINDUCTOR_CACHE_DIR": f"{VOL}/inductor-cache"})
    .add_local_dir(HERE / "tests", f"{REMOTE}/tests", ignore=["__pycache__"])
    .add_local_file(HERE / "data.py", f"{REMOTE}/data.py")
    .add_local_file(HERE / "model.py", f"{REMOTE}/model.py")
    .add_local_file(HERE / "train.py", f"{REMOTE}/train.py")
    .add_local_dir(HERE / "optimizers", f"{REMOTE}/optimizers", ignore=["__pycache__"])
)

app = modal.App("repro-2606-03899-muon-momentum")
vol = modal.Volume.from_name("muon-repro", create_if_missing=True)


def _run(cmd, log_path=None, commit_every=None):
    """Run cmd in REMOTE, tee output to log_path (in the volume), commit the volume periodically."""
    print("$", " ".join(cmd), flush=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(commit_every):
            try:
                vol.commit()
            except Exception as e:  # noqa: BLE001
                print("volume commit failed:", e, flush=True)

    th = threading.Thread(target=committer, daemon=True) if commit_every else None
    if th:
        th.start()
    log = open(log_path, "a") if log_path else None
    p = subprocess.Popen(cmd, cwd=REMOTE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        sys.stdout.write(line)
        if log:
            log.write(line)
            log.flush()
    rc = p.wait()
    stop.set()
    if log:
        log.close()
    vol.commit()
    return rc


@app.function(image=image, volumes={VOL: vol}, cpu=16, memory=65536, timeout=4 * 3600)
def build_data(n_shards: int = 10, n_docs: int = 3000 * 1024):
    Path(f"{VOL}/data").mkdir(parents=True, exist_ok=True)
    Path(f"{VOL}/logs").mkdir(parents=True, exist_ok=True)
    rc = _run([sys.executable, "data.py", "--split", "val", "--out", f"{VOL}/data/val"], f"{VOL}/logs/data_val.log")
    assert rc == 0
    rc = _run([sys.executable, "data.py", "--split", "train", "--out", f"{VOL}/data/train",
               "--shards", str(n_shards), "--n-docs", str(n_docs)], f"{VOL}/logs/data_train.log")
    assert rc == 0


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=30 * 60)
def tests():
    subprocess.run(["nvidia-smi"])
    return _run([sys.executable, "-m", "pytest", "tests", "-v"])


@app.function(image=image, volumes={VOL: vol}, gpu="H100", timeout=24 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def train(run: str, args: list[str]):
    out = Path(f"{VOL}/runs/{run}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "nvidia-smi.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (out / "pip-freeze.txt").write_text(subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                                       capture_output=True, text=True).stdout)
    cmd = [sys.executable, "train.py", "--train-dir", f"{VOL}/data/train", "--val-dir", f"{VOL}/data/val",
           "--out", str(out), *args]
    rc = _run(cmd, out / "stdout.log", commit_every=300)
    if rc != 0:
        raise RuntimeError(f"train.py exited {rc}")


@app.function(image=image, volumes={VOL: vol}, timeout=600)
def collect() -> dict:
    vol.reload()
    files = {}
    root = Path(VOL)
    for pat in ("runs/*/*.json", "runs/*/*.jsonl", "runs/*/*.log", "runs/*/*.txt", "logs/*.log", "data/*/meta.json"):
        for f in root.glob(pat):
            files[str(f.relative_to(root))] = f.read_text()
    return files


@app.local_entrypoint()
def main(task: str = "fetch", run: str = "", args: str = ""):
    if task == "data":
        build_data.remote()
    elif task == "tests":
        tests.remote()
    elif task in ("smoke", "train"):
        assert run, "--run NAME required"
        train.remote(run, shlex.split(args))
    if task in ("data", "smoke", "train", "fetch"):
        dest = HERE / "results" / "modal"
        for name, text in collect.remote().items():
            p = dest / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        print(f"fetched into {dest}")
