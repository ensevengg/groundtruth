"""Run Table 7 cells on Modal, one GPU per cell. Results land in the Volume `lora-lr-repro`.

    uv run --group cloud modal run modal_app.py --task smoke                    # 10 steps + full eval
    uv run --group cloud modal deploy modal_app.py                              # then, per cell:
    uv run --group cloud python spawn.py LoRA 2.0000e-4 1
    uv run --group cloud modal run modal_app.py --task fetch                    # pull results into results/modal

The paper used 4x RTX 3090 / A6000. The claim is about accuracy, not speed, so the GPU only has to
run the same computation. Each cell is capped at 90 minutes, and no cell retries, so a fault can't
quietly burn budget.
"""

import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE, VOL = "/root/repro", "/vol"
# REPRO_GPU=A100-40GB REPRO_APP=repro-2602-04998-lora-lr-a100 modal deploy ... for a second GPU type
GPU = os.environ.get("REPRO_GPU", "H100")
APP = os.environ.get("REPRO_APP", "repro-2602-04998-lora-lr")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    # DeepSpeed runs `$CUDA_HOME/bin/nvcc -V` on import just to read a version. No CUDA op is compiled
    # here, so a stub that reports the CUDA version of the torch wheel is enough.
    .run_commands("mkdir -p /opt/cuda-stub/bin",
                  "printf '#!/bin/sh\\necho \"Cuda compilation tools, release 12.8, V12.8.93\"\\n' > /opt/cuda-stub/bin/nvcc",
                  "chmod +x /opt/cuda-stub/bin/nvcc && /opt/cuda-stub/bin/nvcc -V")
    .uv_sync(str(HERE), frozen=True)
    .env({"PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_XET": "1", "CUDA_HOME": "/opt/cuda-stub"})
    .add_local_file(HERE / "setup_upstream.sh", f"{REMOTE}/setup_upstream.sh", copy=True)
    .add_local_file(HERE / "download.py", f"{REMOTE}/download.py", copy=True)
    .run_commands(f"bash {REMOTE}/setup_upstream.sh {REMOTE}/third_party/lr-matters-lora",
                  f"python {REMOTE}/download.py {REMOTE}/data",
                  # fail here, on a CPU builder, rather than on a paid GPU
                  "python -c 'import torch, flash_attn, deepspeed, peft, vllm, wandb, fraction, bitsandbytes; print(torch.__version__)'",
                  "DS_ACCELERATOR=cuda python -c 'import deepspeed; print(deepspeed.__version__)'",
                  "which python deepspeed")
    .add_local_file(HERE / "run.py", f"{REMOTE}/run.py")
)

app = modal.App(APP)
vol = modal.Volume.from_name("lora-lr-repro", create_if_missing=True)


@app.function(image=image, volumes={VOL: vol}, gpu=GPU, cpu=4, memory=24576, timeout=5400, max_containers=6)
def cell(method: str, lr: str, seed: int, extra: list[str] = (), group: str = "runs"):
    out = Path(VOL) / group / f"{method}-lr{lr}-s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "nvidia-smi.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    (out / "pip-freeze.txt").write_text(
        "\n".join(sorted(f"{d.name}=={d.version}" for d in metadata.distributions())) + "\n")
    try:
        subprocess.run([sys.executable, "run.py", "--method", method, "--lr", lr, "--seed", str(seed),
                        "--out", f"{VOL}/{group}", "--work", "/tmp/work", "--per-bs", "16", *extra], cwd=REMOTE, check=True)
    finally:
        vol.commit()


@app.function(image=image, volumes={VOL: vol}, timeout=600)
def collect() -> dict:
    vol.reload()
    return {str(f.relative_to(VOL)): f.read_bytes() for f in Path(VOL).rglob("*") if f.is_file()}


@app.local_entrypoint()
def main(task: str = "fetch"):
    if task == "smoke":
        cell.remote("LoRA", "2.0000e-4", 1, ["--task", "metamath:640"], "smoke")
    for name, data in collect.remote().items():
        p = HERE / "results/modal" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    print("fetched into results/modal")
