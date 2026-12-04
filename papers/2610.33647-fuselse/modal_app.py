"""Run bench.py on a Modal GPU and pull the results back into results/.

    uv run modal run modal_app.py                          # H100, torch 2.14.1 (current)
    uv run modal run modal_app.py --gpu H200
    uv run modal run modal_app.py --torch-stack paper      # torch 2.8.0, the version the paper used
    uv run modal run modal_app.py --extra "--sweep"

Each run costs a few minutes of GPU time (kernel + torch.compile builds, then ~10 s of timing).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE = "/root/repro"

# nvcc is needed in the container: the authors' kernel is JIT-compiled by cpp_extension.load.
# "paper" = the versions the paper states (PyTorch 2.8, JAX 0.7.1); "current" = latest releases.
STACKS = {
    "current": ("nvidia/cuda:13.0.2-devel-ubuntu24.04", "torch==2.14.1",
                "https://download.pytorch.org/whl/cu130", "jax[cuda13]==0.12.1"),
    "paper": ("nvidia/cuda:12.8.1-devel-ubuntu24.04", "torch==2.8.0",
              "https://download.pytorch.org/whl/cu128", "jax[cuda12]==0.7.1"),
}


def make_image(stack):
    base, torch_req, index, jax_req = STACKS[stack]
    return (
        modal.Image.from_registry(base, add_python="3.12")
        .pip_install(torch_req, "numpy", "ninja", index_url=index, extra_index_url="https://pypi.org/simple")
        .pip_install(jax_req)
        .env({"TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor", "PYTHONUNBUFFERED": "1",
              "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
        .add_local_file(HERE / "bench.py", f"{REMOTE}/bench.py")
        .add_local_file(HERE / "lse_triton.py", f"{REMOTE}/lse_triton.py")
        .add_local_dir(HERE / "third_party", f"{REMOTE}/third_party")
    )


app = modal.App("repro-2610-33647-fuselse")
images = {s: make_image(s) for s in STACKS}


def _run(extra_args: list[str]) -> dict:
    out = Path("/tmp/out")
    cmd = [sys.executable, f"{REMOTE}/bench.py", "--out", str(out), *extra_args]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REMOTE)
    log = f"$ {' '.join(cmd)}\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n" \
          f"--- exit {proc.returncode} after {time.time() - t0:.1f}s ---\n"
    files = {"run.log": log}
    for f in ("results.json", "summary.md"):
        if (out / f).exists():
            files[f] = (out / f).read_text()
    return files


# One function per software stack; the GPU type is chosen at call time with .with_options().
@app.function(image=images["current"], gpu="H100", timeout=1800)
def bench_current(extra_args: list[str]) -> dict:
    return _run(extra_args)


@app.function(image=images["paper"], gpu="H100", timeout=1800)
def bench_paper(extra_args: list[str]) -> dict:
    return _run(extra_args)


@app.local_entrypoint()
def main(gpu: str = "H100", torch_stack: str = "current", extra: str = ""):
    fn = {"current": bench_current, "paper": bench_paper}[torch_stack]
    files = fn.with_options(gpu=gpu).remote(extra.split())
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = HERE / "results" / f"modal-{gpu.lower()}-{torch_stack}-{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (dest / name).write_text(text)
    print(files.get("summary.md") or files["run.log"][-4000:])
    print(f"\nSaved to {dest}")
    if "results.json" in files:
        print(json.dumps(json.loads(files["results.json"])["speedups"], indent=2))
