"""Run the Table 5 benchmark (and the correctness tests) on a Modal H100; pull results into results/.

    uv run --group cloud modal run modal_app.py --task env                    # CPU only: build image, check imports
    uv run --group cloud modal run modal_app.py --task tests                  # correctness + baseline sanity on H100
    uv run --group cloud modal run modal_app.py --task smoke                  # 16K only, 1 repeat: check every backend runs
    uv run --group cloud modal run modal_app.py --task full                   # the whole Table 5 grid
    uv run --group cloud modal run modal_app.py --task full --extra "--no-compile"

The image mirrors the paper's efficiency stack (App. B.2: PyTorch 2.10.0, Triton 3.6.0; CUDA 13.x)
and builds the official InfLLMv2 kernels for sm_90 at image-build time (cached after the first build).
FA3 comes prebuilt from the HF kernels hub (kernels-community/flash-attn3) and is fetched into the image.
The paper used a GH200; Modal offers H100, the same Hopper SM generation (sm_90).
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REMOTE = "/root/repro"

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git", "build-essential")
    # exact versions from uv.lock (uv export --group baselines > requirements-modal.txt)
    .pip_install_from_requirements(str(HERE / "requirements-modal.txt"),
                                   extra_index_url="https://download.pytorch.org/whl/cu130")
    .env({"HF_HOME": "/root/hf", "PYTHONUNBUFFERED": "1", "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor"})
    # FA3 prebuilt kernel -> image (variant chosen by torch/CUDA version, no GPU needed to download)
    .run_commands("python -c \"from kernels import get_kernel; get_kernel('kernels-community/flash-attn3', version=2, check_arch=False)\" "
                  "|| echo 'FA3 prefetch failed; will download at runtime'")
    # Modal's standalone Python reports clang as its compiler; the image only has gcc, so force it.
    .add_local_file(HERE / "build_infllmv2.sh", "/root/build_infllmv2.sh", copy=True)
    .run_commands("bash -o pipefail -c 'CC=gcc CXX=g++ INFLLM_V2_ARCHS=90 MAX_JOBS=4 BUILD_DIR=/root/build PYTHON=python "
                  "BUILD_LOG=/root/build_infllmv2_full.log bash /root/build_infllmv2.sh 2>&1 | tee /root/build_infllmv2.log'")
    .add_local_file(HERE / "bench.py", f"{REMOTE}/bench.py")
    .add_local_file(HERE / "baselines.py", f"{REMOTE}/baselines.py")
    .add_local_file(HERE / "reference.py", f"{REMOTE}/reference.py")
    .add_local_file(HERE / "diag_dense.py", f"{REMOTE}/diag_dense.py")
    .add_local_dir(HERE / "tests", f"{REMOTE}/tests", ignore=["__pycache__"])
    .add_local_dir(HERE / "third_party", f"{REMOTE}/third_party", ignore=["**/__pycache__"])
)

app = modal.App("repro-2605-18753-dashattention")

TASKS = {
    "tests": [[sys.executable, "-m", "pytest", "tests", "-v", "-s"]],
    "smoke": [[sys.executable, "bench.py", "--ns", "16384", "--repeats", "1", "--out", "/tmp/out"]],
    # one process per context length: a CUDA fault in one cell must not poison the rest of the grid
    "full": [[sys.executable, "bench.py", "--ns", str(n), "--out", f"/tmp/out/N{n}"]
             for n in (16384, 32768, 65536, 98304)],
    "diag": [[sys.executable, "diag_dense.py", "--out", "/tmp/out"]],
}


def _sh(cmd):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=REMOTE)
    return (f"$ {' '.join(cmd)}\n--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}\n"
            f"--- exit {p.returncode} after {time.time() - t0:.1f}s ---\n")


@app.function(image=image, gpu="H100", timeout=3 * 3600)
def run(task: str, extra: list[str]) -> dict:
    files = {"nvidia-smi.txt": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout,
             "pip-freeze.txt": subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                              capture_output=True, text=True).stdout}
    try:
        files["build_infllmv2.log"] = Path("/root/build_infllmv2.log").read_text()
    except FileNotFoundError:
        pass
    log = ""
    for cmd in TASKS[task]:
        if cmd[1] in ("bench.py", "diag_dense.py"):
            cmd = cmd + extra
        log += _sh(cmd)
    files["run.log"] = log
    out = Path("/tmp/out")
    parts = sorted(out.glob("**/results.json"))
    if parts:
        merged = {"env": None, "compile_fallbacks": [], "rows": [], "parts": []}
        for f in parts:
            d = json.loads(f.read_text())
            merged["env"] = merged["env"] or d["env"]
            merged["compile_fallbacks"] += d.get("compile_fallbacks", [])
            merged["rows"] += d["rows"]
            merged["parts"].append({"file": str(f.relative_to(out)), "env": d["env"]})
        files["results.json"] = json.dumps(merged, indent=1)
    return files


@app.function(image=image, timeout=600)
def env_check() -> str:
    """CPU-only: forces the image build (incl. InfLLMv2 compile) without paying for a GPU."""
    import torch
    import triton
    out = [f"torch {torch.__version__} cuda {torch.version.cuda} triton {triton.__version__}"]
    out.append(subprocess.run([sys.executable, "-c", "import infllm_v2, sys; print('infllm_v2', infllm_v2.__file__)"],
                              capture_output=True, text=True).stdout.strip() or "infllm_v2 import FAILED")
    out.append(Path("/root/build_infllmv2.log").read_text()[-1500:])
    return "\n".join(out)


@app.local_entrypoint()
def main(task: str = "smoke", extra: str = ""):
    if task == "env":
        print(env_check.remote())
        return
    files = run.remote(task, extra.split())
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = "-".join(x.strip("-") for x in extra.split() if x.startswith("--")) or "default"
    dest = HERE / "results" / f"modal-h100-{task}-{tag}-{stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (dest / name).write_text(text)
    print(files["run.log"][-6000:])
    print(f"\nSaved to {dest}")
    if "results.json" in files:
        rows = json.loads(files["results.json"])["rows"]
        errs = [r for r in rows if "error" in r]
        print(f"{len(rows)} rows, {len(errs)} errors")
