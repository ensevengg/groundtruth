#!/usr/bin/env python3
"""Reproduce the central claim of arXiv 2610.33647 (FuseLSE), end to end, on one GPU.

Claim (paper Table 6 / Sec. 4.2): at (B, N) = (512, 128256), float32, inputs U(-100, 0),
the single-pass FuseLSE kernel is ~1.8-2.1x faster than torch.compile(torch.logsumexp)
(compile time excluded). Paper H100 numbers: FuseLSE 0.0894 ms, torch.compile 0.163 ms.

Timing protocol follows the authors' released microbenchmark
(experiment_microbenchmark/microbench/run_microbenchmark.py @ 5a4d912):
20 warm-up calls, then 200 back-to-back calls bracketed by CUDA events, mean per call.
We additionally repeat that over several input seeds and report the median and spread,
and time every method interleaved per seed so clock/thermal drift hits all of them alike.

    uv run bench.py                       # claim cell only
    uv run bench.py --sweep               # + N sweep at B=512 (paper Fig. 3 / 4 grid)
    uv run bench.py --out results/local   # where JSON / markdown / log go
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / "third_party" / "fuselse"

PAPER_H100 = {"fuselse": 0.0894, "compile": 0.163, "eager": 0.584, "xla": 0.184}
PAPER_TABLE6 = {  # ms at (512, 128256); FuseLSE speedup over torch.compile
    "V100": {"eager": 1.936, "compile": 0.605, "xla": 0.651, "fuselse": 0.310},
    "H100": {"eager": 0.584, "compile": 0.163, "xla": 0.184, "fuselse": 0.0894},
    "H200": {"eager": 0.462, "compile": 0.120, "xla": 0.134, "fuselse": 0.0674},
    "B300": {"eager": 0.366, "fuselse": 0.0546},
}
CLAIM_RANGE = (1.8, 2.1)  # FuseLSE speedup over torch.compile stated by the paper


# --------------------------------------------------------------------------- env
def env_info():
    def run(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception as e:  # noqa: BLE001
            return f"unavailable ({e})"

    props = torch.cuda.get_device_properties(0)
    import triton

    return {
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": f"{props.major}.{props.minor}",
        "sm_count": props.multi_processor_count,
        "gpu_mem_gb": round(props.total_memory / 2**30, 1),
        "l2_cache_mb": round(getattr(props, "L2_cache_size", 0) / 2**20, 1),
        "driver": run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
        "nvidia_smi_clocks": run(["nvidia-smi", "--query-gpu=clocks.max.sm,clocks.max.mem,power.limit",
                                  "--format=csv,noheader"]),
        "nvcc": run(["nvcc", "--version"]).splitlines()[-1] if shutil.which("nvcc") else "not found",
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "host": platform.platform(),
    }


# ----------------------------------------------------------------------- kernels
def build_methods(skip_compile=False, skip_jax=False):
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
    print("Compiling upstream FuseLSE CUDA kernel...", flush=True)
    t0 = time.time()
    ext = load(
        name=f"fuselse_fp32_sm{major}{minor}",
        sources=[str(UPSTREAM / "fused_fp32_kernel.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],  # same flags as the authors
        verbose=False,
    )
    print(f"  done in {time.time() - t0:.1f}s", flush=True)
    sys.path.insert(0, str(HERE))
    from lse_triton import lse_triton

    def eager(x):
        return torch.logsumexp(x, dim=-1)

    methods = {
        "eager": eager,
        "fuselse": ext.onepass_lse_float,  # the variant the authors timed
        "fuselse_robust": ext.onepass_lse_float_robust,  # +inf/-inf/NaN handling
        "triton_online": lse_triton,  # ours: independent single-pass ablation
        "torch_sum": lambda x: x.sum(dim=-1),  # 1-read roofline reference
    }
    if not skip_compile:
        # dynamic=False as in the authors' benchmark.py --compile; recompiles per shape.
        methods["compile"] = torch.compile(eager, dynamic=False)
        methods["compile_max_autotune"] = torch.compile(
            eager, dynamic=False, mode="max-autotune-no-cudagraphs"
        )
    if not skip_jax:
        jax_method = make_jax_method()
        if jax_method is not None:
            methods["jax_xla"] = jax_method
    return methods


def make_jax_method():
    """jax.nn.logsumexp under jit (XLA), as in the paper. Optional: skipped if JAX isn't installed."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # share the GPU with torch
    try:
        import jax
        import jax.numpy as jnp  # noqa: F401
    except ImportError:
        print("JAX not installed: skipping the JAX/XLA baseline.", flush=True)
        return None
    if jax.default_backend() != "gpu":
        print(f"JAX backend is {jax.default_backend()}, not gpu: skipping JAX/XLA.", flush=True)
        return None
    f = jax.jit(lambda a: jax.nn.logsumexp(a, axis=-1))

    def prepare(x):  # zero-copy torch -> jax, done once per input outside the timed loop
        return jax.dlpack.from_dlpack(x)

    def call(xj):
        return f(xj)

    def to_torch(yj):
        return torch.from_dlpack(yj.block_until_ready())

    call.is_jax, call.prepare, call.to_torch = True, prepare, to_torch
    call.version = jax.__version__
    return call


# ------------------------------------------------------------------------ timing
def time_ms(fn, x, warmup, iters):
    """Authors' protocol: warm up, then mean over `iters` back-to-back calls (CUDA events)."""
    for _ in range(warmup):
        fn(x)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn(x)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_ms_jax(fn, xj, warmup, iters):
    """Same protocol for JAX: its kernels run on JAX's own stream, so use wall clock around
    `iters` async dispatches and block only at the end (dispatch overhead is included, as it
    is for every torch method too)."""
    for _ in range(warmup):
        fn(xj)
    fn(xj).block_until_ready()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        y = fn(xj)
    y.block_until_ready()
    return (time.perf_counter() - t0) * 1e3 / iters


def kernels_per_call(fn, x):
    """How many GPU kernels one call launches, and their summed device time (us)."""
    from torch.profiler import ProfilerActivity, profile

    fn(x)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn(x)
        torch.cuda.synchronize()
    evs = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    kern = [e for e in evs if "memcpy" not in e.name.lower() and "memset" not in e.name.lower()]
    return len(kern), round(sum(e.device_time for e in kern), 2), sorted({e.name[:90] for e in kern})


def make_input(B, N, seed, lo=-100.0, hi=0.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(B, N, device="cuda", dtype=torch.float32, generator=g) * (hi - lo) + lo


def accuracy(y, x):
    ref = torch.logsumexp(x.double(), dim=-1)
    err = (y.double() - ref).abs()
    return {"max_abs": err.max().item(), "p95_abs": err.quantile(0.95).item(),
            "median_rel_pct": ((err / ref.abs()).median() * 100).item()}


def bench_cell(methods, B, N, seeds, warmup, iters):
    per = {k: [] for k in methods}
    acc = {}
    for i, seed in enumerate(seeds):
        x = make_input(B, N, seed)
        for name, fn in methods.items():
            if getattr(fn, "is_jax", False):
                xj = fn.prepare(x)
                per[name].append(time_ms_jax(fn, xj, warmup, iters))
                if i == 0:
                    acc[name] = accuracy(fn.to_torch(fn(xj)), x)
                del xj
                continue
            per[name].append(time_ms(fn, x, warmup, iters))
            if i == 0 and name != "torch_sum":
                acc[name] = accuracy(fn(x), x)
        del x
    out = {}
    bytes_moved = B * N * 4 + B * 4  # read input once, write B results
    for name, ts in per.items():
        med = statistics.median(ts)
        out[name] = {
            "median_ms": med, "min_ms": min(ts), "max_ms": max(ts),
            "stdev_ms": statistics.stdev(ts) if len(ts) > 1 else 0.0,
            "per_seed_ms": ts,
            "effective_gbps_1read": bytes_moved / (med * 1e-3) / 1e9,
            "accuracy_vs_fp64": acc.get(name),
        }
    return out


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=512)
    ap.add_argument("--N", type=int, default=128256)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--sweep", action="store_true", help="also sweep N at B=512")
    ap.add_argument("--sweep-seeds", type=int, default=3)
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--skip-jax", action="store_true")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "local")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = False
    env = env_info()
    print(json.dumps(env, indent=2), flush=True)
    methods = build_methods(args.skip_compile, args.skip_jax)
    if "jax_xla" in methods:
        env["jax"] = methods["jax_xla"].version

    # ---- sanity: every method agrees with fp64 on an awkward shape (tail + misalignment)
    xs = make_input(7, 1000003, 123)[:, 1:]  # non-multiple-of-4 rows, unaligned start
    xs = xs.contiguous()
    for name, fn in methods.items():
        if name != "torch_sum":
            y = fn.to_torch(fn(fn.prepare(xs))) if getattr(fn, "is_jax", False) else fn(xs)
            a = accuracy(y, xs)
            assert a["max_abs"] < 1e-3, (name, a)
    print("Sanity check vs fp64 passed for all methods.", flush=True)

    # ---- kernel launch structure at the claim cell
    x = make_input(args.B, args.N, 0)
    structure = {}
    for name, fn in methods.items():
        if getattr(fn, "is_jax", False):
            structure[name] = {"kernels_per_call": "n/a", "profiled_device_us": None, "kernel_names": []}
            continue
        n, us, names = kernels_per_call(fn, x)
        structure[name] = {"kernels_per_call": n, "profiled_device_us": us, "kernel_names": names}
        print(f"  {name:22s} {n} kernel(s)/call  {us:9.1f} us  {names[:3]}", flush=True)
    del x

    # ---- claim cell
    print(f"\nClaim cell B={args.B} N={args.N}, {args.seeds} seeds x ({args.warmup} warmup + {args.iters} timed)",
          flush=True)
    claim = bench_cell(methods, args.B, args.N, list(range(args.seeds)), args.warmup, args.iters)
    for name, r in claim.items():
        print(f"  {name:22s} {r['median_ms']:.4f} ms  [{r['min_ms']:.4f}, {r['max_ms']:.4f}]  "
              f"{r['effective_gbps_1read']:7.0f} GB/s", flush=True)

    speedups = {}
    if "compile" in claim:
        c = claim["compile"]["median_ms"]
        for k in ("fuselse", "fuselse_robust", "triton_online", "compile_max_autotune", "eager", "jax_xla"):
            if k in claim:
                speedups[f"{k}_vs_compile"] = c / claim[k]["median_ms"]
        # speedup range across seeds (paired per seed)
        pairs = [cc / ff for cc, ff in zip(claim["compile"]["per_seed_ms"], claim["fuselse"]["per_seed_ms"])]
        speedups["fuselse_vs_compile_per_seed_range"] = [min(pairs), max(pairs)]
        best_compile = min(c, claim["compile_max_autotune"]["median_ms"])
        speedups["fuselse_vs_best_compile"] = best_compile / claim["fuselse"]["median_ms"]
    speedups["fuselse_vs_eager"] = claim["eager"]["median_ms"] / claim["fuselse"]["median_ms"]
    if "jax_xla" in claim:
        speedups["fuselse_vs_jax_xla"] = claim["jax_xla"]["median_ms"] / claim["fuselse"]["median_ms"]
        speedups["triton_online_vs_jax_xla"] = claim["jax_xla"]["median_ms"] / claim["triton_online"]["median_ms"]
    print("\nSpeedups:", json.dumps(speedups, indent=2), flush=True)

    sweep = {}
    if args.sweep:
        grid = [256, 1024, 4096, 16384, 65536, 128256]
        for n in grid:
            print(f"\nSweep N={n}", flush=True)
            sweep[n] = bench_cell(methods, args.B, n, list(range(args.sweep_seeds)), args.warmup, args.iters)
            for name, r in sweep[n].items():
                print(f"  {name:22s} {r['median_ms']:.4f} ms", flush=True)

    result = {
        "paper": "arXiv 2610.33647",
        "claim": "FuseLSE 1.8-2.1x faster than torch.compile at (512,128256) fp32",
        "env": env,
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "kernel_structure": structure,
        "claim_cell": claim,
        "speedups": speedups,
        "sweep": sweep,
        "paper_table6_ms": PAPER_TABLE6,
    }
    (args.out / "results.json").write_text(json.dumps(result, indent=2))
    (args.out / "summary.md").write_text(summary_md(result))
    print(f"\nWrote {args.out / 'results.json'} and summary.md", flush=True)


def summary_md(r):
    c = r["claim_cell"]
    lines = [f"## {r['env']['gpu']} — torch {r['env']['torch']}, triton {r['env']['triton']}", "",
             "| method | kernels/call | median ms | min–max ms | GB/s (1 read) | max abs err vs fp64 |",
             "|---|---|---|---|---|---|"]
    for k, v in c.items():
        a = v["accuracy_vs_fp64"]
        lines.append(f"| {k} | {r['kernel_structure'][k]['kernels_per_call']} | {v['median_ms']:.4f} | "
                     f"{v['min_ms']:.4f}–{v['max_ms']:.4f} | {v['effective_gbps_1read']:.0f} | "
                     f"{a['max_abs']:.2e} |" if a else
                     f"| {k} | {r['kernel_structure'][k]['kernels_per_call']} | {v['median_ms']:.4f} | "
                     f"{v['min_ms']:.4f}–{v['max_ms']:.4f} | {v['effective_gbps_1read']:.0f} | – |")
    lines += ["", "Speedups: " + ", ".join(f"{k} = {v if isinstance(v, list) else round(v, 3)}"
                                          for k, v in r["speedups"].items())]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
