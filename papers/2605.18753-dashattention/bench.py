"""Table 5 harness: attention-kernel wall-clock speedup over dense FlashAttention.

Setup from the paper (Sec. 5.2 / App. B.2): bf16, 32 query heads, 2 KV heads, head dim 128,
chunk 64; N in {16K, 32K, 64K, 96K}; chunk sparsity s in {75, 87.5, 93.75}%; top-k baselines use
k = (1 - s) * N / 64; DashAttention's Stage 2 mask is a random bit-packed mask at the target
sparsity. Prefill batch 1, decode batch 24. Each kernel wrapped in torch.compile, timed with
triton.testing.do_bench.

Backends (a backend that can't be imported/run here is recorded as skipped, not silently dropped):
  dense      FlashAttention-3 (HF kernels hub) on Hopper; elsewhere torch SDPA flash (FA2, dev only)
  da_full    DashAttention Stage 0 + Stage 1 + Stage 2. Routing is computed and paid for, but
             Stage 2 consumes the random mask so sparsity is exactly the target. = paper setup.
  da_stage2  DashAttention Stage 2 only (diagnostic: how much of the time is routing)
  infllmv2   official InfLLMv2 CUDA kernels, full selection pipeline (see baselines.py)
  nsa        open-source NSA Triton kernels, compressed attention + top-k sparse attention

    uv run --group baselines python bench.py --mode prefill --ns 16384 --sparsities 0.75
    uv run --group baselines python bench.py --mode decode  --ns 16384,32768
"""

import argparse
import json
import math
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "dash_attention"))
sys.path.insert(0, str(HERE))
from dash_attn import decoding, prefill  # noqa: E402
import baselines as bl  # noqa: E402

DT = torch.bfloat16
DEV = "cuda"


# --------------------------------------------------------------------------- dense baseline
def pick_dense():
    """FA3 on Hopper (the paper's baseline); torch SDPA flash backend (FA2) elsewhere."""
    if torch.cuda.get_device_capability()[0] == 9:
        bl.load_fa3()  # fail loudly on Hopper: an FA2 fallback there would silently change the claim
        return "fa3", bl.fa3_prefill, bl.fa3_decode
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa(q, k, v, causal):
        def run():
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
        return run
    return "sdpa_flash(FA2)", (lambda q, k, v: sdpa(q, k, v, True)), (lambda q, k, v: sdpa(q, k, v, False))


# --------------------------------------------------------------------------- random masks
def random_prefill_bmask(B, Hkv, N, chunk, s, gen):
    """Per query row: the diagonal chunk plus min(k, #past chunks) random past chunks,
    k = round((1 - s) * N / chunk). Mirrors what a top-k method with that k selects.
    Returns bit-packed [B, Hkv, N, n_ints] int32 and the realised causal sparsity."""
    nch = math.ceil(N / chunk)
    n_ints = math.ceil(nch / 32)
    k = max(0, round((1 - s) * N / chunk))
    qc = torch.arange(N, device=DEV) // chunk
    cidx = torch.arange(nch, device=DEV)
    out = torch.empty(B, Hkv, N, n_ints, dtype=torch.int32, device=DEV)
    routed_frac = []
    bits = (1 << torch.arange(32, device=DEV, dtype=torch.int64))
    for b in range(B):
        for h in range(Hkv):
            # row-wise: random scores on past chunks, keep the k largest; process in row blocks
            for r0 in range(0, N, 4096):
                r1 = min(N, r0 + 4096)
                past = cidx[None, :] < qc[r0:r1, None]
                score = torch.rand(r1 - r0, nch, device=DEV, generator=gen)
                score = torch.where(past, score, -1.0)
                kk = min(k, nch)
                sel = torch.zeros(r1 - r0, nch, dtype=torch.bool, device=DEV)
                if kk > 0:
                    top = score.topk(kk, dim=-1).indices
                    sel.scatter_(1, top, True)
                sel &= past
                avail = past.sum(-1)
                has = avail > 0
                routed_frac.append((sel.sum(-1)[has].double() / avail[has].double()))
                sel |= cidx[None, :] == qc[r0:r1, None]  # diagonal always on
                pad = torch.zeros(r1 - r0, n_ints * 32, dtype=torch.int64, device=DEV)
                pad[:, :nch] = sel.long()
                packed = (pad.view(r1 - r0, n_ints, 32) * bits).sum(-1)
                packed = torch.where(packed >= 2**31, packed - 2**32, packed)
                out[b, h, r0:r1] = packed.to(torch.int32)
    realised = 1.0 - float(torch.cat(routed_frac).mean()) if routed_frac else float("nan")
    return out, realised


def random_decode_bmask(B, Hkv, N, chunk, s, gen):
    """Decode: k random chunks among the past (complete) chunks plus the current chunk."""
    n_past = (N - 1) // chunk  # complete chunks before the one holding the new token
    nch = n_past + 1
    n_ints = math.ceil(nch / 32)
    k = min(n_past, max(0, round((1 - s) * N / chunk)))
    score = torch.rand(B * Hkv, n_past, device=DEV, generator=gen)
    sel = torch.zeros(B * Hkv, n_ints * 32, dtype=torch.int64, device=DEV)
    if k > 0:
        sel.scatter_(1, score.topk(k, dim=-1).indices, 1)
    sel[:, n_past] = 1
    bits = (1 << torch.arange(32, device=DEV, dtype=torch.int64))
    packed = (sel.view(B * Hkv, n_ints, 32) * bits).sum(-1)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    return packed.view(B, Hkv, 1, n_ints), 1.0 - k / max(n_past, 1)


# --------------------------------------------------------------------------- timing
COMPILE = {"on": True, "fallbacks": []}
RETUNE = {"on": False}


def reset_autotune():
    """--retune: the released dash_attn kernels autotune with key=[D_HEAD] / [GROUPS] / [D] only, so
    within one process the config picked on the first cell (lowest sparsity) is reused for every
    other sparsity. This clears every Triton autotuner cache and torch.compile state so each cell
    picks its own best config (a robustness check that can only help DashAttention)."""
    from triton.runtime.autotuner import Autotuner
    for name, mod in list(sys.modules.items()):
        if not (name.startswith("dash_attn") or name.startswith("native_sparse_attention")):
            continue
        for obj in vars(mod).values():
            if isinstance(obj, Autotuner):
                obj.cache.clear()
    torch._dynamo.reset()


def timeit(fn, repeats, warmup_ms, rep_ms, label=""):
    """Paper App. B.2: "Each kernel is wrapped with torch.compile and timed with Triton's do_bench".
    If torch.compile can't trace a kernel we fall back to eager and record it."""
    if RETUNE["on"]:
        reset_autotune()
    if COMPILE["on"]:
        try:
            cfn = torch.compile(fn)
            cfn()
            fn = cfn
        except Exception as e:  # noqa: BLE001
            COMPILE["fallbacks"].append(f"{label}: {type(e).__name__}: {str(e)[:200]}")
            print(f"  [compile fallback -> eager] {label}: {type(e).__name__}", flush=True)
    fn()
    torch.cuda.synchronize()
    ts = [do_bench(fn, warmup=warmup_ms, rep=rep_ms, return_mode="median") for _ in range(repeats)]
    return {"median_ms": statistics.median(ts), "min_ms": min(ts), "max_ms": max(ts),
            "std_ms": statistics.pstdev(ts) if len(ts) > 1 else 0.0, "all_ms": ts}


def bench_one(rows, base, label, build, a, t_dense=None):
    """Build a backend closure, time it, append a row. Errors become rows, never crashes."""
    try:
        fn = build()
        t = timeit(fn, a.repeats, a.warmup, a.rep, label)
        row = {**base, **t}
        if t_dense is not None:
            row["speedup_vs_dense"] = t_dense["median_ms"] / t["median_ms"]
        rows.append(row)
        sp = f"  ({row['speedup_vs_dense']:.2f}x)" if t_dense is not None else ""
        print(f"  {label:<34s} {t['median_ms']:9.3f} ms{sp}", flush=True)
        return t
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {str(e)[:300]}"
        rows.append({**base, "error": msg, "traceback": traceback.format_exc()[-2000:]})
        print(f"  {label:<34s} ERROR {msg[:120]}", flush=True)
        return None
    finally:
        torch.cuda.empty_cache()


def run_prefill(N, sps, a, dense, rows, gen):
    B, Hq, Hkv, D, C = 1, a.hq, a.hkv, a.d, a.chunk
    q = torch.randn(B, Hq, N, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    dname, dbuild, _ = dense
    print(f"[prefill N={N} B={B}]", flush=True)
    t_dense = bench_one(rows, {"mode": "prefill", "N": N, "backend": dname, "s": 0.0},
                        f"{dname}", lambda: dbuild(q, k, v), a)
    if t_dense is None:
        return
    nch = math.ceil(N / C)
    for s in sps:
        base = {"mode": "prefill", "N": N, "s": s, "topk": bl.topk_for(N, s)}
        if a.backends & {"da_full", "da_stage2"}:
            bmask, realised = random_prefill_bmask(B, Hkv, N, C, s, gen)
            prior = torch.ones(B, Hkv, N, nch, device=DEV, dtype=torch.float32)
            if "da_stage2" in a.backends:
                bench_one(rows, {**base, "backend": "da_stage2", "realised_s": realised}, f"s={s} da_stage2",
                          lambda: (lambda: prefill.full_attn(q, k, v, bmask, C, None, prior)), a, t_dense)
            if "da_full" in a.backends:
                def build_full():
                    def full():
                        summ = prefill.summarize_chunk(k, hc, C)
                        _, pr = prefill.score_blocks(q, summ, C, estimate_diag=True, sigma=1e6)
                        return prefill.full_attn(q, k, v, bmask, C, None, pr)
                    return full
                bench_one(rows, {**base, "backend": "da_full", "realised_s": realised}, f"s={s} da_full",
                          build_full, a, t_dense)
            del bmask, prior
        for name in ("infllmv2", "nsa"):
            if name in a.backends:
                bench_one(rows, {**base, "backend": name}, f"s={s} {name} (k={base['topk']})",
                          lambda name=name: bl.PREFILL[name](q, k, v, base["topk"]), a, t_dense)


def run_decode(N, sps, a, dense, rows, gen):
    B, Hq, Hkv, D, C = a.decode_batch, a.hq, a.hkv, a.d, a.chunk
    q = torch.randn(B, Hq, 1, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    dname, _, dbuild = dense
    print(f"[decode N={N} B={B}]", flush=True)
    t_dense = bench_one(rows, {"mode": "decode", "N": N, "backend": dname, "s": 0.0},
                        f"{dname}", lambda: dbuild(q, k, v), a)
    if t_dense is None:
        return
    # chunk summaries are a cache (built once per completed chunk), so they're computed outside timing
    n_past = (N - 1) // C
    summ = prefill.summarize_chunk(k[:, :, : n_past * C], hc, C)
    for s in sps:
        base = {"mode": "decode", "N": N, "s": s, "topk": bl.topk_for(N, s)}
        if a.backends & {"da_full", "da_stage2"}:
            bmask, realised = random_decode_bmask(B, Hkv, N, C, s, gen)
            prior = torch.ones(B, Hkv, 1, n_past + 1, device=DEV, dtype=torch.float32)
            if "da_stage2" in a.backends:
                bench_one(rows, {**base, "backend": "da_stage2", "realised_s": realised}, f"s={s} da_stage2",
                          lambda: (lambda: decoding.full_attn(q, k, v, bmask, C, None, prior)), a, t_dense)
            if "da_full" in a.backends:
                def build_full():
                    def full():
                        _, pr = decoding.score_blocks(q, summ, C, estimate_diag=True, sigma=1e6)
                        return decoding.full_attn(q, k, v, bmask, C, None, pr)
                    return full
                bench_one(rows, {**base, "backend": "da_full", "realised_s": realised}, f"s={s} da_full",
                          build_full, a, t_dense)
        for name in ("infllmv2", "nsa"):
            if name in a.backends:
                bench_one(rows, {**base, "backend": name}, f"s={s} {name} (k={base['topk']})",
                          lambda name=name: bl.DECODE[name](q, k, v, base["topk"]), a, t_dense)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    p.add_argument("--ns", default="16384,32768,65536,98304")
    p.add_argument("--sparsities", default="0.75,0.875,0.9375")
    p.add_argument("--backends", default="da_full,da_stage2,infllmv2,nsa")
    p.add_argument("--hq", type=int, default=32)
    p.add_argument("--hkv", type=int, default=2)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--chunk", type=int, default=64)
    p.add_argument("--decode-batch", type=int, default=24)
    p.add_argument("--repeats", type=int, default=5, help="independent do_bench calls per cell")
    p.add_argument("--warmup", type=int, default=25, help="do_bench warmup (ms)")
    p.add_argument("--rep", type=int, default=100, help="do_bench rep (ms)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-compile", action="store_true", help="time eager calls instead of torch.compile")
    p.add_argument("--retune", action="store_true",
                   help="fresh Triton autotune + torch.compile state for every cell (see reset_autotune)")
    p.add_argument("--out", default=str(HERE / "results" / "local"))
    a = p.parse_args()
    a.backends = set(a.backends.split(","))
    COMPILE["on"] = not a.no_compile
    RETUNE["on"] = a.retune
    if a.retune:
        import torch._inductor.config as icfg
        icfg.fx_graph_cache = False  # otherwise a later cell reuses the first cell's compiled (tuned) graph
    ns = [int(x) for x in a.ns.split(",")]
    sps = [float(x) for x in a.sparsities.split(",")]
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)

    dense = pick_dense()
    env = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
           "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
           "python": platform.python_version(), "dense_backend": dense[0],
           "args": {**vars(a), "backends": sorted(a.backends)}, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        import infllm_v2
        env["infllm_v2"] = infllm_v2.__file__
    except Exception as e:  # noqa: BLE001
        env["infllm_v2"] = f"unavailable: {e}"
    print(json.dumps(env), flush=True)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    def dump():
        (out / "results.json").write_text(json.dumps(
            {"env": env, "compile_fallbacks": COMPILE["fallbacks"], "rows": rows}, indent=1))

    for N in ns:
        if a.mode in ("prefill", "both"):
            run_prefill(N, sps, a, dense, rows, gen)
            dump()
        if a.mode in ("decode", "both"):
            run_decode(N, sps, a, dense, rows, gen)
            dump()
    env["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    dump()
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
