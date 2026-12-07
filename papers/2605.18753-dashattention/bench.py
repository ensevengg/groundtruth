"""Table 5 harness: attention-kernel wall-clock speedup over dense FlashAttention.

Setup from the paper (Sec. 5.2 / App. B.2): bf16, 32 query heads, 2 KV heads, head dim 128,
chunk 64; N in {16K, 32K, 64K, 96K}; chunk sparsity s in {75, 87.5, 93.75}%; top-k baselines use
k = (1 - s) * N / 64; DashAttention's Stage 2 mask is a random bit-packed mask at the target
sparsity. Prefill batch 1, decode batch 24. Timed with triton.testing.do_bench.

Backends (each is skipped with a note if it can't be imported on this machine):
  dense      FlashAttention-3 if importable, else torch SDPA flash backend (FA2; laptop dev only)
  da_stage2  DashAttention Stage 2 only (masked attention over a random mask)
  da_full    DashAttention Stage 0 + Stage 1 + Stage 2 (routing is computed and paid for,
             but Stage 2 consumes the random mask so sparsity is exactly the target)
  infllmv2   official InfLLMv2 kernel          (added in step 3, H100)
  nsa        open-source NSA Triton kernel     (added in step 3, H100)

    uv run python bench.py --mode prefill --ns 16384 --sparsities 0.75
    uv run python bench.py --mode decode  --ns 16384,32768
"""

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
import triton
from triton.testing import do_bench

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "dash_attention"))
from dash_attn import decoding, prefill  # noqa: E402

DT = torch.bfloat16
DEV = "cuda"


# --------------------------------------------------------------------------- dense baseline
def dense_backend():
    """Return (name, fn(q, k, v, causal) -> out) for the dense reference. q/k/v in [B, H, N, D]."""
    try:
        from flash_attn_interface import flash_attn_func  # FA3 (Hopper build)

        def fa3(q, k, v, causal):
            # FA3 wants [B, N, H, D]; transposes are views, but FA3 needs contiguous last dim only.
            return flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=causal)
        return "fa3", fa3, "pre-transposed"
    except Exception:
        pass
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa(q, k, v, causal):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
    return "sdpa_flash(FA2)", sdpa, "bhnd"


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


def timeit(fn, repeats, warmup_ms, rep_ms, label=""):
    """Paper App. B.2: "Each kernel is wrapped with torch.compile and timed with Triton's do_bench".
    If torch.compile can't trace a kernel we fall back to eager and record it."""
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


def run_prefill(N, sparsities, a, dense_name, dense_fn, dense_layout, gen):
    B, Hq, Hkv, D, C = 1, a.hq, a.hkv, a.d, a.chunk
    q = torch.randn(B, Hq, N, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    rows = []

    if dense_layout == "pre-transposed":
        qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        from flash_attn_interface import flash_attn_func
        dense_call = lambda: flash_attn_func(qt, kt, vt, causal=True)  # noqa: E731
    else:
        dense_call = lambda: dense_fn(q, k, v, True)  # noqa: E731
    t_dense = timeit(dense_call, a.repeats, a.warmup, a.rep, f"{dense_name} N={N}")
    rows.append({"mode": "prefill", "N": N, "backend": dense_name, "s": 0.0, **t_dense})
    print(f"[prefill N={N}] {dense_name}: {t_dense['median_ms']:.3f} ms", flush=True)

    nch = math.ceil(N / C)
    prior = torch.ones(B, Hkv, N, nch, device=DEV, dtype=torch.float32)
    for s in sparsities:
        bmask, realised = random_prefill_bmask(B, Hkv, N, C, s, gen)
        if "da_stage2" in a.backends:
            t = timeit(lambda: prefill.full_attn(q, k, v, bmask, C, None, prior), a.repeats, a.warmup, a.rep, f"da_stage2 N={N} s={s}")
            rows.append({"mode": "prefill", "N": N, "backend": "da_stage2", "s": s, "realised_s": realised,
                         **t, "speedup_vs_dense": t_dense["median_ms"] / t["median_ms"]})
            print(f"  s={s}: da_stage2 {t['median_ms']:.3f} ms  ({rows[-1]['speedup_vs_dense']:.2f}x)", flush=True)
        if "da_full" in a.backends:
            def full():
                summ = prefill.summarize_chunk(k, hc, C)
                _, pr = prefill.score_blocks(q, summ, C, estimate_diag=True, sigma=1e6)
                return prefill.full_attn(q, k, v, bmask, C, None, pr)
            try:
                t = timeit(full, a.repeats, a.warmup, a.rep, f"da_full N={N} s={s}")
                rows.append({"mode": "prefill", "N": N, "backend": "da_full", "s": s, "realised_s": realised,
                             **t, "speedup_vs_dense": t_dense["median_ms"] / t["median_ms"]})
                print(f"  s={s}: da_full   {t['median_ms']:.3f} ms  ({rows[-1]['speedup_vs_dense']:.2f}x)", flush=True)
            except torch.OutOfMemoryError as e:
                rows.append({"mode": "prefill", "N": N, "backend": "da_full", "s": s, "error": f"OOM: {e}"[:300]})
                print(f"  s={s}: da_full OOM", flush=True)
            torch.cuda.empty_cache()
        del bmask
    return rows


def run_decode(N, sparsities, a, dense_name, dense_fn, dense_layout, gen):
    B, Hq, Hkv, D, C = a.decode_batch, a.hq, a.hkv, a.d, a.chunk
    q = torch.randn(B, Hq, 1, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    rows = []

    if dense_layout == "pre-transposed":
        qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        from flash_attn_interface import flash_attn_func
        dense_call = lambda: flash_attn_func(qt, kt, vt, causal=False)  # noqa: E731
    else:
        dense_call = lambda: dense_fn(q, k, v, False)  # noqa: E731
    t_dense = timeit(dense_call, a.repeats, a.warmup, a.rep, f"{dense_name} N={N}")
    rows.append({"mode": "decode", "N": N, "backend": dense_name, "s": 0.0, **t_dense})
    print(f"[decode N={N} B={B}] {dense_name}: {t_dense['median_ms']:.3f} ms", flush=True)

    # chunk summaries are cached across decode steps, so they are computed once outside timing
    n_past = (N - 1) // C
    summ = prefill.summarize_chunk(k[:, :, : n_past * C], hc, C)
    for s in sparsities:
        bmask, realised = random_decode_bmask(B, Hkv, N, C, s, gen)
        prior = torch.ones(B, Hkv, 1, n_past + 1, device=DEV, dtype=torch.float32)
        if "da_stage2" in a.backends:
            t = timeit(lambda: decoding.full_attn(q, k, v, bmask, C, None, prior), a.repeats, a.warmup, a.rep, f"da_stage2 N={N} s={s}")
            rows.append({"mode": "decode", "N": N, "backend": "da_stage2", "s": s, "realised_s": realised,
                         **t, "speedup_vs_dense": t_dense["median_ms"] / t["median_ms"]})
            print(f"  s={s}: da_stage2 {t['median_ms']:.3f} ms  ({rows[-1]['speedup_vs_dense']:.2f}x)", flush=True)
        if "da_full" in a.backends:
            def full():
                _, pr = decoding.score_blocks(q, summ, C, estimate_diag=True, sigma=1e6)
                return decoding.full_attn(q, k, v, bmask, C, None, pr)
            t = timeit(full, a.repeats, a.warmup, a.rep, f"da_full N={N} s={s}")
            rows.append({"mode": "decode", "N": N, "backend": "da_full", "s": s, "realised_s": realised,
                         **t, "speedup_vs_dense": t_dense["median_ms"] / t["median_ms"]})
            print(f"  s={s}: da_full   {t['median_ms']:.3f} ms  ({rows[-1]['speedup_vs_dense']:.2f}x)", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["prefill", "decode", "both"], default="both")
    p.add_argument("--ns", default="16384,32768,65536,98304")
    p.add_argument("--sparsities", default="0.75,0.875,0.9375")
    p.add_argument("--backends", default="da_stage2,da_full")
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
    p.add_argument("--out", default=str(HERE / "results" / "local"))
    a = p.parse_args()
    a.backends = set(a.backends.split(","))
    COMPILE["on"] = not a.no_compile
    ns = [int(x) for x in a.ns.split(",")]
    sps = [float(x) for x in a.sparsities.split(",")]
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=DEV).manual_seed(a.seed)

    dense_name, dense_fn, dense_layout = dense_backend()
    env = {"gpu": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(),
           "torch": torch.__version__, "triton": triton.__version__, "cuda": torch.version.cuda,
           "python": platform.python_version(), "dense_backend": dense_name, "args": {**vars(a), "backends": sorted(a.backends)},
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(env), flush=True)

    rows = []
    for N in ns:
        if a.mode in ("prefill", "both"):
            rows += run_prefill(N, sps, a, dense_name, dense_fn, dense_layout, gen)
            torch.cuda.empty_cache()
        if a.mode in ("decode", "both"):
            rows += run_decode(N, sps, a, dense_name, dense_fn, dense_layout, gen)
            torch.cuda.empty_cache()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"env": env, "compile_fallbacks": COMPILE["fallbacks"], "rows": rows}, indent=1))
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()
