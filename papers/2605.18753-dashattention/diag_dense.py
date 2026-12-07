"""Diagnostic: which dense-attention baseline reproduces the paper's Table 5 denominators?

Times several "FlashAttention" variants on the Table 5 prefill/decode shapes, plus each
DashAttention stage on its own, so the speedup gap vs the paper can be attributed.

    uv run --group cloud modal run modal_app.py --task diag
"""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from triton.testing import do_bench

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "dash_attention"))
sys.path.insert(0, str(HERE))
import baselines as bl  # noqa: E402
from bench import random_prefill_bmask, random_decode_bmask  # noqa: E402
from dash_attn import decoding, prefill  # noqa: E402

DT, DEV = torch.bfloat16, "cuda"


def t(fn, compile_=False):
    if compile_:
        fn = torch.compile(fn)
    fn()
    torch.cuda.synchronize()
    return do_bench(fn, warmup=25, rep=200, return_mode="median")


def sdpa(backend, q, k, v, causal, gqa=True):
    def run():
        with sdpa_kernel([backend]):
            if gqa:
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            G = q.shape[1] // k.shape[1]
            return F.scaled_dot_product_attention(q, k.repeat_interleave(G, 1), v.repeat_interleave(G, 1),
                                                  is_causal=causal)
    return run


def try_time(rows, label, build, **kw):
    try:
        ms = t(build(), **kw)
        rows[label] = ms
        print(f"  {label:<44s} {ms:9.3f} ms", flush=True)
    except Exception as e:  # noqa: BLE001
        rows[label] = f"ERROR {type(e).__name__}: {str(e)[:160]}"
        print(f"  {label:<44s} ERROR {type(e).__name__}: {str(e)[:100]}", flush=True)
    torch.cuda.empty_cache()


def prefill_diag(N, s_list, out):
    B, Hq, Hkv, D, C = 1, 32, 2, 128, 64
    q = torch.randn(B, Hq, N, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    flops = 4 * B * Hq * D * N * N / 2  # causal
    rows = {}
    print(f"[prefill N={N}]  causal FLOPs {flops / 1e12:.2f} T", flush=True)
    try_time(rows, "fa3 causal (eager)", lambda: bl.fa3_prefill(q, k, v))
    try_time(rows, "fa3 causal (torch.compile)", lambda: bl.fa3_prefill(q, k, v), compile_=True)
    fa3 = bl.load_fa3()
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    try_time(rows, "fa3 NON-causal", lambda: (lambda: fa3.flash_attn_func(qt, kt, vt, causal=False)))
    for name, be in [("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION),
                     ("efficient", SDPBackend.EFFICIENT_ATTENTION)]:
        try_time(rows, f"sdpa {name} causal enable_gqa", lambda be=be: sdpa(be, q, k, v, True))
        try_time(rows, f"sdpa {name} causal repeat_kv", lambda be=be: sdpa(be, q, k, v, True, gqa=False))
    try_time(rows, "sdpa default causal enable_gqa", lambda: (lambda: F.scaled_dot_product_attention(
        q, k, v, is_causal=True, enable_gqa=True)))

    # DashAttention stages in isolation
    nch = math.ceil(N / C)
    try_time(rows, "da stage0 summarize", lambda: (lambda: prefill.summarize_chunk(k, hc, C)))
    summ = prefill.summarize_chunk(k, hc, C)
    try_time(rows, "da stage1 score_blocks", lambda: (lambda: prefill.score_blocks(q, summ, C, estimate_diag=True)))
    gen = torch.Generator(device=DEV).manual_seed(0)
    for s in s_list:
        bmask, _ = random_prefill_bmask(B, Hkv, N, C, s, gen)
        prior = torch.ones(B, Hkv, N, nch, device=DEV, dtype=torch.float32)
        try_time(rows, f"da stage2 s={s}", lambda: (lambda: prefill.full_attn(q, k, v, bmask, C, None, prior)))
        kk = bl.topk_for(N, s)
        work = flops * min(1.0, kk * C / (N / 2))  # approx fraction of causal work a top-k method does
        rows[f"approx useful TFLOP s={s}"] = work / 1e12
        del bmask, prior
    for key in list(rows):
        if isinstance(rows[key], float) and not key.startswith("approx"):
            rows[f"{key} [TFLOPS if causal-dense work]"] = flops / (rows[key] * 1e-3) / 1e12
    out[f"prefill N={N}"] = rows


def decode_diag(N, s_list, out):
    B, Hq, Hkv, D, C = 24, 32, 2, 128, 64
    q = torch.randn(B, Hq, 1, D, device=DEV, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, dtype=DT)
    kv_bytes = 2 * B * Hkv * N * D * 2
    rows = {}
    print(f"[decode N={N} B={B}]  KV bytes {kv_bytes / 1e9:.3f} GB", flush=True)
    try_time(rows, "fa3 decode (flash_attn_func)", lambda: bl.fa3_decode(q, k, v))
    fa3 = bl.load_fa3()
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))
    if hasattr(fa3, "flash_attn_with_kvcache"):
        try_time(rows, "fa3 flash_attn_with_kvcache", lambda: (lambda: fa3.flash_attn_with_kvcache(qt, kt, vt)))
    for name, be in [("flash", SDPBackend.FLASH_ATTENTION), ("cudnn", SDPBackend.CUDNN_ATTENTION),
                     ("efficient", SDPBackend.EFFICIENT_ATTENTION)]:
        try_time(rows, f"sdpa {name} enable_gqa", lambda be=be: sdpa(be, q, k, v, False))
    n_past = (N - 1) // C
    hc = torch.randn(Hkv, D, device=DEV, dtype=DT) * 0.1
    summ = prefill.summarize_chunk(k[:, :, : n_past * C], hc, C)
    try_time(rows, "da stage1 score_blocks (decode)", lambda: (lambda: decoding.score_blocks(q, summ, C, estimate_diag=True)))
    gen = torch.Generator(device=DEV).manual_seed(0)
    for s in s_list:
        bmask, _ = random_decode_bmask(B, Hkv, N, C, s, gen)
        prior = torch.ones(B, Hkv, 1, n_past + 1, device=DEV, dtype=torch.float32)
        try_time(rows, f"da stage2 s={s} (decode)", lambda: (lambda: decoding.full_attn(q, k, v, bmask, C, None, prior)))
    for key in list(rows):
        if isinstance(rows[key], float):
            rows[f"{key} [GB/s if full KV read]"] = kv_bytes / (rows[key] * 1e-3) / 1e9
    out[f"decode N={N}"] = rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ns", default="16384,98304")
    p.add_argument("--sparsities", default="0.75,0.9375")
    p.add_argument("--out", default=str(HERE / "results" / "local_diag"))
    a = p.parse_args()
    out = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    sps = [float(x) for x in a.sparsities.split(",")]
    for N in [int(x) for x in a.ns.split(",")]:
        prefill_diag(N, sps, out)
        decode_diag(N, sps, out)
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {d / 'results.json'}")


if __name__ == "__main__":
    main()
