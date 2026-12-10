"""Sanity checks for the baseline wrappers in baselines.py.

With top-k >= number of blocks, a top-k sparse method selects every causal block, so its output
must equal dense causal attention. This catches layout / metadata mistakes in the wrappers.
Backends that aren't importable here (FA3 off-Hopper, InfLLMv2 not built) are skipped.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import baselines as bl  # noqa: E402

DEV, DT = "cuda", torch.bfloat16


def _has(mod):
    return importlib.util.find_spec(mod) is not None


def _fa3_ok():
    if torch.cuda.get_device_capability()[0] != 9:
        return False
    try:
        bl.load_fa3()
        return True
    except Exception:
        return False


def make(B, N, Nq=None, Hq=32, Hkv=2, D=128, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(B, Hq, Nq or N, D, device=DEV, generator=g, dtype=DT)
    k = torch.randn(B, Hkv, N, D, device=DEV, generator=g, dtype=DT)
    v = torch.randn(B, Hkv, N, D, device=DEV, generator=g, dtype=DT)
    return q, k, v


def run_or_skip(fn):
    """NSA's prefill Triton configs are tuned for A100/H100 shared memory (160 KB); skip on smaller GPUs."""
    try:
        return fn()
    except Exception as e:  # triton.runtime.errors.OutOfResources
        if "out of resource: shared memory" in str(e):
            pytest.skip(f"kernel needs more shared memory than this GPU has: {str(e)[:120]}")
        raise


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def dense(q, k, v, causal):
    return F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal, enable_gqa=True)


def as_bhnd(out, B, N):  # [B*N, H, D] or [B, N, H, D] or [B, H, D] -> [B, H, N, D]
    if out.dim() == 3 and out.shape[0] == B * N:
        return out.view(B, N, *out.shape[1:]).transpose(1, 2)
    if out.dim() == 3:  # decode [B, H, D]
        return out[:, :, None]
    return out.transpose(1, 2)


BACKENDS = [
    pytest.param("nsa", marks=pytest.mark.skipif(not _has("einops"), reason="einops missing")),
    pytest.param("infllmv2", marks=pytest.mark.skipif(
        not _has("infllm_v2") or torch.cuda.get_device_capability()[0] not in (8, 9),
        reason="infllm_v2 not built, or GPU not sm_8x/sm_90 (its flash_api.cpp rejects other archs)")),
    pytest.param("fa3", marks=pytest.mark.skipif(not _fa3_ok(), reason="FA3 needs Hopper")),
]


@pytest.mark.parametrize("name", BACKENDS)
def test_prefill_all_blocks_equals_dense(name):
    B, N = 1, 4096
    q, k, v = make(B, N)
    fn = bl.PREFILL[name](q, k, v) if name == "fa3" else bl.PREFILL[name](q, k, v, topk=N // 64)
    out = as_bhnd(run_or_skip(fn), B, N)
    err = rel(out, dense(q, k, v, True))
    print(f"{name} prefill rel err {err:.2e}")
    assert err < 2e-2


@pytest.mark.parametrize("name", BACKENDS)
def test_decode_all_blocks_equals_dense(name):
    B, N = 4, 4096 + 17
    q, k, v = make(B, N, Nq=1)
    fn = bl.DECODE[name](q, k, v) if name == "fa3" else bl.DECODE[name](q, k, v, topk=N // 64 + 1)
    out = as_bhnd(run_or_skip(fn), B, 1)
    err = rel(out, dense(q, k, v, False))
    print(f"{name} decode rel err {err:.2e}")
    assert err < 2e-2


@pytest.mark.parametrize("name", [p for p in BACKENDS if p.values[0] != "fa3"])
def test_prefill_sparse_runs(name):
    """At 75% sparsity the wrapper runs and returns finite output of the right shape."""
    B, N = 1, 8192
    q, k, v = make(B, N)
    out = as_bhnd(run_or_skip(bl.PREFILL[name](q, k, v, topk=bl.topk_for(N, 0.75))), B, N)
    assert out.shape == q.shape and torch.isfinite(out.float()).all()
