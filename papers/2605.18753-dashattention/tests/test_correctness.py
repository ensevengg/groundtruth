"""Check the authors' Triton kernels against the from-the-paper reference (reference.py).

Each stage is tested in isolation (feeding it the kernel's own upstream outputs) so a mismatch
points at one kernel. Run: uv run pytest tests -v
"""

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reference as ref  # noqa: E402  (also puts the vendored dash_attn on sys.path)
from dash_attn import dash_attn, decoding, prefill  # noqa: E402

DEV = "cuda"
DT = torch.bfloat16
CHUNK = 64


def make(B=1, Hq=32, Hkv=2, N=2048, D=128, seed=0, qscale=1.0, kv_structure=True):
    """Random inputs. With kv_structure, keys get a per-chunk offset so chunks are distinguishable
    and entmax routing is actually sparse (pure noise gives near-uniform chunk scores)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    q = torch.randn(B, Hq, N, D, device=DEV, generator=g) * qscale
    k = torch.randn(B, Hkv, N, D, device=DEV, generator=g)
    if kv_structure:
        nch = math.ceil(N / CHUNK)
        offs = torch.randn(B, Hkv, nch, D, device=DEV, generator=g) * 2.0
        k = k + offs.repeat_interleave(CHUNK, dim=2)[:, :, :N]
        # queries lean toward a few chunk directions so routing is query dependent
        q = q + 2.0 * offs.mean(2, keepdim=True).repeat_interleave(Hq // Hkv, dim=1)
    v = torch.randn(B, Hkv, N, D, device=DEV, generator=g)
    hc = torch.randn(Hkv, D, device=DEV, generator=g) * 0.1
    return [t.to(DT).contiguous() for t in (q, k, v, hc)]


def rel_err(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


# --------------------------------------------------------------------------- Stage 0
@pytest.mark.parametrize("N", [1024, 2048, 2000])
def test_stage0_summaries(N):
    q, k, v, hc = make(N=N)
    got = prefill.summarize_chunk(k, hc, CHUNK)
    want = ref.summarize_chunks(k, hc, CHUNK)
    full = N // CHUNK  # compare complete chunks (trailing partial chunk is never routed)
    assert rel_err(got[:, :, :full], want[:, :, :full]) < 1e-2


# --------------------------------------------------------------------------- Stage 1
@pytest.mark.parametrize("gamma", [1.0, 4.0, 16.0])
def test_stage1_routing_support_and_prior(gamma):
    q, k, v, hc = make(N=2048)
    summ = prefill.summarize_chunk(k, hc, CHUNK)
    bmask, prior = prefill.score_blocks(q * gamma, summ, CHUNK, estimate_diag=True, sigma=1e6)
    nch = summ.shape[2]
    got_sup = ref.unpack_bmask(bmask, nch)
    want_sup, want_prior, _ = ref.route(q, summ, CHUNK, scaling_factor=gamma)
    disagree = (got_sup ^ want_sup).double().mean().item()
    # The kernel runs only 3 Halley steps for tau, so a few borderline chunks can flip.
    print(f"gamma={gamma}: support disagreement {disagree:.2e}, "
          f"kernel sparsity {ref.causal_sparsity(got_sup, CHUNK):.3f}, "
          f"exact sparsity {ref.causal_sparsity(want_sup, CHUNK):.3f}")
    assert disagree < 1e-3
    both = got_sup & want_sup
    assert torch.allclose(prior.double()[both], want_prior[both], rtol=1e-3, atol=1e-5)


# --------------------------------------------------------------------------- Stage 2
@pytest.mark.parametrize("sigma", [1e6, 1.0])
def test_stage2_masked_attention(sigma):
    q, k, v, hc = make(N=2048)
    summ = prefill.summarize_chunk(k, hc, CHUNK)
    bmask, prior = prefill.score_blocks(q * 4.0, summ, CHUNK, estimate_diag=True, sigma=sigma)
    got = prefill.full_attn(q, k, v, bmask, CHUNK, None, prior)
    sup = ref.unpack_bmask(bmask, summ.shape[2])
    want = ref.masked_attention(q, k, v, sup, prior.double(), CHUNK)
    assert rel_err(got, want) < 1e-2


def test_stage2_all_ones_mask_equals_dense_causal():
    """With every causal chunk selected and a flat prior, Stage 2 must equal dense causal attention."""
    q, k, v, hc = make(N=2048, kv_structure=False)
    B, Hkv, N = 1, 2, 2048
    nch = N // CHUNK
    n_ints = math.ceil(nch / 32)
    bmask = torch.full((B, Hkv, N, n_ints), -1, dtype=torch.int32, device=DEV)
    prior = torch.ones(B, Hkv, N, nch, device=DEV)
    got = prefill.full_attn(q, k, v, bmask, CHUNK, None, prior)
    want = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True)
    assert rel_err(got, want) < 1e-2


# --------------------------------------------------------------------------- end to end
@pytest.mark.parametrize("gamma", [1.0, 8.0])
def test_prefill_end_to_end(gamma):
    q, k, v, hc = make(N=2048)
    attn = dash_attn(chunk_size=CHUNK, enable_gqa=True, estimate_diagonal=True,
                     scaling_factor=gamma, return_active_blocks=True)
    got, active = attn(q, k, v, hc)
    want, sup, _, _ = ref.dash_attention_prefill(q, k, v, hc, CHUNK, scaling_factor=gamma)
    print(f"gamma={gamma}: rel err {rel_err(got, want):.2e}, "
          f"exact causal sparsity {ref.causal_sparsity(sup, CHUNK):.3f}")
    assert rel_err(got, want) < 2e-2
    # Kernel summaries are bf16 (reference: fp64), so a few borderline chunks can flip end to end.
    # test_stage1_* shows routing itself is exact given identical summaries.
    diff = (active.long() - sup.sum(-1).long()).abs().double().sum()
    rel = float(diff / sup.sum(-1).double().sum())
    print(f"gamma={gamma}: routed-chunk count mismatch {rel:.2e} (relative)")
    assert rel < 5e-3


# --------------------------------------------------------------------------- decode
@pytest.mark.parametrize("N", [2048, 2049, 2100])
def test_decode_matches_prefill_last_row(N):
    """Prefill N-1 tokens, decode token N; must match row N-1 of a prefill over N tokens."""
    q, k, v, hc = make(N=N)
    gamma = 4.0
    attn = dash_attn(chunk_size=CHUNK, enable_gqa=True, estimate_diagonal=True,
                     scaling_factor=gamma, max_chunks=128)
    attn(q[:, :, :-1], k[:, :, :-1], v[:, :, :-1], hc)
    got = attn(q[:, :, -1:], k, v, hc)
    want, _, _, _ = ref.dash_attention_prefill(q, k, v, hc, CHUNK, scaling_factor=gamma)
    assert rel_err(got[:, :, 0], want[:, :, -1]) < 2e-2
