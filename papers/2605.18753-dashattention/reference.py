"""Plain-PyTorch reference for DashAttention inference (paper Sec. 3, Eqs. 3-10).

Written from the paper's equations, not from the Triton kernels, so the kernels can be checked
against it. Everything runs in float64 and is O(N * n_chunks) memory, so keep N small (<= ~4K).

Shapes follow the authors' API: q [B, Hq, N, D], k/v [B, Hkv, N, D], head_cls [Hkv, D].
"""

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party" / "dash_attention"))

ALPHA = 1.5  # entmax alpha used at inference (paper App. B.1)


def summarize_chunks(k: torch.Tensor, head_cls: torch.Tensor, chunk: int) -> torch.Tensor:
    """Stage 0 (Eq. 3): per chunk, softmax(head_cls . k / sqrt(D)) weighted sum of the chunk's keys.

    Returns [B, Hkv, ceil(N/chunk), D]. A trailing partial chunk is zero-padded like the kernel does
    (it is never routed to, because routing only looks at chunks strictly before the query's chunk).
    """
    B, H, N, D = k.shape
    nch = math.ceil(N / chunk)
    kp = torch.zeros(B, H, nch * chunk, D, dtype=torch.float64, device=k.device)
    kp[:, :, :N] = k.double()
    kp = kp.view(B, H, nch, chunk, D)
    s = torch.einsum("hd,bhctd->bhct", head_cls.double(), kp) / math.sqrt(D)
    return torch.einsum("bhct,bhctd->bhcd", s.softmax(-1), kp)


def entmax15_tau(x: torch.Tensor, valid: torch.Tensor, iters: int = 100) -> torch.Tensor:
    """Exact threshold of 1.5-entmax via bisection: sum_j [x_j - tau]_+^2 = 1 over valid entries.

    x already includes the (alpha-1) = 0.5 factor. tau lies in [max-1, max]. Rows with no valid
    entry get tau = +inf (empty support).
    """
    neg = torch.finfo(x.dtype).min
    xm = torch.where(valid, x, neg)
    mx = xm.max(-1, keepdim=True).values
    lo, hi = mx - 1.0, mx.clone()
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        f = (torch.clamp(xm - t, min=0) ** 2).sum(-1, keepdim=True) - 1.0
        lo = torch.where(f > 0, t, lo)
        hi = torch.where(f > 0, hi, t)
    tau = 0.5 * (lo + hi)
    return torch.where(valid.any(-1, keepdim=True), tau, torch.full_like(tau, float("inf")))


def route(q, chunk_summ, chunk, scaling_factor=1.0, sigma=1e6, estimate_diag=True):
    """Stage 1 (Eqs. 2, 4, 8-10 as implemented): entmax routing, GQA mean, prior.

    Returns
      support [B, Hkv, N, nch] bool  (routed chunks + the query's own diagonal chunk)
      prior   [B, Hkv, N, nch] f64   (multiplicative prior; Stage 2 adds log(prior) to logits)
      probs   [B, Hkv, N, nch] f64   (GQA-mean entmax probabilities, for diagnostics)
    """
    B, Hq, N, D = q.shape
    Hkv, nch = chunk_summ.shape[1], chunk_summ.shape[2]
    G = Hq // Hkv
    ks = chunk_summ.double().repeat_interleave(G, dim=1)
    z = torch.einsum("bhnd,bhcd->bhnc", (q.double() * scaling_factor), ks) / math.sqrt(D)
    qc = torch.arange(N, device=q.device) // chunk
    cidx = torch.arange(nch, device=q.device)
    valid = (cidx[None, :] < qc[:, None]).expand(B, Hq, N, nch)
    x = (ALPHA - 1.0) * z
    tau = entmax15_tau(x, valid)
    p = torch.where(valid, torch.clamp(x - tau, min=0) ** 2, 0.0)
    mp = p.view(B, Hkv, G, N, nch).mean(2)
    diag = (cidx[None, :] == qc[:, None]).expand(B, Hkv, N, nch)
    support = (mp > 0) | diag
    if estimate_diag:
        pos = mp > 1e-20
        logp = torch.where(pos, mp.clamp_min(1e-300).log(), 0.0)
        npos = pos.sum(-1, keepdim=True)
        log_g = logp.sum(-1, keepdim=True) / npos.clamp_min(1)
        prior = torch.where(pos, torch.exp((logp - log_g) / sigma), 0.0)
        prior = torch.where(npos == 0, 0.0, prior)
        prior = torch.where(diag, 1.0, prior)
    else:
        prior = torch.where(diag, 1.0, mp)
    return support, prior, mp


def masked_attention(q, k, v, support, prior, chunk):
    """Stage 2 (Eqs. 6-7): causal softmax over tokens in supported chunks, plus log-prior bias."""
    B, Hq, N, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    tok_chunk = torch.arange(N, device=q.device) // chunk
    sup_tok = support[..., tok_chunk]  # [B, Hkv, N, N]
    bias_tok = prior[..., tok_chunk].clamp_min(0).log()  # log 0 = -inf removes the token
    causal = torch.ones(N, N, dtype=torch.bool, device=q.device).tril()
    allowed = sup_tok & causal
    bias = torch.where(allowed, bias_tok, float("-inf")).repeat_interleave(G, dim=1)
    kk = k.double().repeat_interleave(G, dim=1)
    vv = v.double().repeat_interleave(G, dim=1)
    logits = q.double() @ kk.transpose(-1, -2) / math.sqrt(D) + bias
    return logits.softmax(-1) @ vv


def dash_attention_prefill(q, k, v, head_cls, chunk, scaling_factor=1.0, sigma=1e6, estimate_diag=True):
    summ = summarize_chunks(k, head_cls, chunk)
    support, prior, mp = route(q, summ, chunk, scaling_factor, sigma, estimate_diag)
    return masked_attention(q, k, v, support, prior, chunk), support, prior, mp


def unpack_bmask(bmask: torch.Tensor, nch: int) -> torch.Tensor:
    """[..., n_ints] int32 bit-packed (LSB = chunk 0) -> [..., nch] bool."""
    bits = torch.arange(32, device=bmask.device, dtype=torch.int64)
    b = (bmask.to(torch.int64)[..., None] >> bits) & 1
    return b.flatten(-2)[..., :nch].bool()


def causal_sparsity(support: torch.Tensor, chunk: int) -> float:
    """Fraction of causally-available past chunks NOT routed (diagonal excluded), averaged over queries."""
    N, nch = support.shape[-2], support.shape[-1]
    qc = torch.arange(N, device=support.device) // chunk
    past = torch.arange(nch, device=support.device)[None, :] < qc[:, None]
    routed = (support & past).sum(-1).double()
    avail = past.sum(-1).double()
    keep = avail > 0
    return float(1.0 - (routed[..., keep] / avail[keep]).mean())
