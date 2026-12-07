"""Baselines for Table 5: dense FlashAttention-3, InfLLMv2 (official CUDA kernels), NSA (open-source Triton).

Every factory takes q/k/v in the authors' DashAttention layout ([B, H, N, D]), does all layout
conversion and static metadata (cu_seqlens, query-block indices, cached compressed keys for decode)
OUTSIDE the returned closure, and returns a zero-arg closure that runs only what a real attention
call would run. That gives each baseline its best case.

What is inside each timed closure (paper App. B.2 says it times "the attention kernels themselves"):

  InfLLMv2 prefill  compress K (mean pool, kernel 32 / stride 16) -> stage-1 scores (CUDA)
                    -> max-pool to 64-token blocks (CUDA) -> top-k + sort -> sparse attention (CUDA)
  InfLLMv2 decode   stage-1 scores vs cached compressed K -> max-pool -> top-k -> sparse attention
  NSA prefill       avg-pool compress K,V -> compressed attention + top-k (Triton) -> top-k sparse attention (Triton)
  NSA decode        compressed attention decode + top-k (torch) -> top-k sparse attention decode (Triton)

The selection pipeline mirrors the authors' own InfLLMv2 integration
(fasa-org/dash-attention benchmarks/performance/tools/infllmv2/modeling_llama_long_infllmv2.py:
kernel_size 32, kernel_stride 16, block 64; see INIT_BLOCKS/LOCAL_BLOCKS below for forced blocks).
NSA's sliding-window branch and gating are NOT included (only makes NSA cheaper here).
"""

import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "third_party" / "nsa_triton"))

KERNEL_SIZE, KERNEL_STRIDE, BLOCK = 32, 16, 64
# Forced blocks (sink + local window). The authors' *model* uses local_blocks = 1024/64 = 16, but in the
# kernel benchmark top-k can be as small as 16 (16K, s=93.75%), which NSA rejects (init+local > topk).
# We use both libraries' function defaults (init 1, local 2). Forced blocks change WHICH blocks are
# attended, not how many, so they don't change the cost being timed.
INIT_BLOCKS, LOCAL_BLOCKS = 1, 2


def topk_for(N: int, s: float, block: int = BLOCK) -> int:
    """Paper: top-k = (1 - s) * N / 64."""
    return max(1, round((1 - s) * N / block))


def _bhnd_to_thd(x):  # [B, H, N, D] -> [B*N, H, D]
    B, H, N, D = x.shape
    return x.transpose(1, 2).reshape(B * N, H, D).contiguous()


# --------------------------------------------------------------------------- FA3
_FA3 = None


def load_fa3():
    """FlashAttention-3 (Hopper) prebuilt from the HF kernels hub. Raises if unavailable."""
    global _FA3
    if _FA3 is None:
        from kernels import get_kernel
        _FA3 = get_kernel("kernels-community/flash-attn3", version=2)
    return _FA3


def _fa3_out(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def fa3_prefill(q, k, v):
    fa3 = load_fa3()
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))  # [B, N, H, D]
    return lambda: _fa3_out(fa3.flash_attn_func(qt, kt, vt, causal=True))


def fa3_decode(q, k, v):
    fa3 = load_fa3()
    qt, kt, vt = (x.transpose(1, 2).contiguous() for x in (q, k, v))  # q: [B, 1, Hq, D]
    return lambda: _fa3_out(fa3.flash_attn_func(qt, kt, vt, causal=False))


# --------------------------------------------------------------------------- InfLLMv2
def _compress_k_mean(k_thd, N, B):
    """InfLLMv2 CompressK (authors' code): mean over windows of 32 keys every 16 tokens."""
    n_win = (N - KERNEL_SIZE) // KERNEL_STRIDE + 1
    starts = torch.arange(n_win, device=k_thd.device) * KERNEL_STRIDE
    idx = (starts[:, None] + torch.arange(KERNEL_SIZE, device=k_thd.device)[None, :])  # [n_win, 32]
    idx = (idx[None] + (torch.arange(B, device=k_thd.device) * N)[:, None, None]).reshape(-1)
    H, D = k_thd.shape[1], k_thd.shape[2]
    return k_thd.index_select(0, idx).view(B * n_win, KERNEL_SIZE, H, D).mean(1), n_win


def infllmv2_prefill(q, k, v, topk):
    from infllm_v2 import infllmv2_attn_stage1, infllmv2_attn_varlen_func, max_pooling_1d_varlen
    B, Hq, N, D = q.shape
    qt, kt, vt = _bhnd_to_thd(q), _bhnd_to_thd(k), _bhnd_to_thd(v)
    dev = q.device
    cu = torch.arange(B + 1, device=dev, dtype=torch.int32) * N
    n_win = (N - KERNEL_SIZE) // KERNEL_STRIDE + 1
    cu_c = torch.arange(B + 1, device=dev, dtype=torch.int32) * n_win
    cache0 = torch.zeros(B, dtype=torch.int32, device=dev)
    q_idx = (torch.arange(N, device=dev) // BLOCK).repeat(B)  # [B*N]
    n_blocks = math.ceil(N / BLOCK)
    kk = min(topk, n_blocks)

    def run():
        ck, _ = _compress_k_mean(kt, N, B)
        score = infllmv2_attn_stage1(qt, ck, ck, cu_seqlens_q=cu, cu_seqlens_k=cu_c, cu_seqlens_v=cu_c,
                                     max_seqlen_q=N, max_seqlen_k=n_win, causal=True)
        score = score[:, : q_idx.shape[0], :]
        bs = max_pooling_1d_varlen(score.contiguous(), cu, cu_c, cache0, N, n_win,
                                   local_blocks=LOCAL_BLOCKS, init_blocks=INIT_BLOCKS,
                                   block_size=BLOCK, stride=KERNEL_STRIDE)
        idx = bs.topk(min(kk, bs.shape[-1]), dim=-1).indices.sort(-1).values
        idx[idx > q_idx[None, :, None]] = -1
        idx = idx.to(torch.int32)
        return infllmv2_attn_varlen_func(qt, kt, vt, cu, cu, N, N, causal=True, topk_idx=idx)
    return run


def infllmv2_decode(q, k, v, topk):
    """Decode at KV length N (the new token is the last one). Compressed K is a cache: built once, outside timing."""
    from infllm_v2 import infllmv2_attn_stage1, infllmv2_attn_varlen_func, max_pooling_1d_varlen
    B, Hq, _, D = q.shape
    N = k.shape[2]
    dev = q.device
    qt = q[:, :, 0].contiguous()  # [B, Hq, D] (total_q = B)
    kt, vt = _bhnd_to_thd(k), _bhnd_to_thd(v)
    cu_q = torch.arange(B + 1, device=dev, dtype=torch.int32)
    cu_k = torch.arange(B + 1, device=dev, dtype=torch.int32) * N
    ck, n_win = _compress_k_mean(kt, N, B)
    cu_c = torch.arange(B + 1, device=dev, dtype=torch.int32) * n_win
    cache_lens = torch.full((B,), N - 1, dtype=torch.int32, device=dev)
    q_idx = cache_lens // BLOCK
    n_blocks = math.ceil(N / BLOCK)
    kk = min(topk, n_blocks)

    def run():
        score = infllmv2_attn_stage1(qt, ck, ck, cu_seqlens_q=cu_q, cu_seqlens_k=cu_c, cu_seqlens_v=cu_c,
                                     max_seqlen_q=1, max_seqlen_k=n_win, causal=False)
        score = score[:, :B, :]
        bs = max_pooling_1d_varlen(score.contiguous(), cu_q, cu_c, cache_lens, 1, n_win,
                                   local_blocks=LOCAL_BLOCKS, init_blocks=INIT_BLOCKS,
                                   block_size=BLOCK, stride=KERNEL_STRIDE)
        idx = bs.topk(min(kk, bs.shape[-1]), dim=-1).indices.sort(-1).values
        idx[idx > q_idx[None, :, None]] = -1
        idx = idx.to(torch.int32)
        return infllmv2_attn_varlen_func(qt, kt, vt, cu_q, cu_k, 1, N, causal=False, topk_idx=idx)
    return run


# --------------------------------------------------------------------------- NSA
def nsa_prefill(q, k, v, topk):
    from native_sparse_attention.ops import avgpool_compress, compressed_attention, topk_sparse_attention
    B, Hq, N, D = q.shape
    qt, kt, vt = _bhnd_to_thd(q), _bhnd_to_thd(k), _bhnd_to_thd(v)
    cu = torch.arange(B + 1, device=q.device, dtype=torch.int32) * N
    n_win = (N - KERNEL_SIZE) // KERNEL_STRIDE + 1

    def run():
        ck, cu_c = avgpool_compress(kt, None, cu, KERNEL_SIZE, KERNEL_STRIDE)
        cv, _ = avgpool_compress(vt, None, cu, KERNEL_SIZE, KERNEL_STRIDE)
        _, idx = compressed_attention(qt, ck, cv, KERNEL_SIZE, KERNEL_STRIDE, BLOCK, topk, cu, cu_c,
                                      N, n_win, init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS)
        return topk_sparse_attention(qt, kt, vt, idx, BLOCK, cu)
    return run


def nsa_decode(q, k, v, topk):
    from native_sparse_attention.ops import (avgpool_compress, compressed_attention_decode,
                                             topk_sparse_attention_decode)
    B, Hq, _, D = q.shape
    N = k.shape[2]
    dev = q.device
    qd = q[:, :, 0].contiguous()                       # [B, Hq, D]
    kb, vb = (x.transpose(1, 2).contiguous() for x in (k, v))  # [B, N, Hkv, D]
    seqlens = torch.full((B,), N, dtype=torch.int32, device=dev)
    cu = torch.arange(B + 1, device=dev, dtype=torch.int32) * N
    ck, cu_c = avgpool_compress(_bhnd_to_thd(k), None, cu, KERNEL_SIZE, KERNEL_STRIDE)  # cache, built once
    cv, _ = avgpool_compress(_bhnd_to_thd(v), None, cu, KERNEL_SIZE, KERNEL_STRIDE)
    n_win = int(cu_c[1] - cu_c[0])
    ckb = ck.view(B, n_win, *ck.shape[1:])
    cvb = cv.view(B, n_win, *cv.shape[1:])
    cseq = torch.full((B,), n_win, dtype=torch.int32, device=dev)

    def run():
        _, idx = compressed_attention_decode(qd, ckb, cvb, seqlens, cseq, KERNEL_SIZE, KERNEL_STRIDE,
                                             BLOCK, topk, init_blocks=INIT_BLOCKS, local_blocks=LOCAL_BLOCKS)
        return topk_sparse_attention_decode(qd, kb, vb, idx, BLOCK, seqlens)
    return run


PREFILL = {"fa3": fa3_prefill, "infllmv2": infllmv2_prefill, "nsa": nsa_prefill}
DECODE = {"fa3": fa3_decode, "infllmv2": infllmv2_decode, "nsa": nsa_decode}
