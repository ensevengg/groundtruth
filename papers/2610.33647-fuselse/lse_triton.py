"""Independent single-pass log-sum-exp in Triton (our ablation, not the paper's kernel).

The paper's FuseLSE folds a row with the pairwise identity
    LSE(a, b) = max(a, b) + log(1 + exp(-|a - b|))        (1 exp + 1 log per element)

Here we use the "online" form from online softmax instead: every lane keeps a running
max `m` and a running sum `s = sum(exp(x_i - m))`. A new element x updates it with ONE exp:
    e = exp(-|x - m|)
    x >  m:  s = s * e + 1,  m = x      (old sum rescaled to the new max)
    x <= m:  s = s + e
and the row's answer is m + log(s), so there is a single log per row instead of per element.

Both forms read the input from HBM exactly once. If this kernel is as fast as FuseLSE,
the speedup over torch.compile comes from the single pass (the memory wall), not from
the specific pairwise formula.
"""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (1024, 2048, 4096)
        for w in (4, 8)
    ],
    key=["N"],
)
@triton.jit
def _lse_online_kernel(x_ptr, out_ptr, N, stride_row, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    offs = tl.arange(0, BLOCK)

    m = tl.full([BLOCK], float("-inf"), tl.float32)  # running max, one per lane
    s = tl.zeros([BLOCK], tl.float32)  # running sum of exp(x - m), one per lane
    for start in range(0, N, BLOCK):
        idx = start + offs
        x = tl.load(base + idx, mask=idx < N, other=float("-inf"))
        e = tl.exp(-tl.abs(x - m))
        s_new = tl.where(x > m, s * e + 1.0, s + e)
        # -inf contributes exp(-inf) = 0; this also skips the masked tail and avoids
        # the NaN from (-inf) - (-inf) while a lane has seen nothing yet.
        s = tl.where(x == float("-inf"), s, s_new)
        m = tl.maximum(m, x)

    # Combine the BLOCK lanes: rescale each lane's sum to the row max.
    m_row = tl.max(m, axis=0)
    scale = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_row))
    s_row = tl.sum(s * scale, axis=0)
    tl.store(out_ptr + row, m_row + tl.log(s_row))


def lse_triton(x: torch.Tensor) -> torch.Tensor:
    """logsumexp over the last dim of a 2-D float32 CUDA tensor."""
    assert x.is_cuda and x.dtype == torch.float32 and x.dim() == 2
    x = x.contiguous()
    B, N = x.shape
    out = torch.empty(B, device=x.device, dtype=torch.float32)
    _lse_online_kernel[(B,)](x, out, N, x.stride(0))
    return out
