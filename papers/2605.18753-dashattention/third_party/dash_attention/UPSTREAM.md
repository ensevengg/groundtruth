# Upstream

Vendored from https://github.com/fasa-org/dash-attention (BSD-3-Clause, see LICENSE).

- Commit: `5e1c55124cd1645b5234a1af12866b7b5f8bfa2e` (2026-05-21)
- Kept: `dash_attn/`, `test/`, `example/`, `LICENSE`, `README.md`, `pyproject.toml`
- Dropped: `benchmarks/` (RULER/HELMET harnesses and HF modeling patches; not needed for the Table 5 kernel-speed claim)
- Kernel sources are unmodified except ONE patch (see below). Upstream `pyproject.toml` pins torch 2.6 / triton 3.2; we do not
  install it as a package and instead put this directory on `sys.path`, running it on the paper's
  efficiency stack (torch 2.10.0, triton 3.6.0).

## Patch: int64 offsets in prefill Stage 1 (`patches/dash_attn-int64-stage1-offsets.patch`)

The upstream prefill routing kernel (`_entmax_prefill_kernel`) indexes a `[B, Hq, N, N/64]` fp32
score tensor with int32 offsets. At the paper's largest context (N = 96K, Hq = 32) that tensor has
4.8e9 elements, the offset overflows, and the kernel faults with "CUDA error: an illegal memory
access" on H100 (log: `results/modal-h100-diag-default-20261207-191109/run.log`). N <= 64K fits.
The patch casts the pointer offsets to int64. It changes no arithmetic; `tests/test_correctness.py`
still passes against the reference, and timing differences at N <= 64K are within noise
(compare to the unpatched smoke run). Without it, the 96K prefill column of Table 5 can't be measured
with the released code at all.
