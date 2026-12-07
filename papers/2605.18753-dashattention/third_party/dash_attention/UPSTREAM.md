# Upstream

Vendored from https://github.com/fasa-org/dash-attention (BSD-3-Clause, see LICENSE).

- Commit: `5e1c55124cd1645b5234a1af12866b7b5f8bfa2e` (2026-05-21)
- Kept: `dash_attn/`, `test/`, `example/`, `LICENSE`, `README.md`, `pyproject.toml`
- Dropped: `benchmarks/` (RULER/HELMET harnesses and HF modeling patches; not needed for the Table 5 kernel-speed claim)
- Kernel sources are unmodified. Upstream `pyproject.toml` pins torch 2.6 / triton 3.2; we do not
  install it as a package and instead put this directory on `sys.path`, running it on the paper's
  efficiency stack (torch 2.10.0, triton 3.6.0).
