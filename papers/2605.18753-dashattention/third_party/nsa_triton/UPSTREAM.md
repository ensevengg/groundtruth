# Upstream

Vendored from https://github.com/XunhaoLai/native-sparse-attention-triton (Apache-2.0, see LICENSE),
the open-source NSA Triton implementation the DashAttention paper uses as its NSA baseline (Sec. 5.2, footnote 2).

- Commit: `9bea856c911ebf263be88d797fb28458f82f1d94`
- Kept: `native_sparse_attention/ops/` only (unmodified). The package `__init__.py` is replaced by an
  empty file so importing `ops` does not pull in the model/module code, which needs `flash-attn` and
  `transformers`. The ops themselves only need `einops`.
