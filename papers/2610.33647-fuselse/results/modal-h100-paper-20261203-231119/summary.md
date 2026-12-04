## NVIDIA H100 80GB HBM3 — torch 2.8.0+cu128, triton 3.4.0

| method | kernels/call | median ms | min–max ms | GB/s (1 read) | max abs err vs fp64 |
|---|---|---|---|---|---|
| eager | 9 | 0.5899 | 0.5873–0.5903 | 445 | 3.25e-07 |
| fuselse | 1 | 0.0919 | 0.0918–0.0921 | 2858 | 3.29e-06 |
| fuselse_robust | 1 | 0.1207 | 0.1203–0.1208 | 2176 | 3.29e-06 |
| triton_online | 1 | 0.0962 | 0.0961–0.0963 | 2731 | 3.21e-07 |
| torch_sum | 1 | 0.0903 | 0.0901–0.0904 | 2910 | – |
| compile | 1 | 0.1672 | 0.1672–0.1673 | 1571 | 3.21e-07 |
| compile_max_autotune | 1 | 0.1672 | 0.1670–0.1674 | 1571 | 3.21e-07 |
| jax_xla | n/a | 0.1776 | 0.1769–0.1838 | 1479 | 3.30e-07 |

Speedups: fuselse_vs_compile = 1.819, fuselse_robust_vs_compile = 1.385, triton_online_vs_compile = 1.738, compile_max_autotune_vs_compile = 1.0, eager_vs_compile = 0.283, jax_xla_vs_compile = 0.941, fuselse_vs_compile_per_seed_range = [1.8155070136789548, 1.820569397205347], fuselse_vs_best_compile = 1.819, fuselse_vs_eager = 6.418, fuselse_vs_jax_xla = 1.932, triton_online_vs_jax_xla = 1.846
