## NVIDIA H100 80GB HBM3 — torch 2.14.1+cu130, triton 3.8.0

| method | kernels/call | median ms | min–max ms | GB/s (1 read) | max abs err vs fp64 |
|---|---|---|---|---|---|
| eager | 9 | 0.5897 | 0.5895–0.5898 | 445 | 3.54e-07 |
| fuselse | 1 | 0.0915 | 0.0914–0.0915 | 2871 | 3.29e-06 |
| fuselse_robust | 1 | 0.1206 | 0.1205–0.1208 | 2178 | 3.29e-06 |
| triton_online | 1 | 0.0913 | 0.0910–0.0914 | 2878 | 3.21e-07 |
| torch_sum | 1 | 0.0900 | 0.0899–0.0901 | 2919 | – |
| compile | 1 | 0.1670 | 0.1668–0.1671 | 1573 | 3.07e-07 |
| compile_max_autotune | 1 | 0.1552 | 0.1552–0.1553 | 1692 | 3.07e-07 |
| jax_xla | n/a | 0.1769 | 0.1765–0.1831 | 1485 | 3.30e-07 |

Speedups: fuselse_vs_compile = 1.825, fuselse_robust_vs_compile = 1.385, triton_online_vs_compile = 1.83, compile_max_autotune_vs_compile = 1.076, eager_vs_compile = 0.283, jax_xla_vs_compile = 0.944, fuselse_vs_compile_per_seed_range = [1.8241408851835186, 1.8272279863636522], fuselse_vs_best_compile = 1.697, fuselse_vs_eager = 6.445, fuselse_vs_jax_xla = 1.934, triton_online_vs_jax_xla = 1.939
