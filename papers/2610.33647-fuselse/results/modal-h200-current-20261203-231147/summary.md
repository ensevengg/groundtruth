## NVIDIA H200 — torch 2.14.1+cu130, triton 3.8.0

| method | kernels/call | median ms | min–max ms | GB/s (1 read) | max abs err vs fp64 |
|---|---|---|---|---|---|
| eager | 9 | 0.4607 | 0.4591–0.4608 | 570 | 3.54e-07 |
| fuselse | 1 | 0.0674 | 0.0673–0.0675 | 3897 | 3.29e-06 |
| fuselse_robust | 1 | 0.1141 | 0.1140–0.1142 | 2302 | 3.29e-06 |
| triton_online | 1 | 0.0667 | 0.0667–0.0668 | 3938 | 3.21e-07 |
| torch_sum | 1 | 0.0656 | 0.0655–0.0657 | 4006 | – |
| compile | 1 | 0.1208 | 0.1207–0.1209 | 2174 | 3.07e-07 |
| compile_max_autotune | 1 | 0.1110 | 0.1109–0.1110 | 2367 | 3.07e-07 |
| jax_xla | n/a | 0.1290 | 0.1284–0.1323 | 2036 | 3.30e-07 |

Speedups: fuselse_vs_compile = 1.793, fuselse_robust_vs_compile = 1.059, triton_online_vs_compile = 1.812, compile_max_autotune_vs_compile = 1.089, eager_vs_compile = 0.262, jax_xla_vs_compile = 0.937, fuselse_vs_compile_per_seed_range = [1.788868683849919, 1.795786158075132], fuselse_vs_best_compile = 1.646, fuselse_vs_eager = 6.835, fuselse_vs_jax_xla = 1.914, triton_online_vs_jax_xla = 1.934
