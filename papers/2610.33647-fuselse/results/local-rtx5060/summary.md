## NVIDIA GeForce RTX 5060 Laptop GPU — torch 2.14.1+cu130, triton 3.8.0

| method | kernels/call | median ms | min–max ms | GB/s (1 read) | max abs err vs fp64 |
|---|---|---|---|---|---|
| eager | 9 | 4.4690 | 4.4401–4.4947 | 59 | 3.38e-07 |
| fuselse | 1 | 0.6972 | 0.6967–0.7125 | 377 | 3.36e-06 |
| fuselse_robust | 1 | 0.7228 | 0.7212–0.7327 | 363 | 3.36e-06 |
| triton_online | 1 | 0.6969 | 0.6964–0.7308 | 377 | 3.36e-07 |
| torch_sum | 1 | 0.6956 | 0.6954–0.7588 | 378 | – |
| compile | 1 | 1.1743 | 1.1736–1.2165 | 224 | 3.38e-07 |
| compile_max_autotune | 1 | 1.2855 | 1.2852–1.2864 | 204 | 3.38e-07 |

Speedups: fuselse_vs_compile = 1.684, fuselse_robust_vs_compile = 1.625, triton_online_vs_compile = 1.685, compile_max_autotune_vs_compile = 0.914, eager_vs_compile = 0.263, fuselse_vs_compile_per_seed_range = [1.6651410217827567, 1.707283472386806], fuselse_vs_best_compile = 1.684, fuselse_vs_eager = 6.41
