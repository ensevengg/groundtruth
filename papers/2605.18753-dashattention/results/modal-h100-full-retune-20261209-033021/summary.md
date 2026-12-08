# Table 5 reproduction: NVIDIA H200 vs paper (GH200)

torch 2.10.0+cu130, triton 3.6.0, CUDA 13.0, bf16, Hq=32 / Hkv=2 / D=128, chunk 64. Dense baseline: FlashAttention-3 (`fa3`). Every kernel wrapped in torch.compile and timed with `triton.testing.do_bench`; 5 independent do_bench calls per cell, median reported ; Triton autotune + torch.compile state reset before every cell (`--retune`).

Each cell: our median time, then **(our speedup over FlashAttention-3)**, then the paper's speedup for the same cell. Speedup > 1x means faster than the dense baseline.


## Prefill (batch 1)


### Prefill, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.2 ms | 12.9 ms | 52.1 ms | 119.8 ms |
| **DashAttention** (all 3 stages, paper setup) | 8.2 ms (0.39x) · paper 1.34x | 32.4 ms (0.40x) · paper 1.39x | 129.1 ms (0.40x) · paper 1.55x | 299.9 ms (0.40x) · paper 1.63x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 7.1 ms (0.46x) | 28.1 ms (0.46x) | 113.7 ms (0.46x) | 261.3 ms (0.46x) |
| **InfLLMv2** | 8.9 ms (0.36x) · paper 0.96x | 33.0 ms (0.39x) · paper 1.04x | 131.6 ms (0.40x) · paper 1.01x | 296.8 ms (0.40x) · paper 1.04x |
| **NSA** (Native Sparse Attention) | 10.8 ms (0.30x) · paper 0.71x | 39.4 ms (0.33x) · paper 0.76x | 158.4 ms (0.33x) · paper 0.82x | 367.9 ms (0.33x) · paper 0.82x |

### Prefill, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.2 ms | 12.9 ms | 52.1 ms | 119.8 ms |
| **DashAttention** (all 3 stages, paper setup) | 5.2 ms (0.62x) · paper 2.09x | 19.9 ms (0.65x) · paper 2.11x | 78.8 ms (0.66x) · paper 2.28x | 182.2 ms (0.66x) · paper 2.34x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 4.0 ms (0.81x) | 15.6 ms (0.83x) | 61.9 ms (0.84x) | 143.4 ms (0.84x) |
| **InfLLMv2** | 5.7 ms (0.57x) · paper 1.63x | 21.7 ms (0.59x) · paper 1.67x | 80.6 ms (0.65x) · paper 1.77x | 186.4 ms (0.64x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 6.8 ms (0.48x) · paper 1.23x | 25.1 ms (0.51x) · paper 1.25x | 93.9 ms (0.56x) · paper 1.33x | 218.9 ms (0.55x) · paper 1.31x |

### Prefill, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.2 ms | 12.9 ms | 52.1 ms | 119.8 ms |
| **DashAttention** (all 3 stages, paper setup) | 3.6 ms (0.91x) · paper 2.87x | 13.3 ms (0.97x) · paper 2.94x | 51.9 ms (**1.01x**) · paper 3.02x | 118.5 ms (**1.01x**) · paper 3.09x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 2.4 ms (**1.36x**) | 8.9 ms (**1.44x**) | 35.0 ms (**1.49x**) | 79.0 ms (**1.52x**) |
| **InfLLMv2** | 4.2 ms (0.78x) · paper 2.40x | 14.4 ms (0.90x) · paper 2.78x | 54.4 ms (0.96x) · paper 2.86x | 118.9 ms (**1.01x**) · paper 3.06x |
| **NSA** (Native Sparse Attention) | 4.9 ms (0.66x) · paper 1.91x | 15.6 ms (0.83x) · paper 2.19x | 60.0 ms (0.87x) · paper 2.24x | 131.8 ms (0.91x) · paper 2.32x |

### Prefill: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 1.08x / 1.40x | 1.02x / 1.34x | 1.02x / 1.53x | 0.99x / 1.57x |
| 87.5% | 1.10x / 1.28x | 1.09x / 1.26x | 1.02x / 1.29x | 1.02x / 1.35x |
| 93.75% | 1.17x / 1.20x | 1.08x / 1.06x | 1.05x / 1.06x | 1.00x / 1.01x |

## Decode (batch 24, one new token)


### Decode, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.184 ms | 0.354 ms | 0.697 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.135 ms (**1.36x**) · paper 1.54x | 0.239 ms (**1.48x**) · paper 1.69x | 0.460 ms (**1.52x**) · paper 1.97x | 0.660 ms (**1.58x**) · paper 1.96x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.107 ms (**1.73x**) | 0.189 ms (**1.87x**) | 0.367 ms (**1.90x**) | 0.525 ms (**1.98x**) |
| **InfLLMv2** | 0.591 ms (0.31x) · paper 1.20x | 0.621 ms (0.57x) · paper 1.46x | 0.918 ms (0.76x) · paper 1.59x | 1.2 ms (0.88x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 0.391 ms (0.47x) · paper 0.40x | 0.438 ms (0.81x) · paper 0.57x | 0.796 ms (0.88x) · paper 0.71x | 0.860 ms (**1.21x**) · paper 0.80x |

### Decode, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.184 ms | 0.354 ms | 0.697 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.102 ms (**1.81x**) · paper 1.67x | 0.168 ms (**2.11x**) · paper 2.26x | 0.301 ms (**2.32x**) · paper 2.69x | 0.429 ms (**2.43x**) · paper 2.72x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.074 ms (**2.50x**) | 0.117 ms (**3.02x**) | 0.207 ms (**3.36x**) | 0.294 ms (**3.53x**) |
| **InfLLMv2** | 0.483 ms (0.38x) · paper 1.43x | 0.530 ms (0.67x) · paper 1.85x | 0.723 ms (0.96x) · paper 2.28x | 0.878 ms (**1.19x**) · paper 2.38x |
| **NSA** (Native Sparse Attention) | 0.410 ms (0.45x) · paper 0.43x | 0.399 ms (0.89x) · paper 0.65x | 0.646 ms (**1.08x**) · paper 0.95x | 0.613 ms (**1.70x**) · paper 1.04x |

### Decode, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.184 ms | 0.354 ms | 0.697 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.076 ms (**2.41x**) · paper 1.93x | 0.127 ms (**2.79x**) · paper 2.69x | 0.221 ms (**3.16x**) · paper 3.27x | 0.311 ms (**3.34x**) · paper 3.36x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.047 ms (**3.95x**) | 0.077 ms (**4.61x**) | 0.127 ms (**5.51x**) | 0.175 ms (**5.96x**) |
| **InfLLMv2** | 0.484 ms (0.38x) · paper 1.73x | 0.497 ms (0.71x) · paper 2.29x | 0.635 ms (**1.10x**) · paper 2.92x | 0.740 ms (**1.41x**) · paper 3.10x |
| **NSA** (Native Sparse Attention) | 0.395 ms (0.47x) · paper 0.46x | 0.394 ms (0.90x) · paper 0.73x | 0.584 ms (**1.19x**) · paper 1.12x | 0.514 ms (**2.02x**) · paper 1.34x |

### Decode: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 4.37x / 1.28x | 2.60x / 1.16x | 2.00x / 1.24x | 1.79x / 1.13x |
| 87.5% | 4.74x / 1.17x | 3.17x / 1.22x | 2.40x / 1.18x | 2.05x / 1.14x |
| 93.75% | 6.33x / 1.12x | 3.91x / 1.17x | 2.87x / 1.12x | 2.38x / 1.08x |

## Falsification criterion (claim card)

> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

- DashAttention prefill speedup over FA3 at 75%, N=16K..96K: [0.393, 0.397, 0.404, 0.399]
- DashAttention prefill speedup over InfLLMv2 at 75%, N=16K..96K: [1.077, 1.017, 1.019, 0.989]
- Any prefill 75% cell below 1.2x FA3: **True**
- Any prefill 75% cell within 10% of InfLLMv2: **True**
- InfLLMv2 matches/beats DashAttention in any decode cell: **False**

Note: 24 cells fell back from torch.compile to eager (InfLLMv2's C++ ops are not traceable by torch.compile); those cells are timed eagerly.
