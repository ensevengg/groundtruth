# Table 5 reproduction: NVIDIA H100 80GB HBM3 vs paper (GH200)

torch 2.10.0+cu130, triton 3.6.0, CUDA 13.0, bf16, Hq=32 / Hkv=2 / D=128, chunk 64. Dense baseline: FlashAttention-3 (`fa3`). Every kernel wrapped in torch.compile and timed with `triton.testing.do_bench`; 5 independent do_bench calls per cell, median reported.

Each cell: our median time, then **(our speedup over FlashAttention-3)**, then the paper's speedup for the same cell. Speedup > 1x means faster than the dense baseline.


## Prefill (batch 1)


### Prefill, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.1 ms | 12.3 ms | 49.5 ms | 116.2 ms |
| **DashAttention** (all 3 stages, paper setup) | 9.0 ms (0.34x) · paper 1.34x | 36.5 ms (0.34x) · paper 1.39x | 147.2 ms (0.34x) · paper 1.55x | 336.8 ms (0.35x) · paper 1.63x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 7.5 ms (0.41x) | 30.7 ms (0.40x) | 124.7 ms (0.40x) | 287.0 ms (0.40x) |
| **InfLLMv2** | 9.9 ms (0.31x) · paper 0.96x | 37.4 ms (0.33x) · paper 1.04x | 150.6 ms (0.33x) · paper 1.01x | 340.1 ms (0.34x) · paper 1.04x |
| **NSA** (Native Sparse Attention) | 11.1 ms (0.28x) · paper 0.71x | 39.6 ms (0.31x) · paper 0.76x | 164.8 ms (0.30x) · paper 0.82x | 403.9 ms (0.29x) · paper 0.82x |

### Prefill, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.1 ms | 12.3 ms | 49.5 ms | 116.2 ms |
| **DashAttention** (all 3 stages, paper setup) | 5.7 ms (0.54x) · paper 2.09x | 22.7 ms (0.54x) · paper 2.11x | 90.4 ms (0.55x) · paper 2.28x | 205.9 ms (0.56x) · paper 2.34x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 4.2 ms (0.74x) | 16.9 ms (0.73x) | 67.8 ms (0.73x) | 155.5 ms (0.75x) |
| **InfLLMv2** | 6.3 ms (0.49x) · paper 1.63x | 23.9 ms (0.52x) · paper 1.67x | 90.4 ms (0.55x) · paper 1.77x | 208.8 ms (0.56x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 7.3 ms (0.42x) · paper 1.23x | 25.4 ms (0.49x) · paper 1.25x | 95.9 ms (0.52x) · paper 1.33x | 240.5 ms (0.48x) · paper 1.31x |

### Prefill, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.1 ms | 12.3 ms | 49.5 ms | 116.2 ms |
| **DashAttention** (all 3 stages, paper setup) | 3.9 ms (0.79x) · paper 2.87x | 15.0 ms (0.82x) · paper 2.94x | 58.9 ms (0.84x) · paper 3.02x | 133.1 ms (0.87x) · paper 3.09x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 2.4 ms (**1.29x**) | 9.1 ms (**1.35x**) | 36.5 ms (**1.36x**) | 82.8 ms (**1.40x**) |
| **InfLLMv2** | 4.5 ms (0.69x) · paper 2.40x | 15.6 ms (0.79x) · paper 2.78x | 59.6 ms (0.83x) · paper 2.86x | 131.3 ms (0.88x) · paper 3.06x |
| **NSA** (Native Sparse Attention) | 5.3 ms (0.58x) · paper 1.91x | 16.1 ms (0.77x) · paper 2.19x | 60.4 ms (0.82x) · paper 2.24x | 143.7 ms (0.81x) · paper 2.32x |

### Prefill: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 1.10x / 1.40x | 1.03x / 1.34x | 1.02x / 1.53x | 1.01x / 1.57x |
| 87.5% | 1.10x / 1.28x | 1.05x / 1.26x | 1.00x / 1.29x | 1.01x / 1.35x |
| 93.75% | 1.15x / 1.20x | 1.04x / 1.06x | 1.01x / 1.06x | 0.99x / 1.01x |

## Decode (batch 24, one new token)


### Decode, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.186 ms | 0.356 ms | 0.701 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.133 ms (**1.40x**) · paper 1.54x | 0.235 ms (**1.52x**) · paper 1.69x | 0.447 ms (**1.57x**) · paper 1.97x | 0.643 ms (**1.62x**) · paper 1.96x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.105 ms (**1.77x**) | 0.185 ms (**1.93x**) | 0.358 ms (**1.96x**) | 0.512 ms (**2.03x**) |
| **InfLLMv2** | 0.645 ms (0.29x) · paper 1.20x | 0.734 ms (0.49x) · paper 1.46x | 1.0 ms (0.69x) · paper 1.59x | 1.3 ms (0.82x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 0.632 ms (0.29x) · paper 0.40x | 0.631 ms (0.56x) · paper 0.57x | 0.795 ms (0.88x) · paper 0.71x | 1.0 ms (**1.03x**) · paper 0.80x |

### Decode, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.186 ms | 0.356 ms | 0.701 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.110 ms (**1.69x**) · paper 1.67x | 0.171 ms (**2.09x**) · paper 2.26x | 0.291 ms (**2.41x**) · paper 2.69x | 0.415 ms (**2.51x**) · paper 2.72x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.073 ms (**2.56x**) | 0.115 ms (**3.10x**) | 0.202 ms (**3.46x**) | 0.286 ms (**3.63x**) |
| **InfLLMv2** | 0.643 ms (0.29x) · paper 1.43x | 0.657 ms (0.54x) · paper 1.85x | 0.804 ms (0.87x) · paper 2.28x | 0.972 ms (**1.07x**) · paper 2.38x |
| **NSA** (Native Sparse Attention) | 0.679 ms (0.27x) · paper 0.43x | 0.678 ms (0.53x) · paper 0.65x | 0.757 ms (0.93x) · paper 0.95x | 0.910 ms (**1.14x**) · paper 1.04x |

### Decode, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.186 ms | 0.356 ms | 0.701 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.102 ms (**1.82x**) · paper 1.93x | 0.125 ms (**2.84x**) · paper 2.69x | 0.215 ms (**3.26x**) · paper 3.27x | 0.302 ms (**3.44x**) · paper 3.36x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.059 ms (**3.15x**) | 0.076 ms (**4.71x**) | 0.123 ms (**5.69x**) | 0.170 ms (**6.14x**) |
| **InfLLMv2** | 0.640 ms (0.29x) · paper 1.73x | 0.655 ms (0.54x) · paper 2.29x | 0.751 ms (0.93x) · paper 2.92x | 0.868 ms (**1.20x**) · paper 3.10x |
| **NSA** (Native Sparse Attention) | 0.751 ms (0.25x) · paper 0.46x | 1.2 ms (0.30x) · paper 0.73x | 0.800 ms (0.88x) · paper 1.12x | 0.785 ms (**1.33x**) · paper 1.34x |

### Decode: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 4.85x / 1.28x | 3.12x / 1.16x | 2.26x / 1.24x | 1.97x / 1.13x |
| 87.5% | 5.85x / 1.17x | 3.85x / 1.22x | 2.77x / 1.18x | 2.34x / 1.14x |
| 93.75% | 6.27x / 1.12x | 5.23x / 1.17x | 3.49x / 1.12x | 2.87x / 1.08x |

## Falsification criterion (claim card)

> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

- DashAttention prefill speedup over FA3 at 75%, N=16K..96K: [0.341, 0.338, 0.337, 0.345]
- DashAttention prefill speedup over InfLLMv2 at 75%, N=16K..96K: [1.096, 1.026, 1.023, 1.01]
- Any prefill 75% cell below 1.2x FA3: **True**
- Any prefill 75% cell within 10% of InfLLMv2: **True**
- InfLLMv2 matches/beats DashAttention in any decode cell: **False**

Note: 24 cells fell back from torch.compile to eager (InfLLMv2's C++ ops are not traceable by torch.compile); those cells are timed eagerly.
