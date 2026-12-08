# Table 5 reproduction: NVIDIA H100 80GB HBM3 vs paper (GH200)

torch 2.10.0+cu130, triton 3.6.0, CUDA 13.0, bf16, Hq=32 / Hkv=2 / D=128, chunk 64. Dense baseline: FlashAttention-3 (`fa3`). Every kernel wrapped in torch.compile and timed with `triton.testing.do_bench`; 5 independent do_bench calls per cell, median reported.

Each cell: our median time, then **(our speedup over FlashAttention-3)**, then the paper's speedup for the same cell. Speedup > 1x means faster than the dense baseline.


## Prefill (batch 1)


### Prefill, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all 3 stages, paper setup) | 9.1 ms (0.33x) · paper 1.34x | 36.9 ms (0.32x) · paper 1.39x | 149.1 ms (0.32x) · paper 1.55x | 340.6 ms (0.35x) · paper 1.63x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 7.6 ms (0.40x) | 31.1 ms (0.39x) | 126.5 ms (0.38x) | 290.0 ms (0.41x) |
| **InfLLMv2** | 9.9 ms (0.30x) · paper 0.96x | 37.6 ms (0.32x) · paper 1.04x | 152.1 ms (0.32x) · paper 1.01x | 341.8 ms (0.34x) · paper 1.04x |
| **NSA** (Native Sparse Attention) | 10.8 ms (0.28x) · paper 0.71x | 39.5 ms (0.30x) · paper 0.76x | 162.7 ms (0.29x) · paper 0.82x | 403.2 ms (0.29x) · paper 0.82x |

### Prefill, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all 3 stages, paper setup) | 5.7 ms (0.53x) · paper 2.09x | 22.8 ms (0.52x) · paper 2.11x | 91.4 ms (0.52x) · paper 2.28x | 207.6 ms (0.57x) · paper 2.34x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 4.2 ms (0.71x) | 17.0 ms (0.70x) | 68.9 ms (0.70x) | 157.0 ms (0.75x) |
| **InfLLMv2** | 6.3 ms (0.48x) · paper 1.63x | 24.0 ms (0.50x) · paper 1.67x | 91.1 ms (0.53x) · paper 1.77x | 210.1 ms (0.56x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 6.9 ms (0.44x) · paper 1.23x | 24.9 ms (0.48x) · paper 1.25x | 96.5 ms (0.50x) · paper 1.33x | 239.7 ms (0.49x) · paper 1.31x |

### Prefill, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all 3 stages, paper setup) | 3.9 ms (0.77x) · paper 2.87x | 15.1 ms (0.79x) · paper 2.94x | 59.4 ms (0.81x) · paper 3.02x | 134.0 ms (0.88x) · paper 3.09x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 2.4 ms (**1.25x**) | 9.3 ms (**1.29x**) | 36.8 ms (**1.30x**) | 83.5 ms (**1.41x**) |
| **InfLLMv2** | 4.4 ms (0.68x) · paper 2.40x | 15.5 ms (0.77x) · paper 2.78x | 59.8 ms (0.80x) · paper 2.86x | 132.1 ms (0.89x) · paper 3.06x |
| **NSA** (Native Sparse Attention) | 4.9 ms (0.62x) · paper 1.91x | 15.8 ms (0.76x) · paper 2.19x | 60.9 ms (0.79x) · paper 2.24x | 142.5 ms (0.83x) · paper 2.32x |

### Prefill: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 1.09x / 1.40x | 1.02x / 1.34x | 1.02x / 1.53x | 1.00x / 1.57x |
| 87.5% | 1.09x / 1.28x | 1.05x / 1.26x | 1.00x / 1.29x | 1.01x / 1.35x |
| 93.75% | 1.13x / 1.20x | 1.03x / 1.06x | 1.01x / 1.06x | 0.99x / 1.01x |

## Decode (batch 24, one new token)


### Decode, 75% sparsity (top-k = 64, 128, 256, 384 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.185 ms | 0.355 ms | 0.695 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.135 ms (**1.37x**) · paper 1.54x | 0.236 ms (**1.51x**) · paper 1.69x | 0.454 ms (**1.53x**) · paper 1.97x | 0.652 ms (**1.58x**) · paper 1.96x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.105 ms (**1.75x**) | 0.185 ms (**1.92x**) | 0.359 ms (**1.93x**) | 0.513 ms (**2.01x**) |
| **InfLLMv2** | 0.463 ms (0.40x) · paper 1.20x | 0.576 ms (0.62x) · paper 1.46x | 0.833 ms (0.83x) · paper 1.59x | 1.1 ms (0.94x) · paper 1.73x |
| **NSA** (Native Sparse Attention) | 0.315 ms (0.59x) · paper 0.40x | 0.423 ms (0.84x) · paper 0.57x | 0.634 ms (**1.10x**) · paper 0.71x | 0.841 ms (**1.23x**) · paper 0.80x |

### Decode, 87.5% sparsity (top-k = 32, 64, 128, 192 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.185 ms | 0.355 ms | 0.695 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.101 ms (**1.82x**) · paper 1.67x | 0.167 ms (**2.13x**) · paper 2.26x | 0.297 ms (**2.34x**) · paper 2.69x | 0.425 ms (**2.43x**) · paper 2.72x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.073 ms (**2.54x**) | 0.115 ms (**3.09x**) | 0.202 ms (**3.44x**) | 0.287 ms (**3.60x**) |
| **InfLLMv2** | 0.419 ms (0.44x) · paper 1.43x | 0.500 ms (0.71x) · paper 1.85x | 0.656 ms (**1.06x**) · paper 2.28x | 0.822 ms (**1.26x**) · paper 2.38x |
| **NSA** (Native Sparse Attention) | 0.353 ms (0.52x) · paper 0.43x | 0.374 ms (0.95x) · paper 0.65x | 0.574 ms (**1.21x**) · paper 0.95x | 0.717 ms (**1.44x**) · paper 1.04x |

### Decode, 93.75% sparsity (top-k = 16, 32, 64, 96 chunks)

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense baseline) | 0.185 ms | 0.355 ms | 0.695 ms | 1.0 ms |
| **DashAttention** (all 3 stages, paper setup) | 0.077 ms (**2.40x**) · paper 1.93x | 0.128 ms (**2.78x**) · paper 2.69x | 0.221 ms (**3.15x**) · paper 3.27x | 0.309 ms (**3.34x**) · paper 3.36x |
| DashAttention, Stage 2 only (diagnostic, routing not timed) | 0.047 ms (**3.95x**) | 0.076 ms (**4.67x**) | 0.123 ms (**5.64x**) | 0.169 ms (**6.09x**) |
| **InfLLMv2** | 0.411 ms (0.45x) · paper 1.73x | 0.465 ms (0.76x) · paper 2.29x | 0.567 ms (**1.22x**) · paper 2.92x | 0.694 ms (**1.49x**) · paper 3.10x |
| **NSA** (Native Sparse Attention) | 0.347 ms (0.53x) · paper 0.46x | 0.371 ms (0.96x) · paper 0.73x | 0.509 ms (**1.36x**) · paper 1.12x | 0.605 ms (**1.71x**) · paper 1.34x |

### Decode: DashAttention speedup over InfLLMv2 (ours / paper)

| Sparsity | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| 75% | 3.44x / 1.28x | 2.44x / 1.16x | 1.84x / 1.24x | 1.69x / 1.13x |
| 87.5% | 4.13x / 1.17x | 3.00x / 1.22x | 2.21x / 1.18x | 1.94x / 1.14x |
| 93.75% | 5.33x / 1.12x | 3.64x / 1.17x | 2.57x / 1.12x | 2.25x / 1.08x |

## Falsification criterion (claim card)

> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

- DashAttention prefill speedup over FA3 at 75%, N=16K..96K: [0.331, 0.324, 0.322, 0.345]
- DashAttention prefill speedup over InfLLMv2 at 75%, N=16K..96K: [1.09, 1.019, 1.02, 1.004]
- Any prefill 75% cell below 1.2x FA3: **True**
- Any prefill 75% cell within 10% of InfLLMv2: **True**
- InfLLMv2 matches/beats DashAttention in any decode cell: **False**

## Run-to-run check: DashAttention (all stages) speedup over FA3 in each run

| Mode | N | s | `modal-h100-full-default-20261207-194241` | `modal-h100-full-default-20261209-032903` | `modal-h100-full-retune-20261209-033021` | paper |
|---|---|---|---|---|---|---|
| prefill | 16K | 75% | 0.33x | 0.34x | 0.39x | 1.34x |
| prefill | 16K | 87.5% | 0.53x | 0.54x | 0.62x | 2.09x |
| prefill | 16K | 93.75% | 0.77x | 0.79x | 0.91x | 2.87x |
| prefill | 32K | 75% | 0.32x | 0.34x | 0.40x | 1.39x |
| prefill | 32K | 87.5% | 0.52x | 0.54x | 0.65x | 2.11x |
| prefill | 32K | 93.75% | 0.79x | 0.82x | 0.97x | 2.94x |
| prefill | 64K | 75% | 0.32x | 0.34x | 0.40x | 1.55x |
| prefill | 64K | 87.5% | 0.52x | 0.55x | 0.66x | 2.28x |
| prefill | 64K | 93.75% | 0.81x | 0.84x | 1.01x | 3.02x |
| prefill | 96K | 75% | 0.35x | 0.35x | 0.40x | 1.63x |
| prefill | 96K | 87.5% | 0.57x | 0.56x | 0.66x | 2.34x |
| prefill | 96K | 93.75% | 0.88x | 0.87x | 1.01x | 3.09x |
| decode | 16K | 75% | 1.37x | 1.40x | 1.36x | 1.54x |
| decode | 16K | 87.5% | 1.82x | 1.69x | 1.81x | 1.67x |
| decode | 16K | 93.75% | 2.40x | 1.82x | 2.41x | 1.93x |
| decode | 32K | 75% | 1.51x | 1.52x | 1.48x | 1.69x |
| decode | 32K | 87.5% | 2.13x | 2.09x | 2.11x | 2.26x |
| decode | 32K | 93.75% | 2.78x | 2.84x | 2.79x | 2.69x |
| decode | 64K | 75% | 1.53x | 1.57x | 1.52x | 1.97x |
| decode | 64K | 87.5% | 2.34x | 2.41x | 2.32x | 2.69x |
| decode | 64K | 93.75% | 3.15x | 3.26x | 3.16x | 3.27x |
| decode | 96K | 75% | 1.58x | 1.62x | 1.58x | 1.96x |
| decode | 96K | 87.5% | 2.43x | 2.51x | 2.43x | 2.72x |
| decode | 96K | 93.75% | 3.34x | 3.44x | 3.34x | 3.36x |

Note: 24 cells fell back from torch.compile to eager (InfLLMv2's C++ ops are not traceable by torch.compile); those cells are timed eagerly.
