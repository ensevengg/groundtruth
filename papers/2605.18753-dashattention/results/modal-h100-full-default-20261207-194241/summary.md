# Table 5 reproduction: NVIDIA H100 80GB HBM3 vs paper (GH200)

torch 2.10.0+cu130, triton 3.6.0, dense baseline `fa3`, 5 do_bench repeats per cell (median reported).

Speedup over dense FlashAttention-3 (higher is better). `DA` = DashAttention all three stages (paper setup); `DA s2` = Stage 2 only (diagnostic).


## Prefill (batch 1)

| N | s | FA3 ms | NSA ours / paper | InfLLMv2 ours / paper | **DA ours / paper** | DA s2 ours | DA / InfLLMv2 ours |
|---|---|---|---|---|---|---|---|
| 16K | 75% | 3.017 | 0.28 / 0.71 | 0.30 / 0.96 | **0.33** / 1.34 | 0.40 | 1.09 |
| 16K | 87.5% | 3.017 | 0.44 / 1.23 | 0.48 / 1.63 | **0.53** / 2.09 | 0.71 | 1.09 |
| 16K | 93.75% | 3.017 | 0.62 / 1.91 | 0.68 / 2.4 | **0.77** / 2.87 | 1.25 | 1.13 |
| 32K | 75% | 11.971 | 0.30 / 0.76 | 0.32 / 1.04 | **0.32** / 1.39 | 0.39 | 1.02 |
| 32K | 87.5% | 11.971 | 0.48 / 1.25 | 0.50 / 1.67 | **0.52** / 2.11 | 0.70 | 1.05 |
| 32K | 93.75% | 11.971 | 0.76 / 2.19 | 0.77 / 2.78 | **0.79** / 2.94 | 1.29 | 1.03 |
| 64K | 75% | 47.949 | 0.29 / 0.82 | 0.32 / 1.01 | **0.32** / 1.55 | 0.38 | 1.02 |
| 64K | 87.5% | 47.949 | 0.50 / 1.33 | 0.53 / 1.77 | **0.52** / 2.28 | 0.70 | 1.00 |
| 64K | 93.75% | 47.949 | 0.79 / 2.24 | 0.80 / 2.86 | **0.81** / 3.02 | 1.30 | 1.01 |
| 96K | 75% | 117.661 | 0.29 / 0.82 | 0.34 / 1.04 | **0.35** / 1.63 | 0.41 | 1.00 |
| 96K | 87.5% | 117.661 | 0.49 / 1.31 | 0.56 / 1.73 | **0.57** / 2.34 | 0.75 | 1.01 |
| 96K | 93.75% | 117.661 | 0.83 / 2.32 | 0.89 / 3.06 | **0.88** / 3.09 | 1.41 | 0.99 |

## Decode (batch 24)

| N | s | FA3 ms | NSA ours / paper | InfLLMv2 ours / paper | **DA ours / paper** | DA s2 ours | DA / InfLLMv2 ours |
|---|---|---|---|---|---|---|---|
| 16K | 75% | 0.185 | 0.59 / 0.4 | 0.40 / 1.2 | **1.37** / 1.54 | 1.75 | 3.44 |
| 16K | 87.5% | 0.185 | 0.52 / 0.43 | 0.44 / 1.43 | **1.82** / 1.67 | 2.54 | 4.13 |
| 16K | 93.75% | 0.185 | 0.53 / 0.46 | 0.45 / 1.73 | **2.40** / 1.93 | 3.95 | 5.33 |
| 32K | 75% | 0.355 | 0.84 / 0.57 | 0.62 / 1.46 | **1.51** / 1.69 | 1.92 | 2.44 |
| 32K | 87.5% | 0.355 | 0.95 / 0.65 | 0.71 / 1.85 | **2.13** / 2.26 | 3.09 | 3.00 |
| 32K | 93.75% | 0.355 | 0.96 / 0.73 | 0.76 / 2.29 | **2.78** / 2.69 | 4.67 | 3.64 |
| 64K | 75% | 0.695 | 1.10 / 0.71 | 0.83 / 1.59 | **1.53** / 1.97 | 1.93 | 1.84 |
| 64K | 87.5% | 0.695 | 1.21 / 0.95 | 1.06 / 2.28 | **2.34** / 2.69 | 3.44 | 2.21 |
| 64K | 93.75% | 0.695 | 1.36 / 1.12 | 1.22 / 2.92 | **3.15** / 3.27 | 5.64 | 2.57 |
| 96K | 75% | 1.032 | 1.23 / 0.8 | 0.94 / 1.73 | **1.58** / 1.96 | 2.01 | 1.69 |
| 96K | 87.5% | 1.032 | 1.44 / 1.04 | 1.26 / 2.38 | **2.43** / 2.72 | 3.60 | 1.94 |
| 96K | 93.75% | 1.032 | 1.71 / 1.34 | 1.49 / 3.1 | **3.34** / 3.36 | 6.09 | 2.25 |

## Falsification criterion (claim card)

> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

- DA prefill speedup over FA3 at s=75%, N=16K..96K: [0.331, 0.324, 0.322, 0.345]
- Any prefill s=75% cell below 1.2x FA3: **True**
- Any prefill s=75% cell within 10% of InfLLMv2: **True**
- InfLLMv2 matches/beats DA in any decode cell: **False**

Note: 24 cells fell back from torch.compile to eager (InfLLMv2's C++ ops are not traceable); those cells are timed eagerly.
