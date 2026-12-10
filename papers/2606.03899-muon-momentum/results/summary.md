# Table 6 reproduction: LLaMA-350M on C4, validation loss at step 3000

| Pipeline | LR | β | Paper loss | Ours: val loss (true mean) | Ours: GaLore eval formula | Seeds | Δ vs paper (true) |
|---|---|---|---|---|---|---|---|
| Pre-polar O(M_t) (standard Muon) | 0.02 | 0.95 | 2.9696 ± 0.0002 | **3.1480** | 3.0307 | 1 | +0.1784 |
| Post-polar (momentum over O(G_t)) | 0.02 | 0.95 | 3.1568 ± 0.0058 | **3.3131** | 3.1895 | 1 | +0.1563 |
| Polar-only O(G_t) | 0.035 | – | 3.2402 ± 0.0076 | **3.4504** | 3.3217 | 1 | +0.2102 |

## Gaps (the claim)

| Gap | Paper | Ours (true mean) | Ours (GaLore formula) |
|---|---|---|---|
| Post-polar − Pre-polar | +0.1872 | +0.1651 | +0.1589 |
| Polar-only − Pre-polar | +0.2706 | +0.3024 | +0.2910 |

**Criterion check:** Post-polar − Pre-polar = +0.1651 (criterion: falsified if ≤ 0.05); Polar-only − Pre-polar = +0.3024 (criterion: falsified if Polar-only matches Pre-polar); ordering Pre < Post < Polar-only: True → **verified** (by the claim card's criterion).

## Validation loss curves (true mean)

| Run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| pre_s0 | 4.2650 | 3.6373 | 3.4127 | 3.2697 | 3.1767 | 3.1480 |
| post_s0 | 4.8774 | 3.8465 | 3.5355 | 3.3969 | 3.3292 | 3.3131 |
| flat_s0 | 5.0094 | 4.1560 | 3.7762 | 3.5801 | 3.4813 | 3.4504 |

## Compute

| Run | GPU hours (train steps) | median tokens/s | param dtype |
|---|---|---|---|
| pre_s0 | 2.30 | 143954 | bf16 |
| post_s0 | 2.25 | 148730 | bf16 |
| flat_s0 | 2.32 | 143293 | bf16 |
