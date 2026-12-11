# Table 6 reproduction: LLaMA-350M on C4, validation loss at step 3000

| Pipeline | LR | β | Paper loss | Ours: val loss (true mean) | Ours: GaLore eval formula | Seeds | Δ vs paper (true) |
|---|---|---|---|---|---|---|---|
| Pre-polar O(M_t) (standard Muon) | 0.02 | 0.95 | 2.9696 ± 0.0002 | **3.1476** ± 0.0012 | 3.0303 | 3 | +0.1780 |
| Post-polar (momentum over O(G_t)) | 0.02 | 0.95 | 3.1568 ± 0.0058 | **3.3157** ± 0.0035 | 3.1920 | 3 | +0.1589 |
| Polar-only O(G_t) | 0.035 | – | 3.2402 ± 0.0076 | **3.4464** ± 0.0036 | 3.3177 | 3 | +0.2062 |

## Gaps (the claim)

| Gap | Paper | Ours (true mean) | Ours (GaLore formula) |
|---|---|---|---|
| Post-polar − Pre-polar | +0.1872 | +0.1680 | +0.1617 |
| Polar-only − Pre-polar | +0.2706 | +0.2987 | +0.2875 |

**Criterion check:** Post-polar − Pre-polar = +0.1680 (criterion: falsified if ≤ 0.05); Polar-only − Pre-polar = +0.2987 (criterion: falsified if Polar-only matches Pre-polar); ordering Pre < Post < Polar-only: True → **verified** (by the claim card's criterion).

## Validation loss curves (true mean)

| Run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| pre_s0 | 4.2650 | 3.6373 | 3.4127 | 3.2697 | 3.1767 | 3.1480 |
| pre_s1 | 4.2708 | 3.6315 | 3.4102 | 3.2678 | 3.1749 | 3.1463 |
| pre_s2 | 4.2633 | 3.6368 | 3.4116 | 3.2705 | 3.1773 | 3.1486 |
| post_s0 | 4.8774 | 3.8465 | 3.5355 | 3.3969 | 3.3292 | 3.3131 |
| post_s1 | 4.8808 | 3.8552 | 3.5390 | 3.3983 | 3.3305 | 3.3142 |
| post_s2 | 4.8866 | 3.8584 | 3.5417 | 3.4024 | 3.3357 | 3.3197 |
| flat_s0 | 5.0094 | 4.1560 | 3.7762 | 3.5801 | 3.4813 | 3.4504 |
| flat_s1 | 5.0435 | 4.1457 | 3.7707 | 3.5740 | 3.4760 | 3.4451 |
| flat_s2 | 5.0398 | 4.1393 | 3.7615 | 3.5704 | 3.4742 | 3.4436 |

## Compute

| Run | GPU hours (train steps) | median tokens/s | param dtype |
|---|---|---|---|
| pre_s0 | 2.30 | 143954 | bf16 |
| pre_s1 | 2.28 | 145502 | bf16 |
| pre_s2 | 2.31 | 143642 | bf16 |
| post_s0 | 2.25 | 148730 | bf16 |
| post_s1 | 2.35 | 140677 | bf16 |
| post_s2 | 2.29 | 144596 | bf16 |
| flat_s0 | 2.32 | 143293 | bf16 |
| flat_s1 | 2.28 | 145394 | bf16 |
| flat_s2 | 2.29 | 144427 | bf16 |
