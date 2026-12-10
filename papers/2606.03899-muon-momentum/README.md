---
title: "Repro 2606.03899: Muon momentum"
emoji: 🧭
colorFrom: blue
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: Muon pre- vs post-polar momentum, LLaMA-350M on C4, H100
---

# Reproduction: Denoise First, Orthogonalize Later (arXiv [2606.03899](https://arxiv.org/abs/2606.03899)), Table 6

**Verdict: `verified`.** We trained LLaMA-350M on C4 for 3000 steps on a Modal H100 with each of the paper's three Muon pipelines. Standard Muon (momentum first, then orthogonalize) wins clearly: averaged over two seeds, its validation loss is **0.167 lower than Post-polar** (paper: 0.187) and **0.301 lower than Polar-only** (paper: 0.271). Both gaps are far beyond the claim card's falsification margin of ~0.05, and the ordering Pre < Post < Polar-only holds at every eval from step 500 to 3000 in both seeds. The two seeds' final losses differ by at most 0.005 per pipeline. Our absolute losses are 0.16–0.21 higher than the paper's. About 0.12 of that is explained by how GaLore's eval loop averages (see below); the gaps, which are the claim, reproduce.

![validation loss curves](results/val_loss_curves.png)

## Takeaway

_To be written by the participant._

## The claim (from the hackathon claim card)

> Training a LLaMA-style 350M model on C4 for 3000 steps with per-pipeline tuned Muon LR and β, Pre-polar (standard Muon) reaches final validation loss 2.9696 ± 0.0002 (PPL 19.48), better than Post-polar (orthogonalize then momentum) at 3.1568 ± 0.0058 (PPL 23.50) and Polar-only (no momentum) at 3.2402 ± 0.0076 (PPL 25.54).
>
> **Falsification criterion:** With the same setup and per-pipeline LR/β tuning, Post-polar's final validation loss is within about 0.05 of Pre-polar's (or lower), or Polar-only matches Pre-polar, rather than gaps of about 0.19 and 0.27 nats.

The three pipelines (all use the polar factor O(X) = UVᵀ via 5 Newton–Schulz steps, and a buffer M_t = βM_{t−1} + (1−β)G_t):

| Pipeline | Update | What it is |
|---|---|---|
| **Pre-polar** | O(M_t) | standard Muon: average gradients, then orthogonalize |
| **Post-polar** | momentum over O(G_t) | Orthogonal-SGDM: orthogonalize each gradient, then average |
| **Polar-only** | O(G_t) | no momentum |

The paper's argument: averaging suppresses gradient noise and widens the gap between signal and noise singular values. Orthogonalizing sets every singular value to 1 and erases that gap, so the averaging has to happen first.

## Results (step 3000, mean ± std over seeds 0 and 1)

| Pipeline | Muon LR | β | Paper (3 seeds) | **Ours: true val loss (2 seeds)** | Ours: GaLore eval formula | Ours − paper |
|---|---|---|---|---|---|---|
| Pre-polar (standard Muon) | 0.020 | 0.95 | 2.9696 ± 0.0002 | **3.1472 ± 0.0012** | 3.0298 | +0.178 |
| Post-polar | 0.020 | 0.95 | 3.1568 ± 0.0058 | **3.3137 ± 0.0008** | 3.1901 | +0.157 |
| Polar-only | 0.035 | – | 3.2402 ± 0.0076 | **3.4477 ± 0.0038** | 3.3191 | +0.208 |

| Gap (the claim) | Paper | Ours (true) | Ours (GaLore formula) | Falsified if |
|---|---|---|---|---|
| Post-polar − Pre-polar | +0.187 | **+0.167** | +0.160 | ≤ ~0.05 |
| Polar-only − Pre-polar | +0.271 | **+0.301** | +0.289 | ≈ 0 |

Validation loss (true token mean, average of the two seeds) over training:

| Run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| Pre-polar | 4.268 | 3.634 | 3.411 | 3.269 | 3.176 | **3.147** |
| Post-polar | 4.879 | 3.851 | 3.537 | 3.398 | 3.330 | **3.314** |
| Polar-only | 5.026 | 4.151 | 3.773 | 3.577 | 3.479 | **3.448** |

The Post-polar gap shrinks from 0.61 at step 500 to 0.13 at step 1500, then widens again to 0.167 as the cosine schedule decays the learning rate. Polar-only stays about 0.3 behind from step 1500 on. Per-seed curves and full numbers: [`results/summary.md`](results/summary.md), [`results/claim_results.json`](results/claim_results.json).

## Why our absolute losses are higher than the paper's

1. **GaLore's eval loop under-reports the loss (≈0.12 here).** The paper's LLaMA setup (Table 2: 24 layers, width 1024, MLP 2736, "document-level truncation and right-padding", "~10M C4 validation tokens") is exactly GaLore's `torchrun_main.py` and `configs/llama_350m.json`. GaLore's `evaluate_model` starts `total_batches = 1` and adds one per batch, then divides the summed batch losses by it, so it reports Σ/(n+1). With 8 GPUs each reading its own validation shard, each rank does only about 26 batches of 128 documents before its 10M-token counter trips, so the reported loss is about 26/27 of the real mean. We log that formula too (`val_loss_galore`). It moves our two-seed means from 3.147 / 3.314 / 3.448 to 3.030 / 3.190 / 3.319, which closes about two-thirds of the gap to the paper. **This is a hypothesis**: the authors did not release their LLaMA code, so we can't confirm they used GaLore's eval loop. If they did, their true losses are about 3.08 / 3.28 / 3.37.
2. **The rest (~0.04–0.09)** is in the range expected from things we could not match exactly: a different random sample and order of C4 documents (GaLore streams with a seeded buffer shuffle we can't recreate), one GPU instead of 8, and unknown details such as their exact tokenizer ("32k LLaMA-family"; GaLore uses `t5-base`).

Since every pipeline went through the identical setup, these shift all three losses together and leave the gaps, which are the claim, intact.

## Setup

- **Hardware:** one Modal H100 80GB per run. The paper used 8× L40S with DDP. The claim is about loss, not speed, and our loss is the same objective (below).
- **Optimizers: the authors' own code.** [`optimizers/`](optimizers/) is vendored verbatim from [yinleung/Denoise-Ortho](https://github.com/yinleung/Denoise-Ortho) @ `7575682` (MIT): `Muon` (Pre-polar), `MuonReversed` (Post-polar), `MuonFlat` (Polar-only). Nesterov on for Pre/Post-polar, off for Polar-only; Newton–Schulz coefficients (3.4445, −4.7750, 2.0315), 5 steps; update scale √max(1, rows/cols); no weight decay.
- **Model and training loop: GaLore's**, which the paper's Table 2 matches line by line ([jiaweizzhao/GaLore](https://github.com/jiaweizzhao/GaLore)):
  - LLaMA: 24 layers, width 1024, 16 heads, SwiGLU 2736, RMSNorm, RoPE, untied head, vocab 32000, N(0, 0.02) init, 367M parameters ([`model.py`](model.py)). Tested equal to HF `LlamaForCausalLM` with the same weights.
  - Data: C4 `en`, `t5-base` tokenizer, each document truncated to 1024 tokens; 1024 documents per step, 3000 steps (3.07M documents, 1.18B real tokens).
  - Precision: parameters held in bf16, as with GaLore's default `--dtype bfloat16`.
  - Schedule: GaLore's cosine with 1000 linear warmup steps from 0 and min LR ratio 0.1, applied to both optimizer groups (as in the authors' NanoGPT driver).
  - Muon on the 7 matrices of each block (q, k, v, o, gate, up, down); AdamW (lr 3e-4, betas (0.9, 0.95), eps 1e-10, no weight decay) on embeddings, head and norms. No gradient clipping.
  - LR and β per pipeline taken from Table 6 (no re-sweep).
- **Packing instead of padding.** GaLore pads every document to 1024 tokens and applies a causal mask; with right-padding, real tokens never attend to pads. We pack documents back to back with a per-document causal mask (`flex_attention`) and positions restarting at 0 for each document. That is the same per-document math with 2.5× less compute (documents average 385 tokens). [`tests/test_model.py`](tests/test_model.py) checks that logits and gradients match GaLore's padded batch.
- **Same loss as 8-GPU DDP.** GaLore's loss is the mean over 8 ranks of each rank's mean CE over its own 128 documents. We weight each label token by 1/(8 · label tokens in its 128-document group), which gives the same loss and gradient on one GPU (tested).
- **Eval:** C4 validation, rank r reads shard r, batches of 128 documents, until each rank's 10M-token counter trips (206 batches, 10.2M tokens). We log the true token mean, the mean of batch means, and GaLore's Σ/(n+1) formula.

## Deviations, stated honestly

- **Two seeds instead of three, and no LR/β sweep.** We used the paper's tuned configurations from Table 6. The budget ($100 Modal credit for five papers) didn't allow 54 sweep runs, and the claimed gaps (0.19 and 0.27) are more than 30× the paper's seed std (0.0002–0.0076). Our seed std is 0.0008–0.0038 and our gaps are 0.167 and 0.301, so the verdict doesn't hinge on seed noise. The seed changes only the initialization; both seeds see the same data order.
- **Different data sample and order**, see above.
- **The seed-0 runs were interrupted once and resumed.** All three were stopped at about step 1400 when the local Modal client died, and resumed from their step-1250 checkpoints (model + both optimizer states; the data order is deterministic). A resume test on the laptop matched an uninterrupted run to ~1e-5. The repeated steps are in `log.jsonl`; `summarize.py` keeps the last record per step.
- **Not covered:** the NanoGPT results, the spectral-gap probes and the theory. They aren't part of the claim card.

## What's in this Space

| path | what |
|---|---|
| [`train.py`](train.py) | **The training script.** Packing, loss weighting, GaLore schedule and eval, checkpoint/resume. |
| [`model.py`](model.py) | GaLore's LLaMA-350M (padded and packed attention). |
| [`optimizers/`](optimizers/) | The authors' Muon pipelines, vendored verbatim (MIT). |
| [`data.py`](data.py) | Tokenizes C4 with `t5-base` (truncation 1024, no padding) into `tokens.bin` + `offsets.npy`. |
| [`tests/test_model.py`](tests/test_model.py) | Equivalence tests: vs HF Llama, packed vs padded (eager and compiled, fp32 and bf16), loss and gradient vs GaLore's 8-rank DDP loss, LR schedule. 9 pass on the laptop and on H100 ([log](logs/modal_tests.log)). |
| [`modal_app.py`](modal_app.py), [`spawn.py`](spawn.py) | Modal: data build (CPU), tests, training on H100 with a Volume for data, checkpoints and logs. |
| [`summarize.py`](summarize.py), [`plot.py`](plot.py) | Compare with Table 6, apply the criterion, plot. |
| [`results/modal/runs/`](results/modal/runs/) | Per run: `config.json`, `log.jsonl` (every step and eval), `stdout.log`, `nvidia-smi.txt`, `pip-freeze.txt`. |
| [`results/modal/data/`](results/modal/data/) | `meta.json` of the tokenized train and validation sets. |
| [`logs/`](logs/) | Laptop logs (data build, smoke and resume tests) and Modal client logs. |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements-modal.txt`](requirements-modal.txt) | Environment (torch 2.10.0 cu130). |

## Reproduce

```bash
uv sync --group cloud
uv run pytest tests                                                  # any CUDA GPU
uv run --group cloud modal run modal_app.py --task data              # tokenize C4 into the Modal volume (CPU, ~25 min)
uv run --group cloud modal deploy modal_app.py
uv run --group cloud python spawn.py pre_s0  "--pipeline pre  --lr-muon 0.020 --beta 0.95 --seed 0"
uv run --group cloud python spawn.py post_s0 "--pipeline post --lr-muon 0.020 --beta 0.95 --seed 0"
uv run --group cloud python spawn.py flat_s0 "--pipeline flat --lr-muon 0.035 --seed 0"
# seed 1: the same three commands with _s1 and --seed 1
uv run --group cloud modal run modal_app.py --task fetch             # pull logs into results/modal/
uv run python summarize.py && uv run --with matplotlib python plot.py
```

Each run takes about 2.3 H100-hours (≈145K tokens/s). The six runs (3 pipelines × 2 seeds), including the steps repeated after the seed-0 interruption, cost about $60 of Modal credit.
