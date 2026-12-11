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

**Verdict: `verified`.** We trained LLaMA-350M on C4 for 3000 steps on a Modal H100 with each of the paper's three Muon pipelines. Standard Muon (momentum first, then orthogonalize) wins clearly: averaged over three seeds, its validation loss is **0.168 lower than Post-polar** (paper: 0.187) and **0.299 lower than Polar-only** (paper: 0.271). Both gaps are far beyond the claim card's falsification margin of ~0.05, and the ordering Pre < Post < Polar-only holds at every eval from step 500 to 3000 in all three seeds. Final losses differ by at most 0.007 between seeds of the same pipeline. Our absolute losses are 0.16–0.21 higher than the paper's. About 0.12 of that is explained by how GaLore's eval loop averages (see below); the gaps, which are the claim, reproduce.

![validation loss curves](results/val_loss_curves.png)

## Takeaway

tldr; Our reproduction of the paper confirms that the paper's claims hold. Standard Muon (average gradients, then orthogonalize) beats the flipped order and beats no momentum, by large margins in both.

We trained the paper's 350M model on C4 nine times on Modal H100s (3 pipelines x 3 seeds). Here's what Muon does at a glance:
1. Average: maintains a running average of the gradients the whole way.
2. Orthogonalize: We have UVᵀ as the final formula, computed with 5 Newton-Schulz iterations, which is very cheap. This comes from Muon keeping the directions and setting every strength to 1.

Step 2 shows why Muon is so good and useful. The weaker directions get just as much of an update as the dominant ones, unlike something like softmax which shuts down the weaker ones close to 0 and only keeps the higher ones.
If the average hasn't been done yet, Step 2 will take the strong noise, give it the same strength as the signal, and that will kill whatever small lead the signal had to get both of those on even terms.

Muon shows exactly why averaging over many steps leaves a steady signal to train over, rather than only the best.

**THE ORDER MATTERS**
The paper compares three ways to combine two steps:
- Pre-polar is standard Muon: first you average, then you orthogonalize. A visible gap opens up before Step 2 flattens it.
- Post-polar (Orthogonal-SGDM) orthogonalizes each gradient first.
- Polar-only skips averaging altogether.

We were able to reproduce the gaps. Our flipped-order gap is 0.02 smaller than the paper's, and our no-momentum gap is 0.03 bigger. Far from being falsified.

**Standard Muon (pre-polar) is still the boss, leading the whole way.** Post-polar is stuck behind it by a good amount (0.62 -> 0.13 -> 0.17 over training) and polar-only is the worst; and we can confirm it.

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

## Results (step 3000, mean ± std over seeds 0, 1 and 2)

| Pipeline | Muon LR | β | Paper (3 seeds) | **Ours: true val loss (3 seeds)** | Ours: GaLore eval formula | Ours − paper |
|---|---|---|---|---|---|---|
| Pre-polar (standard Muon) | 0.020 | 0.95 | 2.9696 ± 0.0002 | **3.1476 ± 0.0012** | 3.0303 | +0.178 |
| Post-polar | 0.020 | 0.95 | 3.1568 ± 0.0058 | **3.3157 ± 0.0035** | 3.1920 | +0.159 |
| Polar-only | 0.035 | – | 3.2402 ± 0.0076 | **3.4464 ± 0.0036** | 3.3177 | +0.206 |

| Gap (the claim) | Paper | Ours (true) | Ours (GaLore formula) | Falsified if |
|---|---|---|---|---|
| Post-polar − Pre-polar | +0.187 | **+0.168** | +0.162 | ≤ ~0.05 |
| Polar-only − Pre-polar | +0.271 | **+0.299** | +0.287 | ≈ 0 |

Validation loss (true token mean, average of the three seeds) over training:

| Run | 500 | 1000 | 1500 | 2000 | 2500 | 3000 |
|---|---|---|---|---|---|---|
| Pre-polar | 4.266 | 3.635 | 3.412 | 3.269 | 3.176 | **3.148** |
| Post-polar | 4.882 | 3.853 | 3.539 | 3.399 | 3.332 | **3.316** |
| Polar-only | 5.031 | 4.147 | 3.769 | 3.575 | 3.477 | **3.446** |

The Post-polar gap shrinks from 0.61 at step 500 to 0.13 at step 1500, then widens again to 0.168 as the cosine schedule decays the learning rate. Polar-only stays about 0.3 behind from step 1500 on. Per-seed curves and full numbers: [`results/summary.md`](results/summary.md), [`results/claim_results.json`](results/claim_results.json).

## Why our absolute losses are higher than the paper's

1. **GaLore's eval loop under-reports the loss (≈0.12 here).** The paper's LLaMA setup (Table 2: 24 layers, width 1024, MLP 2736, "document-level truncation and right-padding", "~10M C4 validation tokens") is exactly GaLore's `torchrun_main.py` and `configs/llama_350m.json`. GaLore's `evaluate_model` starts `total_batches = 1` and adds one per batch, then divides the summed batch losses by it, so it reports Σ/(n+1). With 8 GPUs each reading its own validation shard, each rank does only about 26 batches of 128 documents before its 10M-token counter trips, so the reported loss is about 26/27 of the real mean. We log that formula too (`val_loss_galore`). It moves our three-seed means from 3.148 / 3.316 / 3.446 to 3.030 / 3.192 / 3.318, which closes about two-thirds of the gap to the paper. **This is a hypothesis**: the authors did not release their LLaMA code, so we can't confirm they used GaLore's eval loop. If they did, their true losses are about 3.08 / 3.28 / 3.37.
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

- **No LR/β sweep.** We used the paper's tuned configurations from Table 6. The budget ($100 Modal credit for five papers) didn't allow 54 sweep runs, and the claimed gaps (0.19 and 0.27) are more than 30× the paper's seed std (0.0002–0.0076). Our seed std is 0.0012–0.0036 and our gaps are 0.168 and 0.299, so the verdict doesn't hinge on seed noise.
- **Seeds change only the initialization.** We ran three seeds, like the paper, but all three see the same data order, so our std doesn't include data-order noise.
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
| [`export_hf.py`](export_hf.py) | Converts the final weights to `transformers` format and checks them against `model.py`. |
| [`logs/`](logs/) | Laptop logs (data build, smoke and resume tests) and Modal client logs. |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements-modal.txt`](requirements-modal.txt) | Environment (torch 2.10.0 cu130). |

## Trained models and agent trace

- **Models:** all nine final checkpoints (3 pipelines × 3 seeds) are in [enseven/muon-momentum-llama350m-c4](https://huggingface.co/enseven/muon-momentum-llama350m-c4), loadable with `transformers`.
- **Agent trace:** [enseven/repro-2606.03899-muon-momentum-trace](https://huggingface.co/datasets/enseven/repro-2606.03899-muon-momentum-trace), the Claude Code session with personal data removed. The trace ends after the 3-seed results update. The rest of the session was the agent's feedback on drafts of the participant's takeaway, plus publishing.

## Reproduce

```bash
uv sync --group cloud
uv run pytest tests                                                  # any CUDA GPU
uv run --group cloud modal run modal_app.py --task data              # tokenize C4 into the Modal volume (CPU, ~25 min)
uv run --group cloud modal deploy modal_app.py
uv run --group cloud python spawn.py pre_s0  "--pipeline pre  --lr-muon 0.020 --beta 0.95 --seed 0"
uv run --group cloud python spawn.py post_s0 "--pipeline post --lr-muon 0.020 --beta 0.95 --seed 0"
uv run --group cloud python spawn.py flat_s0 "--pipeline flat --lr-muon 0.035 --seed 0"
# seeds 1 and 2: the same three commands with _s1 / --seed 1 and _s2 / --seed 2
uv run --group cloud modal run modal_app.py --task fetch             # pull logs into results/modal/
uv run python summarize.py && uv run --with matplotlib python plot.py
```

Each run takes about 2.3 H100-hours (≈145K tokens/s). The nine runs (3 pipelines × 3 seeds), including the steps repeated after the seed-0 interruption, cost about $100 of Modal credit.
