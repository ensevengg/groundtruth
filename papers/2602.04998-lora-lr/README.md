---
title: "Repro 2602.04998: LoRA learning rates"
emoji: 🎚️
colorFrom: blue
colorTo: red
sdk: static
pinned: false
license: mit
short_description: LoRA vs variants at tuned learning rates, Qwen3-0.6B
---

# Reproduction: Learning Rate Matters: Vanilla LoRA May Suffice for LLM Fine-tuning (arXiv [2602.04998](https://arxiv.org/abs/2602.04998)), Table 7

**Verdict: `verified`** (one seed per run). We fine-tuned Qwen3-0.6B-Base on 100k MetaMathQA examples with the authors' own code. With each method at its best learning rate, no variant beat plain LoRA, and all four finished within **0.95 points** of it (paper: 0.43; the claim card's limit is about 1). PiSSA does need a much lower rate: at LoRA's 2e-4 it loses **5.15 points** against its own best (paper: 5.59). All seven scores are within 0.4 points of the paper's.

New to LoRA? Start with the [visual explainer](explainer.html).

![Accuracy by learning rate, and training loss](results/lr_matters.png)

## Takeaway

tldr; We ran LoRA, PiSSA, MiLoRA, Init[AB], DoRA as per the paper's claims and we can verify that the claims are true, though based off only one seed. Every type of fine-tuning method has its own learning rate that it shines at.

For example, from our tests, and as per the paper's claims, LoRA shines on higher learning rates, but should get absolutely cooked by PiSSA on lower LRs (the lowest LR we ran was 2e-5, and PiSSA led by only 0.77, which is close enough to fall into noise. We couldn't test further because we ran out of compute budget). When you give every sort of fine-tuning method its own best learning rate, they are separated by barely 0.43 points, per the paper's numbers (ours puts it at 0.95).

Two methods I can explain from both sides of the fine-tuning method grid: PiSSA and MiLoRA. We took the paper's setup, which chooses 128 directions to be exact, for the whole tuning operation. PiSSA selects the 128 strongest directions to tune while freezing the rest whereas MiLoRA selects the 128 weakest directions to do the same, while leaving the stronger ones frozen. 
One fascinating thing I saw, which can be estimated before seeing it - just from reading, but is very fun to see for real: PiSSA's weights move about 3.5x further than LoRA's, and MiLoRA's move about 1.15x.

PiSSA takes a very _different_ tuning approach and its start is quite unique compared to what I've seen working with QLoRA and LoRA, so it has a steep valley curvature, compared to LoRA's gentle curvature. Why the steep curve you ask? Well because the layer uses B.A; if A is large, B could get the tiniest nudge of a number to cause a big change to the whole after multiplication, and vice-versa.

So, next time PiSSA will definitely be on my radar and I'm sure the next model I go for will definitely use that technique, just for fun of testing for real and using the model. MiLoRA also got on my radar.


## The claim (from the hackathon claim card)

Qwen3-0.6B-Base, first 100k examples of MetaMathQA, rank 128, batch size 64, one epoch. Accuracy is the mean of GSM8K and MATH. At its own best learning rate, LoRA reaches 49.60 ± 0.18, and DoRA, PiSSA, Init[AB] and MiLoRA are all within 0.43 points of it. PiSSA's best rate is 2e-5, ten times lower than LoRA's 2e-4, where PiSSA scores only 43.84 ± 0.28.

> **Falsification criterion:** Refuted if, with each method's learning rate tuned over the same grid, any variant beats or trails vanilla LoRA's peak by clearly more than about 1 point (beyond seed std). The learning-rate part is refuted if PiSSA's optimum is not markedly lower than LoRA's, e.g. PiSSA at lr 2e-4 performs within seed noise of its own peak.

## Results

Accuracy in %. Ours is one seed; the paper's is the mean ± std of three.

| Method | Learning rate | GSM8K | MATH | **Ours** | Paper | Ours − paper | Ours − our LoRA at 2e-4 |
|---|---|---|---|---|---|---|---|
| LoRA | 2e-4 (best) | 67.63 | 32.30 | **49.97** | 49.60 ± 0.18 | +0.37 | – |
| DoRA | 1.1247e-4 (best) | 66.03 | 33.38 | **49.70** | 49.45 ± 0.25 | +0.25 | −0.26 |
| Init[AB] | 1.1247e-4 (best) | 66.26 | 32.00 | **49.13** | 49.29 ± 0.23 | −0.16 | −0.84 |
| PiSSA | 2e-5 (best) | 66.03 | 32.06 | **49.05** | 49.43 ± 0.19 | −0.38 | −0.92 |
| MiLoRA | 6.3246e-5 (best) | 65.20 | 32.84 | **49.02** | 49.17 ± 0.38 | −0.15 | −0.95 |
| LoRA | 2e-5 | 63.38 | 33.18 | **48.28** | 48.37 ± 0.19 | −0.09 | −1.69 |
| PiSSA | 2e-4 | 62.77 | 25.02 | **43.90** | 43.84 ± 0.28 | +0.05 | −6.07 |

The criterion, applied:

| Part | Paper | Ours | Refuted if | Result |
|---|---|---|---|---|
| Largest gap between LoRA and a variant, best rates | 0.43 | **0.95** | clearly more than ~1 | holds, narrowly |
| PiSSA at 2e-4 vs its own best | −5.59 | **−5.15** | within seed noise | holds |

**Comparing at one shared rate gives either answer.** At 2e-5 PiSSA looks 0.77 points better than LoRA (paper: 1.06). At 2e-4 it looks 6.07 points worse (paper: 5.76).

## How certain is this?

We resampled the test questions to see how much the gaps depend on which questions were asked (paired bootstrap, [`analyze.py`](analyze.py)). This covers question luck only, not training noise.

| Gap | Points | 95% interval |
|---|---|---|
| DoRA − LoRA, best rates | −0.26 | −1.25 to +0.69 |
| Init[AB] − LoRA, best rates | −0.83 | −1.97 to +0.26 |
| PiSSA − LoRA, best rates | −0.92 | −1.99 to +0.12 |
| MiLoRA − LoRA, best rates | −0.94 | −2.08 to +0.12 |
| PiSSA at 2e-4 − PiSSA at 2e-5 | −5.15 | −6.50 to −3.77 |

- **The learning-rate part is solid.** The drop is many times larger than the noise.
- **"LoRA is enough" holds, but one seed is weak evidence for it.** Every best-rate interval includes zero, so we can't rank the methods. The intervals also reach about −2, so our runs alone can't rule out a gap above 1 point. In every case the gap would favour LoRA. The paper's three seeds put the gaps at 0.15–0.43.

(Some gaps here differ by 0.01 from the table above because the scorer rounds each accuracy first.)

## What happens to PiSSA at LoRA's rate

- **The loss jumps early.** It falls to about 0.21 at first, then climbs to about 0.28 by step 100. The rate reaches full size at step 48. The same method at 2e-5 tracks LoRA's curve closely.
- **The final loss hides the damage.** Over the last 100 steps PiSSA at 2e-4 averages 0.168, against 0.161 for LoRA at 2e-4 and 0.177 for LoRA at 2e-5. Yet it scores 4.4 points below that last run.
- **Most of the loss in accuracy is on MATH:** 32.06 → 25.02, against 66.03 → 62.77 on GSM8K. On MATH, LoRA at 2e-4 solves 685 problems that PiSSA at 2e-4 misses; the reverse happens 321 times.
- **PiSSA starts with bigger matrices.** The 128 directions it trains hold about 51% of a query matrix's squared singular values (MiLoRA's hold 0.5%). For equal-sized steps in A and B, we calculate that the layer's weight moves about 3.5× further than with LoRA ([`init_geometry.py`](init_geometry.py)). This is a rough picture, not a reproduction of the paper's Hessian analysis, which finds about 10× higher curvature.

## Setup

- **Code:** the authors' unmodified `train.sh` and `test.sh` from [yuang-lee/lr-matters-lora](https://github.com/yuang-lee/lr-matters-lora) @ `d007318`, called by [`run.py`](run.py). The repo has no licence, so [`setup_upstream.sh`](setup_upstream.sh) downloads it instead of us copying it here.
- **Training:** rank 128, alpha 128, no dropout, all seven linear layers per block; AdamW, cosine schedule with 3% warmup, max length 512, global batch 64, 1,563 steps.
- **Test:** GSM8K (1,319 problems) and MATH (5,000), greedy decoding with vLLM, the authors' scorer. Only text after "The answer is:" counts. On MATH, 86–89% of answers include that line in every run; on GSM8K, about 99%.
- **Hardware:** one Modal GPU per run. Six runs used an H100 80GB; PiSSA at 2e-4 used an A100 40GB. The paper used four RTX 3090 or A6000.
- **Cost:** $17.28 of Modal credit in total, including one failed start. Each run took 25–53 minutes.

Checks before the paid runs (laptop, RTX 5060): all five methods start from the same loss (0.438–0.439); splitting the batch differently gives the same first-step loss (0.4555 vs 0.4554); the correct answers score 100% (GSM8K) and 99.98% (MATH) through the scorer.

## Deviations, stated honestly

- **One seed instead of three**, because of budget.
- **No learning-rate search.** We used the paper's best rate for each method and tested two rates only for LoRA and PiSSA. So we confirm the scores at those rates, but not independently that they are the best ones.
- **Different and mixed GPUs** (H100 and A100), one per run instead of four. The global batch is still 64, in chunks of 16 or 32 instead of 4 per GPU.
- **Library versions:** CUDA 12.8 build of PyTorch instead of 12.6, and an older numpy, because the authors' pinned version conflicts with vLLM. The rest of the main training and test libraries match the authors' pins.
- **A stub `nvcc` in the Modal image.** DeepSpeed reads a version number from it on import. Nothing is compiled with it.
- **Not covered:** the paper's other models, tasks, ranks, batch sizes and methods, and its Hessian analysis.

## What's in this Space

| path | what |
|---|---|
| [`explainer.html`](explainer.html) | Visual explainer: LoRA, the variants, and why their learning rates differ. |
| [`run.py`](run.py) | **The run script.** Trains and scores one method at one rate with the authors' scripts. |
| [`modal_app.py`](modal_app.py), [`spawn.py`](spawn.py), [`status.sh`](status.sh) | Run it on Modal, one GPU per run. |
| [`setup_upstream.sh`](setup_upstream.sh), [`download.py`](download.py) | Fetch the authors' code, the model and the data at fixed versions. |
| [`summarize.py`](summarize.py), [`analyze.py`](analyze.py), [`init_geometry.py`](init_geometry.py), [`plot.py`](plot.py) | Compare with Table 7, analyse the answers, and draw the figure. |
| [`results/claim_results.json`](results/claim_results.json), [`results/summary.md`](results/summary.md), [`results/analysis.json`](results/analysis.json) | Reported and measured numbers. |
| [`results/modal/runs/`](results/modal/runs/) | Per run: settings, scores, loss at every step, all 6,319 answers, full log, GPU and package list. |
| [`results/laptop_dev/`](results/laptop_dev/), [`logs/`](logs/) | Laptop checks and Modal logs, including the failed first start. |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Environment (torch 2.7.1, transformers 4.56.0, peft 0.17.1, vLLM 0.10.1.1). |

## Agent trace

[enseven/repro-2602.04998-lora-lr-trace](https://huggingface.co/datasets/enseven/repro-2602.04998-lora-lr-trace): the Claude Code session with personal data removed. It ends just before the participant's finished takeaway came back. In the logs here, home-folder paths and the Modal workspace name are masked.

## Reproduce

```bash
uv sync --group cloud
bash setup_upstream.sh && uv run python download.py                  # authors' code, model, data
uv run --group cloud modal deploy modal_app.py                       # H100 by default
uv run --group cloud python spawn.py LoRA   2.0000e-4 1 --per-bs 32
uv run --group cloud python spawn.py LoRA   2.0000e-5 1 --per-bs 32
uv run --group cloud python spawn.py PiSSA  2.0000e-5 1 --per-bs 32
uv run --group cloud python spawn.py PiSSA  2.0000e-4 1 --per-bs 32
uv run --group cloud python spawn.py InitAB 1.1247e-4 1 --per-bs 32
uv run --group cloud python spawn.py MiLoRA 6.3246e-5 1 --per-bs 32
uv run --group cloud python spawn.py DoRA   1.1247e-4 1 --per-bs 16
uv run --group cloud modal run modal_app.py --task fetch             # results into results/modal
uv run python summarize.py && uv run python analyze.py && uv run python init_geometry.py
uv run --no-project --with matplotlib python plot.py
```

`--per-bs` is the chunk size that fits in memory. `modal_app.py` defaults to 16, which LoRA and PiSSA at 2e-4 used.
