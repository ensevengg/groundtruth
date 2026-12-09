---
title: "Repro 2610.33647: FuseLSE log-sum-exp"
emoji: ⚡
colorFrom: indigo
colorTo: gray
sdk: static
pinned: false
license: mit
short_description: Reproducing FuseLSE's 1.8-2.1x speedup over torch.compile
---

# Reproduction: Speeding up Log-Sum-Exp: Kernel Fusion at the Memory Wall (arXiv [2610.33647](https://arxiv.org/abs/2610.33647))

**Verdict: `verified`**. On H100 and H200, FuseLSE is 1.79–1.83× faster than `torch.compile` and 1.91–1.93× faster than JAX/XLA at (512, 128,256) fp32. That sits at the claimed 1.8–2.1× and well clear of the claim card's falsification line (< ~1.5×). The absolute latencies match the paper's Table 6 to within 3%. **Caveat:** the claim holds only for the authors' non-robust kernel. The NaN/inf-safe variant, which their drop-in wrapper uses by default, gets just 1.06–1.39× (see [Findings](#findings-beyond-the-claim)).

**Explainer:** [a visual walkthrough of the reproduction](https://enseven-repro-2610-33647-fuselse.static.hf.space/explainer.html) (`explainer.html` in this Space). It covers why one pass beats two and shows every result as an interactive chart.

## Takeaway

tldr; Instead of torch.compile's kernel running twice through a row of data, to find the max in one go and calculate the sum in another, FuseLSE uses a one pass kernel, by maintaining a running sum and max together and update the values (max replaced, sum rescaled) if a new, bigger max is discovered along the way.

The paper claims that the FuseLSE kernel at 512 × 128,256, float32 beats torch.compile and JAX/XLA by 1.8-2.1x. From our runs on Modal's H100 and H200, we can confirm that the claim holds. 

We wrote our own one-pass Triton kernel to test alongside the FuseLSE kernel as well, and it ran just as fast. FuseLSE landed at 0.0915ms compared to our Triton kernel landing at 0.0913ms on an H100 (FuseLSE took 0.0674ms and our Triton kernel took 0.0667ms on the H200). **The speedup comes from reading the data once**, unlike the compiler's two pass technique. We could not test the paper's claim on the V100 since Modal doesn't offer that GPU.

## The claim (from the hackathon claim card)

> At (B, N) = (512, 128,256) float32, the single-pass FuseLSE kernel is 1.8-2.1x faster per call than both compiler-fused baselines (compile time excluded) on V100, H100 and H200: 0.310 vs. 0.605 (torch.compile) / 0.651 ms (XLA) on V100, 0.0894 vs. 0.163 / 0.184 ms on H100, and 0.0674 vs. 0.120 / 0.134 ms on H200. It is also 6.3-6.9x faster than eager torch.logsumexp on all four GPUs.
>
> **Falsification criterion:** on any of V100, H100 or H200 … FuseLSE is less than ~1.5x faster than torch.compile or JAX/XLA, or less than ~4x faster than eager.

## Results: paper vs. ours

Per-call latency in ms at (512, 128,256) fp32, inputs U(−100, 0). Each value is the median over 10 input seeds. Each seed's value is the mean of 200 back-to-back calls after 20 warm-ups, timed with CUDA events. That per-seed protocol is the authors' own (`run_microbenchmark.py`). Across the 10 seeds, the speedup over `torch.compile` varied by less than 0.5%.

| | Paper H100 | **Ours H100** (torch 2.14.1, JAX 0.12.1) | **Ours H100** (torch 2.8.0, JAX 0.7.1 = paper's versions) | Paper H200 | **Ours H200** (torch 2.14.1, JAX 0.12.1) |
|---|---|---|---|---|---|
| eager `torch.logsumexp` | 0.584 | 0.5897 | 0.5899 | 0.462 | 0.4607 |
| `torch.compile` | 0.163 | 0.1670 | 0.1672 | 0.120 | 0.1208 |
| JAX/XLA `jax.nn.logsumexp` | 0.184 | 0.1769 | 0.1776 | 0.134 | 0.1290 |
| **FuseLSE** (authors' kernel) | **0.0894** | **0.0915** | **0.0919** | **0.0674** | **0.0674** |
| FuseLSE vs `torch.compile` | 1.83× | **1.83×** | **1.82×** | 1.78× | **1.79×** |
| FuseLSE vs JAX/XLA | 2.06× | **1.93×** | **1.93×** | 1.99× | **1.91×** |
| FuseLSE vs eager | 6.53× | **6.45×** | **6.42×** | 6.86× | **6.84×** |

All methods agree with an fp64 reference: FuseLSE's max absolute error is 3.3e-6, and every other method's is ≤ 3.5e-7.

### Scale and coverage, stated honestly
- **V100 was not tested.** Modal has no V100s. The claim card lists V100, H100 and H200, so this reproduction covers 2 of the 3.
- **B300 was not tested.** It's in Table 6 but not in the claim's speedup range.
- **Seeds:** we time 10 seeds and report the median. The authors' released script times a single seed (42), and their 20 seeds are used only for accuracy.
- **The torch.compile and JAX baselines are our own code.** The authors' repo has the FuseLSE kernel but not the script behind Table 6's `torch.compile` and XLA numbers, so we wrote them as the claim card describes: `torch.compile(torch.logsumexp, dynamic=False)` and `jax.jit(jax.nn.logsumexp)`, with compile time excluded.

## Findings beyond the claim

| (512, 128,256) | H100 (torch 2.14.1) | H100 (torch 2.8.0) | H200 (torch 2.14.1) |
|---|---|---|---|
| **FuseLSE `robust=True`** vs `torch.compile` | 1.38× | 1.39× | **1.06×** |
| FuseLSE vs `torch.compile(mode="max-autotune-no-cudagraphs")` | 1.70× | 1.82× | 1.65× |
| Our Triton single-pass kernel vs `torch.compile` | 1.83× | 1.74× | 1.81× |
| `torch.sum` (one read of the input, roofline) | 0.0900 ms | 0.0903 ms | 0.0656 ms |

1. **The NaN/inf-safe kernel is much slower than documented.** The authors' README says `robust=True` handles all ±inf/NaN cases "at ~3% extra time". It is also the default in `make_fuselse_logsumexp`. We measured +32% on H100 and +69% on H200. With it, the speedup over `torch.compile` falls to 1.38× on H100 and 1.06× on H200. Both are below the claim card's 1.5× line. The paper's headline numbers use the non-robust `onepass_lse_float`, which skips the special-value checks.
2. **The speedup comes from the single pass, not from the pairwise formula.** We wrote an independent Triton kernel ([`lse_triton.py`](lse_triton.py)) that uses a different single-pass update: an online running max and sum, with 1 exp per element and 1 log per row, where FuseLSE does 1 exp and 1 log per element. It matches FuseLSE at the claim shape (0.0913 vs 0.0915 ms on H100, 0.0667 vs 0.0674 ms on H200). Both run at `torch.sum` speed, about 2.9 TB/s on H100 and 3.9–4.0 TB/s on H200. In other words, they are bandwidth-bound.
3. **Why `torch.compile` is slower:** Inductor fuses logsumexp into one kernel, but that kernel loops over each row twice, first to find the max and then to sum `exp(x - max)`. So it reads the input from memory twice (see [`results/evidence/inductor_logsumexp_torch2.14.1.py`](results/evidence/inductor_logsumexp_torch2.14.1.py)). This matches the paper's account of a "two-pass max-then-sum structure".
4. **Newer PyTorch narrows the gap a little.** On torch 2.14.1, `max-autotune` makes the compiled kernel 7–9% faster. On torch 2.8.0 it changes nothing. FuseLSE still leads by ≥ 1.65×.
5. **N sweep at B = 512** (H100 and H200, 3 seeds, in `results.json`): at N ≤ 16,384, every call takes under about 0.1 ms. At those sizes the back-to-back timing is dominated by launch overhead (our Triton kernel's Python launch path costs about 20 µs), so treat small-N numbers as dispatch-bound. We also noticed that `torch.compile` at N = 65,536 is as slow as eager (0.316 ms on H100). We did not investigate this further.

## What's in this Space

| path | what |
|---|---|
| [`bench.py`](bench.py) | **The one script.** Sanity check vs fp64, kernel-count profile, and timing of eager, `torch.compile` (default and max-autotune), JAX/XLA, FuseLSE (both variants), our Triton kernel and `torch.sum`. Writes `results.json` and `summary.md`. |
| [`modal_app.py`](modal_app.py) | Runs `bench.py` on a Modal GPU with either the current stack or the paper's stack. |
| [`lse_triton.py`](lse_triton.py) | Our independent single-pass Triton kernel (the ablation). |
| [`third_party/fuselse/`](third_party/fuselse/) | The authors' kernel, **unmodified**, from [lingyunyao/fuselse](https://github.com/lingyunyao/fuselse) @ `5a4d912` (MIT). |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Local environment (Python 3.12, torch 2.14.1+cu130). The Modal images are pinned in `modal_app.py`, and each run's exact versions are in its `results.json → env`. |
| [`results/`](results/) | `results.json` and `summary.md` per run, plus the Inductor kernel dump. |
| [`logs/`](logs/) | Full stdout and stderr of every GPU run, plus [`failed-runs.md`](logs/failed-runs.md). |

## Reproduce

```bash
uv sync --group cloud                      # Python 3.12, torch 2.14.1+cu130 (needs nvcc 13.x for the CUDA extension)
uv run bench.py --sweep                    # any local NVIDIA GPU (not valid for the claim unless it's V100/H100/H200)
uv run modal run modal_app.py --gpu H100 --extra "--sweep"
uv run modal run modal_app.py --gpu H200 --extra "--sweep"
uv run modal run modal_app.py --gpu H100 --torch-stack paper   # torch 2.8.0 + JAX 0.7.1
```

Each Modal run takes about 1.5 minutes of GPU time: kernel and compile builds, then about 10 s of timing.

## Runs

| run | hardware | software | result |
|---|---|---|---|
| [`modal-h100-current-20261203-230952`](logs/modal-h100-current-20261203-230952.log) | Modal H100 80GB HBM3 | torch 2.14.1+cu130, triton 3.8.0, JAX 0.12.1 | ok |
| [`modal-h100-paper-20261203-231119`](logs/modal-h100-paper-20261203-231119.log) | Modal H100 80GB HBM3 | torch 2.8.0+cu128, triton 3.4.0, JAX 0.7.1 | ok |
| [`modal-h200-current-20261203-231147`](logs/modal-h200-current-20261203-231147.log) | Modal H200 | torch 2.14.1+cu130, triton 3.8.0, JAX 0.12.1 | ok |
| `local-rtx5060` | RTX 5060 Laptop (dev only, not a claim GPU) | torch 2.14.1+cu130 | ok: 1.68× vs compile, 6.41× vs eager ([summary](results/local-rtx5060/summary.md)) |
| first Modal attempt | Modal H100 | — | failed before running, see [`logs/failed-runs.md`](logs/failed-runs.md) |

## Agent

The agent was Claude Code (Claude Opus 5.5), run by a human who chose the paper, set up compute and approved spending. All experiments ran on **Modal**. Agent trace: [`enseven/repro-2610.33647-fuselse-trace`](https://huggingface.co/datasets/enseven/repro-2610.33647-fuselse-trace).
