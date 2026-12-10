---
title: "Repro 2605.18753: DashAttention"
emoji: 🎯
colorFrom: red
colorTo: gray
sdk: static
pinned: false
license: bsd-3-clause
short_description: DashAttention Table 5 speedups vs FA3 on H100
---

# Reproduction: DashAttention (arXiv [2605.18753](https://arxiv.org/abs/2605.18753)), Table 5 kernel speed

**Verdict: `falsified`**. The claim card's falsification test is met: at 75% sparsity, DashAttention's prefill is **0.32–0.40× FlashAttention-3**, meaning 2.5–3× *slower*. The paper reports 1.34–1.63× faster. DashAttention is also within 10% of InfLLMv2 (0.99–1.10×). Both results held in all three full runs on a Modal H100. **The decode half of the claim does reproduce.** DashAttention decode is 1.37–3.44× faster than FA3 (paper: 1.54–3.36×), and it beats InfLLMv2 in every cell.

## Takeaway

tldr; The DashAttention claims in the paper hold on the decode side of things, but fail on the prefill (0.32–0.40x against the paper's 1.34–1.63x, at 75% sparsity). The claims from the paper are hence falsified.

### Prefill: why it fails

FA3 only computes the lower triangle of chunks, so a kernel doing about 22% of the full grid of chunks (75% sparsity) is doing around 44% of FA3's work. If DashAttention did 44% of the work done by FlashAttention-3, it would be around 2.3x faster, but it doesn't because the released attention kernel runs at about 15-17% of FA3's efficiency. The routing stage (Stage 1) adds more time to the whole process, about 1.4ms of the 9.1ms at 16K, thus increasing the time further.

At 75% sparsity, DashAttention prefill is within 10% of InfLLMv2. Hence, DashAttention has a speedup of 0.99-1.10x over InfLLMv2, where the paper shows a clear lead. This tie is the claim card's second falsification condition. The paper's lead over InfLLMv2 at 75% was 1.34-1.57x.

### Why our numbers differ from the paper's

We also found something more interesting: DashAttention, InfLLMv2 and NSA all miss their paper speedups by a similar factor of about 2.5-4x. This points at the paper's dense FA3 timing, not at DashAttention alone.
Our FA3 was also normal for an H100, at about 690 TFLOPS.

To get to the paper's claimed numbers, the dense run would have to take about 12ms (comes from our DashAttention time 9.1ms multiplied by the paper's 1.34x) at 16K. Only PyTorch's slow memory efficient backend takes that long.
**One thing we'd clarify here, this is a hypothesis, because the authors didn't release their benchmark script.**

### Decode: why it holds

Decode holds because it is limited by memory reads, so skipping 75-94% of the KV cache saves time almost directly. The numbers we got are 1.37-3.44x vs the paper's 1.54-3.36x, with the 96K/93.75% cell matching. **DashAttention beats InfLLMv2 in every decode cell.**

### How sure we are

Just to be sure of the numbers, we re-ran the same experiment 3 times, and all 3 full runs gave the same verdict, including one modified to retune the kernels every cell.

Some caveats we had:
- We ran on an H100 instead of the paper's GH200. They use the same Hopper GPU chip, and since prefill is compute bound, the GH200's faster memory won't explain a 4x gap.
- The released routing kernel crashes at 96K, so we needed a one line int64 fix to get that column's numbers.

## The claim (from the hackathon claim card)

> Table 5 (GH200, bf16, 32 query / 2 KV heads, head dim 128, chunk 64): DashAttention's attention kernel is faster than FlashAttention-3 at every context length and sparsity, in both prefill (1.34–3.09×) and decode (1.54–3.36×), and faster than the InfLLMv2 and NSA kernels.
>
> **Falsification criterion:** on a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K–96K (e.g. speedup over FA3 below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.

| Falsification test (run 1) | Result | Met? |
|---|---|---|
| Prefill at 75%, DashAttention vs FA3, 16K / 32K / 64K / 96K | 0.33 / 0.32 / 0.32 / 0.35× | **yes**, every cell is below 1.2× |
| Prefill at 75%, DashAttention vs InfLLMv2 | 1.09 / 1.02 / 1.02 / 1.00× | **yes**, every cell is within 10% |
| Decode: InfLLMv2 matches or beats DashAttention | DashAttention is 1.69–5.33× faster than InfLLMv2 in all 12 cells | no |

## Setup

- **Hardware:** Modal H100 80GB HBM3 (sm_90). The paper used a GH200, which has the same Hopper SM and 132 SMs, but faster HBM. Modal does not offer a GH200. Prefill at these sizes is compute-bound (FA3 runs at about 690 TFLOPS here), so the GH200's extra memory bandwidth can't explain a 4× prefill gap.
- **Software:** the paper's efficiency stack from App. B.2: torch 2.10.0, Triton 3.6.0, bf16. We use CUDA 13.0, where the paper used 13.2.
- **Shapes:** Hq = 32, Hkv = 2, D = 128, chunk 64. N ∈ {16K, 32K, 64K, 96K}, sparsity s ∈ {75, 87.5, 93.75}%. The top-k baselines use k = (1 − s)·N/64. Prefill runs at batch 1 and decode at batch 24.
- **Timing:** as App. B.2 describes, every kernel is wrapped in `torch.compile` and timed with `triton.testing.do_bench`. Each cell gets 5 independent `do_bench` calls and we report the median. Prefill uses causal attention.
- **What is timed for DashAttention:** all three stages: chunk summaries (Stage 0), α-entmax routing (Stage 1) and masked attention (Stage 2). Stage 2 consumes a random bit-packed mask with the same top-k as the baselines, as App. B.2 specifies. App. B.2 says prefill runs at batch 1 "to keep the Stage 1 chunk-score tensor within memory at N=96K", which only makes sense if routing is inside the timed region. We also report Stage 2 alone as a diagnostic.
- **Baselines:**
  - **FlashAttention-3:** prebuilt Hopper kernel from the HF kernels hub (`kernels-community/flash-attn3`).
  - **InfLLMv2:** the official CUDA kernels ([OpenBMB/infllmv2_cuda_impl](https://github.com/OpenBMB/infllmv2_cuda_impl) @ `93cf2ec`), built for sm_90. The full selection pipeline is timed: mean-compress K, stage-1 scores, max-pool, top-k, then sparse attention.
  - **NSA:** the open-source Triton kernels ([XunhaoLai/native-sparse-attention-triton](https://github.com/XunhaoLai/native-sparse-attention-triton) @ `9bea856`): compressed attention, then top-k sparse attention.
  - Both top-k baselines force the first block and the 2 local blocks.

## Results: prefill (batch 1), run 1

Each cell shows our median time, then our speedup over FA3 in brackets, then the paper's speedup for the same cell. Speedups above 1× mean faster than FA3.

### 75% sparsity

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all stages) | 9.1 ms (0.33×) · paper 1.34× | 36.9 ms (0.32×) · paper 1.39× | 149.1 ms (0.32×) · paper 1.55× | 340.6 ms (0.35×) · paper 1.63× |
| DashAttention, Stage 2 only | 7.6 ms (0.40×) | 31.1 ms (0.39×) | 126.5 ms (0.38×) | 290.0 ms (0.41×) |
| **InfLLMv2** | 9.9 ms (0.30×) · paper 0.96× | 37.6 ms (0.32×) · paper 1.04× | 152.1 ms (0.32×) · paper 1.01× | 341.8 ms (0.34×) · paper 1.04× |
| **NSA** | 10.8 ms (0.28×) · paper 0.71× | 39.5 ms (0.30×) · paper 0.76× | 162.7 ms (0.29×) · paper 0.82× | 403.2 ms (0.29×) · paper 0.82× |

### 87.5% sparsity

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all stages) | 5.7 ms (0.53×) · paper 2.09× | 22.8 ms (0.52×) · paper 2.11× | 91.4 ms (0.52×) · paper 2.28× | 207.6 ms (0.57×) · paper 2.34× |
| DashAttention, Stage 2 only | 4.2 ms (0.71×) | 17.0 ms (0.70×) | 68.9 ms (0.70×) | 157.0 ms (0.75×) |
| **InfLLMv2** | 6.3 ms (0.48×) · paper 1.63× | 24.0 ms (0.50×) · paper 1.67× | 91.1 ms (0.53×) · paper 1.77× | 210.1 ms (0.56×) · paper 1.73× |
| **NSA** | 6.9 ms (0.44×) · paper 1.23× | 24.9 ms (0.48×) · paper 1.25× | 96.5 ms (0.50×) · paper 1.33× | 239.7 ms (0.49×) · paper 1.31× |

### 93.75% sparsity

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense) | 3.0 ms | 12.0 ms | 47.9 ms | 117.7 ms |
| **DashAttention** (all stages) | 3.9 ms (0.77×) · paper 2.87× | 15.1 ms (0.79×) · paper 2.94× | 59.4 ms (0.81×) · paper 3.02× | 134.0 ms (0.88×) · paper 3.09× |
| DashAttention, Stage 2 only | 2.4 ms (**1.25×**) | 9.3 ms (**1.29×**) | 36.8 ms (**1.30×**) | 83.5 ms (**1.41×**) |
| **InfLLMv2** | 4.4 ms (0.68×) · paper 2.40× | 15.5 ms (0.77×) · paper 2.78× | 59.8 ms (0.80×) · paper 2.86× | 132.1 ms (0.89×) · paper 3.06× |
| **NSA** | 4.9 ms (0.62×) · paper 1.91× | 15.8 ms (0.76×) · paper 2.19× | 60.9 ms (0.79×) · paper 2.24× | 142.5 ms (0.83×) · paper 2.32× |

## Results: decode (batch 24, one new token), run 1

| Method | 16K | 32K | 64K | 96K |
|---|---|---|---|---|
| **FlashAttention-3** (dense) | 0.185 ms | 0.355 ms | 0.695 ms | 1.03 ms |
| **DashAttention**, 75% | 0.135 ms (**1.37×**) · paper 1.54× | 0.236 ms (**1.51×**) · paper 1.69× | 0.454 ms (**1.53×**) · paper 1.97× | 0.652 ms (**1.58×**) · paper 1.96× |
| **DashAttention**, 87.5% | 0.101 ms (**1.82×**) · paper 1.67× | 0.167 ms (**2.13×**) · paper 2.26× | 0.297 ms (**2.34×**) · paper 2.69× | 0.425 ms (**2.43×**) · paper 2.72× |
| **DashAttention**, 93.75% | 0.077 ms (**2.40×**) · paper 1.93× | 0.128 ms (**2.78×**) · paper 2.69× | 0.221 ms (**3.15×**) · paper 3.27× | 0.309 ms (**3.34×**) · paper 3.36× |
| **InfLLMv2**, 75% | 0.463 ms (0.40×) · paper 1.20× | 0.576 ms (0.62×) · paper 1.46× | 0.833 ms (0.83×) · paper 1.59× | 1.10 ms (0.94×) · paper 1.73× |
| **InfLLMv2**, 93.75% | 0.411 ms (0.45×) · paper 1.73× | 0.465 ms (0.76×) · paper 2.29× | 0.567 ms (**1.22×**) · paper 2.92× | 0.694 ms (**1.49×**) · paper 3.10× |
| **NSA**, 75% | 0.315 ms (0.59×) · paper 0.40× | 0.423 ms (0.84×) · paper 0.57× | 0.634 ms (**1.10×**) · paper 0.71× | 0.841 ms (**1.23×**) · paper 0.80× |
| **NSA**, 93.75% | 0.347 ms (0.53×) · paper 0.46× | 0.371 ms (0.96×) · paper 0.73× | 0.509 ms (**1.36×**) · paper 1.12× | 0.605 ms (**1.71×**) · paper 1.34× |

Every cell, including 87.5% for the baselines and Stage 2 alone, is in [`results/modal-h100-full-default-20261207-194241/summary.md`](results/modal-h100-full-default-20261207-194241/summary.md). DashAttention decode lands within about 25% of the paper in every cell (from 22% below to 24% above), and its biggest speedup matches (3.34× vs 3.36× at 96K / 93.75%). Our InfLLMv2 decode is much slower than the paper's (0.40–1.49× vs 1.20–3.10×), so DashAttention's lead over InfLLMv2 is bigger here than the paper reports.

## Three runs, same conclusion

DashAttention (all stages) speedup over FA3. Run 1 and run 2 are identical setups in separate containers. Run 3 adds `--retune`, explained below.

| | run 1 | run 2 (repeat) | run 3 (`--retune`) | paper |
|---|---|---|---|---|
| prefill 75%, 16K / 96K | 0.33 / 0.35× | 0.34 / 0.35× | 0.39 / 0.40× | 1.34 / 1.63× |
| prefill 93.75%, 16K / 96K | 0.77 / 0.88× | 0.79 / 0.87× | 0.91 / 1.01× | 2.87 / 3.09× |
| prefill 75%, DashAttention vs InfLLMv2 (range) | 1.00–1.09× | 1.01–1.10× | 0.99–1.08× | 1.34–1.57× |
| decode 75%, 16K / 96K | 1.37 / 1.58× | 1.40 / 1.62× | 1.36 / 1.58× | 1.54 / 1.96× |
| decode 93.75%, 16K / 96K | 2.40 / 3.34× | 1.82 / 3.44× | 2.41 / 3.34× | 1.93 / 3.36× |

**What `--retune` checks.** The released kernels autotune with `key=["D_HEAD"]` (or `GROUPS` / `D`). So within one process, the Triton config picked on the first cell (75% sparsity) is reused for 87.5% and 93.75%. Run 3 clears every Triton autotune cache and all `torch.compile` state before each cell. That speeds up DashAttention prefill by 15–20%, but InfLLMv2 and NSA got about 10% faster in that container as well. The conclusion doesn't change: DashAttention stays below FA3 at 75% and 87.5% and only ties it at 93.75%. The one noisy decode cell (16K at 93.75%, 1.82× vs 2.40×) is a 0.08 ms kernel.

Each run's full tables, with all four methods and every cell, are in its `summary.md`:
[run 1](results/modal-h100-full-default-20261207-194241/summary.md) ·
[run 2](results/modal-h100-full-default-20261209-032903/summary.md) ·
[run 3](results/modal-h100-full-retune-20261209-033021/summary.md).

## Why prefill misses: our analysis

1. **Every sparse method misses by the same factor.** DashAttention, InfLLMv2 and NSA all land 2.5–4× below their paper speedups over FA3, while staying close to each other. If DashAttention's kernel were simply slow on H100, InfLLMv2's official CUDA kernels wouldn't miss by the same factor. A shared factor points at the denominator: the dense FA3 time behind the paper's Table 5.
2. **Our FA3 is normal.** Causal FA3 takes 3.0 ms at 16K (2.2 TFLOP, about 690 TFLOPS). We timed other dense variants on the same shapes ([diag run log](results/modal-h100-diag-default-20261207-191109/run.log)):

   | dense kernel, prefill 16K | time |
   |---|---|
   | FA3 causal (eager or compiled) | 3.1 ms |
   | SDPA cuDNN causal | 3.7 ms |
   | FA3 **non**-causal | 6.2 ms |
   | SDPA flash (FA2) causal | 6.4 ms |
   | SDPA memory-efficient causal | 12.6 ms |

   With our DashAttention time (9.1 ms), the paper's 1.34× would need a dense time of about 12.2 ms. Only the memory-efficient SDPA backend is that slow. FA2 or a non-causal FA3 would still leave DashAttention below 1×. This is a hypothesis: the paper's benchmark script isn't released, so we can't check what was actually timed.
3. **"75% sparsity" is not 75% less work than causal FA3.** Top-k counts all N/64 chunks, but a causal query only sees the chunks behind it, and early queries keep every past chunk. Summed over the triangle, the sparse kernels still do **44%** of causal FA3's work at "75%" (7/16), 23% at 87.5% (15/64) and 12% at 93.75% (31/256). To be 1.34× faster than FA3 at 75%, a sparse kernel would need to run at about 59% of FA3's per-FLOP efficiency. The released Stage 2 kernel runs at about 15–17%. It processes one query token per program, with the 16 heads of a GQA group as the 16-row tile, where FA3 uses 128-row query tiles with Hopper-specific warp specialisation.
4. **Decode is different.** Decode is bound by memory bandwidth, so skipping 75–94% of the KV cache maps almost directly to time saved. That's why the decode speedups reproduce.

## Deviations and fixes, stated honestly

- **H100 instead of GH200.** Same SM architecture, see Setup.
- **One-line patch to the released code.** At N = 96K, the released prefill routing kernel (`_entmax_prefill_kernel`) indexes a 4.8e9-element score tensor with int32 offsets and crashes ("illegal memory access"). We cast the offsets to int64 ([`patches/`](patches/), documented in [`third_party/dash_attention/UPSTREAM.md`](third_party/dash_attention/UPSTREAM.md)). It changes no arithmetic, and the correctness tests still pass. Without it, the 96K prefill column can't be measured with the released code.
- **InfLLMv2 runs eagerly.** Its C++ ops can't be traced by `torch.compile` (`torch.Stream` has no `cuda_stream` under Dynamo), so its 24 cells fall back to eager and are recorded as such in `results.json`. This doesn't affect the verdict. In decode DashAttention beats it anyway, and in prefill it ties DashAttention.
- **The benchmark harness is ours.** The authors released the kernels ([fasa-org/dash-attention](https://github.com/fasa-org/dash-attention) @ `5e1c551`, BSD-3) and checkpoints, but not the Table 5 script. [`bench.py`](bench.py) follows App. B.2 as closely as we could. The random mask (diagonal chunk plus k random past chunks per query row, matched to the baselines' top-k) is our reading of "matches the effective sparsity used by the top-k baselines".
- **Correctness before speed.** DashAttention's kernels match a float64 PyTorch reference of all three stages ([`reference.py`](reference.py), [`tests/test_correctness.py`](tests/test_correctness.py)). InfLLMv2, NSA and FA3 each match dense attention when top-k covers every block ([`tests/test_baselines.py`](tests/test_baselines.py)). All 22 tests pass on the H100 ([log](logs/modal_tests_rerun.log)).
- **Not covered:** the paper's accuracy results (RULER, HELMET). They aren't part of the claim card.

## What's in this Space

| path | what |
|---|---|
| [`bench.py`](bench.py) | **The benchmark.** Runs the Table 5 grid for FA3, DashAttention (all stages and Stage 2 only), InfLLMv2 and NSA, and writes `results.json`. |
| [`summarize.py`](summarize.py) | Compares `results.json` with the paper's Table 5 and evaluates the falsification test. Writes `summary.md` and `summary.json`. |
| [`baselines.py`](baselines.py) | FA3, InfLLMv2 and NSA wrappers for prefill and decode. Metadata is built outside the timed region. |
| [`modal_app.py`](modal_app.py) | The Modal H100 image (CUDA 13.0, torch 2.10.0, Triton 3.6.0, InfLLMv2 built for sm_90) and the tasks `tests`, `smoke`, `full` and `diag`. |
| [`build_infllmv2.sh`](build_infllmv2.sh) | Pinned build of the official InfLLMv2 kernels, including the CUTLASS fix it needs. |
| [`diag_dense.py`](diag_dense.py) | Times the dense-baseline variants and each DashAttention stage separately. |
| [`reference.py`](reference.py), [`tests/`](tests/) | float64 reference and correctness tests. |
| [`third_party/`](third_party/) | The authors' `dash_attn` (with the int64 patch) and the NSA Triton ops, each with an `UPSTREAM.md`. |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`requirements-modal.txt`](requirements-modal.txt) | Environment. The Modal image installs the exact versions from the lock. |
| [`results/claim_results.json`](results/claim_results.json) | Paper value vs ours for every Table 5 cell (DashAttention and InfLLMv2 speedups over FA3), across all three runs. |
| [`results/`](results/) | One folder per GPU run, with `results.json`, `summary.md`, `nvidia-smi.txt`, `pip-freeze.txt`, the InfLLMv2 build log and the full `run.log`. |
| [`logs/`](logs/) | Local logs (laptop correctness, builds) and the Modal client logs. |

## Reproduce

```bash
uv sync --group baselines --group cloud
uv run pytest tests                                                   # any NVIDIA GPU; InfLLMv2/NSA prefill tests need Hopper
uv run --group cloud modal run modal_app.py --task tests              # 22 tests on H100, ~4 min
uv run --group cloud modal run modal_app.py --task full               # whole Table 5 grid, ~30 min on H100
uv run --group cloud modal run modal_app.py --task full --extra "--retune"
uv run python summarize.py results/<run-folder> [other run folders...]
```

The first Modal run builds the image, which includes compiling InfLLMv2 on CPU; it is cached afterwards. A full grid takes about 30 min of H100 time. All GPU work for this reproduction (about 2 hours of H100 time across the runs below) cost under $10 of Modal credit.

## Runs

| run | what | result |
|---|---|---|
| [`modal-h100-tests-default-20261207-185340`](results/modal-h100-tests-default-20261207-185340/run.log) | correctness tests on H100 | 22 passed |
| [`modal-h100-smoke-default-20261207-185921`](results/modal-h100-smoke-default-20261207-185921/run.log) | 16K, 1 repeat, every backend | ok (before the int64 patch) |
| [`modal-h100-diag-default-20261207-191109`](results/modal-h100-diag-default-20261207-191109/run.log) | dense variants and per-stage timing | 16K ok. **96K crashed** in Stage 1, which led to the int64 patch |
| [`modal-h100-full-default-20261207-194241`](results/modal-h100-full-default-20261207-194241/summary.md) | **run 1**, full grid | 104 cells, 0 errors |
| [`modal-h100-tests-default-20261209-030323`](results/modal-h100-tests-default-20261209-030323/run.log) | tests again, before the repeats | 22 passed |
| [`modal-h100-full-default-20261209-032903`](results/modal-h100-full-default-20261209-032903/summary.md) | **run 2**, exact repeat | 104 cells, 0 errors |
| [`modal-h100-full-retune-20261209-033021`](results/modal-h100-full-retune-20261209-033021/summary.md) | **run 3**, per-cell autotune | 104 cells, 0 errors |
| `results/laptop_dev`, `logs/laptop_*` | RTX 5060 laptop (sm_120): development only, not a claim GPU | tests pass; InfLLMv2 and NSA prefill can't run on sm_120 |

## Agent

The agent was Claude Code (Claude Opus 5.5), run by a human who chose the paper, set up compute and approved spending and publishing. All claim experiments ran on **Modal**. Agent trace: [`enseven/repro-2605.18753-dashattention-trace`](https://huggingface.co/datasets/enseven/repro-2605.18753-dashattention-trace).
