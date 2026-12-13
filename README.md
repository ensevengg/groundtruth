# groundtruth

Independent reproductions of NeurIPS 2026 papers. Each one takes a single headline claim, re-runs it on the same class of GPU the paper used, and reports whether it holds.

## Results

| Paper | Claim tested | Paper | Ours | Verdict |
|---|---|---|---|---|
| [FuseLSE](papers/2610.33647-fuselse) | Speedup over `torch.compile` and JAX/XLA | 1.8–2.1× | 1.79–1.93× | ✅ Verified |
| [DashAttention](papers/2605.18753-dashattention) | Prefill speedup over FlashAttention-3, 75% sparsity | 1.34–1.63× | 0.32–0.40× | ❌ Falsified |
| | Decode speedup over FlashAttention-3 | 1.54–3.36× | 1.37–3.44× | Holds |
| [Muon momentum](papers/2606.03899-muon-momentum) | Loss increase when orthogonalizing before momentum | +0.187 | +0.168 | ✅ Verified |
| | Loss increase with no momentum | +0.271 | +0.299 | ✅ Verified |
| [LoRA learning rate](papers/2602.04998-lora-lr) | Largest gap between LoRA and a variant, each at its best rate | 0.43 points | 0.95 points | ✅ Verified |
| | PiSSA's accuracy drop at LoRA's learning rate | 5.59 points | 5.15 points | ✅ Verified |

## Takeaways

### FuseLSE: log-sum-exp in one pass

[Paper](https://arxiv.org/abs/2610.33647) · [Full write-up](papers/2610.33647-fuselse) · [Visual explainer](https://enseven-repro-2610-33647-fuselse.static.hf.space/explainer.html) · [Space](https://huggingface.co/spaces/enseven/repro-2610.33647-fuselse)

<img src="papers/2610.33647-fuselse/results/speedup.png" width="640" alt="FuseLSE speedup over torch.compile and JAX/XLA on H100 and H200: our bars sit between 1.79 and 1.93, next to the paper's 1.78 to 2.06">

- **Why it works:** it reads the data once, where `torch.compile` reads it twice. Our own one-pass Triton kernel runs just as fast.
- **Watch out:** the NaN/inf-safe version, which the authors' wrapper uses by default, is only 1.06–1.39× faster than `torch.compile`.
- **Tested on:** H100 and H200. The paper's V100 result was not tested.

### DashAttention: sparse attention kernels

[Paper](https://arxiv.org/abs/2605.18753) · [Full write-up](papers/2605.18753-dashattention) · [Space](https://huggingface.co/spaces/enseven/repro-2605.18753-dashattention)

<img src="papers/2605.18753-dashattention/results/speedup.png" width="640" alt="DashAttention speedup over FlashAttention-3 at 75% sparsity: in prefill the paper is above 1 and we are below 0.5, in decode both are above 1">

- **Prefill fails:** at 75% sparsity it is 2.5–3× slower than FlashAttention-3 and about level with InfLLMv2. The verdict was the same in three full runs.
- **Decode holds:** it beats FlashAttention-3 and InfLLMv2 at every context length and sparsity tested.
- **Tested on:** H100. The paper used a GH200, which has the same Hopper GPU but faster memory.

### Muon: average first, then orthogonalize

[Paper](https://arxiv.org/abs/2606.03899) · [Full write-up](papers/2606.03899-muon-momentum) · [Trained models](https://huggingface.co/enseven/muon-momentum-llama350m-c4) · [Space](https://huggingface.co/spaces/enseven/repro-2606.03899-muon-momentum)

<img src="papers/2606.03899-muon-momentum/results/val_loss_curves.png" width="640" alt="Validation loss over training for the three Muon variants, with the paper's final values marked">

- **Order matters:** standard Muon had the lowest validation loss at every checkpoint, in all three seeds.
- **Watch out:** our absolute losses are 0.16–0.21 higher than the paper's. The gaps between methods, which are the claim, reproduce.
- **Tested on:** H100, nine runs of a 350M LLaMA on C4 (3 methods × 3 seeds).

### LoRA: tune the learning rate before comparing methods

[Paper](https://arxiv.org/abs/2602.04998) · [Full write-up](papers/2602.04998-lora-lr) · [Visual explainer](https://enseven-repro-2602-04998-lora-lr.static.hf.space/explainer.html) · [Space](https://huggingface.co/spaces/enseven/repro-2602.04998-lora-lr)

<img src="papers/2602.04998-lora-lr/results/lr_sweep.png" width="640" alt="Accuracy by learning rate: the paper's curves for LoRA and four variants peak at about the same height, with our seven runs as dots on them">

- **Plain LoRA is enough:** no variant beat it once each method had its own best learning rate.
- **Watch out:** one seed per run, and the largest gap (0.95) is close to the ~1 point limit. We used the paper's best rates instead of searching again.
- **Tested on:** H100 and A100, seven fine-tuning runs of Qwen3-0.6B.

## How verdicts are decided

Each claim comes with a falsification criterion, taken from the [hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro) claim card before any runs. A paper is **falsified** if its result meets that criterion, even when other parts of the claim hold.

## Reproduce

Every folder in `papers/` is a self-contained [uv](https://docs.astral.sh/uv/) project with its code, pinned environment, raw results and logs. The commands are in each folder's README. Official numbers were run on [Modal](https://modal.com) GPUs.

## License

[MIT](LICENSE). Vendored third-party code keeps its own license.
