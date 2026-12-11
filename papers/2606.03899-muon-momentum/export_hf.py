"""Convert final_model_bf16.pt files into transformers checkpoints and check each one on C4 validation docs.

    uv run python export_hf.py <dir with pre_s0.pt ... flat_s2.pt> <out dir>

Writes <out>/<run>/{model.safetensors, config.json, tokenizer files} and <out>/export_check.json.
The check runs the first 256 documents of validation shard 0 through the exported model (bf16):
the logits must match model.py, and the loss is a sanity value, not the full 10M-token eval.
"""

import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

from data import Docs
from model import CONFIGS, Llama

src, out = Path(sys.argv[1]), Path(sys.argv[2])
c = CONFIGS["350m"]
docs = Docs("data/val")
tok = AutoTokenizer.from_pretrained("t5-base", model_max_length=c.max_pos)
check = {}
for run in [f"{p}_s{s}" for p in ("pre", "post", "flat") for s in range(3)]:
    sd = torch.load(src / f"{run}.pt", map_location="cpu", weights_only=True)
    cfg = LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden, intermediate_size=c.ffn, num_hidden_layers=c.layers,
        num_attention_heads=c.heads, num_key_value_heads=c.heads, rms_norm_eps=c.eps, rope_theta=c.rope_base,
        max_position_embeddings=c.max_pos, tie_word_embeddings=False, attention_bias=False, mlp_bias=False,
        bos_token_id=None, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    hf = LlamaForCausalLM(cfg).to(torch.bfloat16)
    hf.load_state_dict({(k if k == "lm_head.weight" else "model." + k): v for k, v in sd.items()}, strict=True)
    hf.save_pretrained(out / run)
    tok.save_pretrained(out / run)
    hf = AutoModelForCausalLM.from_pretrained(out / run, dtype=torch.bfloat16).cuda().eval()
    ours = Llama(c).to(torch.bfloat16)
    ours.load_state_dict(sd, strict=True)
    ours = ours.cuda().eval()
    tot, n, diff = 0.0, 0, 0.0
    with torch.no_grad():
        for i in range(256):
            ids = torch.as_tensor(docs[i].astype("int64"), device="cuda")[None]
            if ids.shape[1] < 2:
                continue
            lg = hf(ids).logits.float()
            if i < 16:
                diff = max(diff, (lg - ours(ids).float()).abs().mean().item())
            tot += F.cross_entropy(lg[0, :-1], ids[0, 1:], reduction="sum").item()
            n += ids.shape[1] - 1
    check[run] = dict(loss_256_docs=round(tot / n, 4), label_tokens=n, mean_abs_logit_diff_vs_model_py=round(diff, 5))
    print(run, check[run], flush=True)
    del hf, ours
    torch.cuda.empty_cache()
(out / "export_check.json").write_text(json.dumps(check, indent=1))
