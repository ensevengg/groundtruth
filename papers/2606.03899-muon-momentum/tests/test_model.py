"""Equivalence checks for the training setup (run on any CUDA GPU: `uv run pytest tests -v`).

1. Our Llama == HF transformers LlamaForCausalLM (same weights, GaLore's llama_350m config shape).
2. Packed documents + document mask == GaLore's right-padded batch + causal SDPA, per document.
3. Our per-token loss weights == GaLore's objective: mean over 8 ranks of each rank's mean CE
   over its non-pad labels (labels = input_ids with pads -> -100, HF shift inside the model).
4. The LR schedule == GaLore's cosine-with-min-lr lambda.
5. GaLore's eval formula and our three eval numbers agree on a hand-computed example.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import CONFIGS, Config, Llama, document_block_mask, muon_and_adam_params  # noqa: E402
from train import galore_lr_lambda, pack, step_weights, to_dev, forward_ce  # noqa: E402

dev = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (flex_attention)")


def rand_docs(n, lo=5, hi=200, vocab=32000, seed=0):
    g = np.random.default_rng(seed)
    return [g.integers(2, vocab - 1, size=int(g.integers(lo, hi))) for _ in range(n)]


def padded_batch(docs, L, pad=0):
    ids = torch.full((len(docs), L), pad, dtype=torch.long)
    for i, d in enumerate(docs):
        ids[i, :len(d)] = torch.from_numpy(d)
    return ids


def galore_loss(logits, input_ids, pad=0):
    """GaLore torchrun_main: labels = input_ids, pads -> -100, HF shift + CrossEntropyLoss (mean)."""
    labels = input_ids.clone()
    labels[labels == pad] = -100
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(), labels[:, 1:].reshape(-1),
                           ignore_index=-100)


def test_matches_hf_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    c = CONFIGS["tiny"]
    torch.manual_seed(0)
    ours = Llama(c).to(dev).float()
    hf = LlamaForCausalLM(LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden, intermediate_size=c.ffn, num_hidden_layers=c.layers,
        num_attention_heads=c.heads, num_key_value_heads=c.heads, rms_norm_eps=c.eps, rope_theta=c.rope_base,
        max_position_embeddings=c.max_pos, tie_word_embeddings=False, attention_bias=False, mlp_bias=False,
        attn_implementation="sdpa")).to(dev).float()
    missing, unexpected = hf.model.load_state_dict(
        {k: v for k, v in ours.state_dict().items() if k != "lm_head.weight"}, strict=False)
    assert not unexpected and not [m for m in missing if "rotary" not in m]
    hf.lm_head.weight.data.copy_(ours.lm_head.weight.data)
    ids = torch.randint(2, c.vocab_size, (2, 64), device=dev)
    with torch.no_grad():
        a, b = ours(ids), hf(ids).logits
    assert (a - b).abs().max() < 1e-4


def test_shapes_and_param_split():
    m = Llama(CONFIGS["350m"])
    n = sum(p.numel() for p in m.parameters())
    muon, adam = muon_and_adam_params(m)
    assert len(muon) == 24 * 7  # q, k, v, o, gate, up, down per layer
    assert len(adam) == 2 + 24 * 2 + 1  # embed, head, 2 norms per layer, final norm
    assert 360e6 < n < 375e6, n
    assert torch.all(m.embed_tokens.weight[31999] == 0)  # padding_idx = -1 as in GaLore's config


@pytest.mark.parametrize("dtype,compiled", [(torch.float32, False), (torch.bfloat16, False),
                                            (torch.float32, True), (torch.bfloat16, True)])
def test_packed_equals_padded(dtype, compiled):
    torch.manual_seed(0)
    m = Llama(CONFIGS["tiny"]).to(dev, dtype)
    if compiled:
        m = torch.compile(m)
    docs = rand_docs(12)
    L = max(len(d) for d in docs)
    with torch.no_grad():
        ref = m(padded_batch(docs, L).to(dev)).float()
        mbs = pack(docs, [1.0] * len(docs), 1024)
        got_rows = []
        for mb in mbs:
            t = to_dev(mb, dev)
            lg = m(t["ids"][None], t["pos"][None], t["bm"])[0].float()
            o = 0
            for _ in range(mb["n_docs"]):
                n = int((t["doc"] == t["doc"][o]).sum())
                got_rows.append(lg[o:o + n])
                o += n
    assert len(got_rows) == len(docs)
    tol = 1e-4 if dtype == torch.float32 else 0.1
    for i, d in enumerate(docs):
        assert (got_rows[i] - ref[i, :len(d)]).abs().max() < tol


def test_loss_weights_match_galore_ddp():
    torch.manual_seed(0)
    m = Llama(CONFIGS["tiny"]).to(dev).float()
    groups, per = 4, 3
    docs = rand_docs(groups * per, seed=1)
    L = max(len(d) for d in docs)
    with torch.no_grad():
        ref = np.mean([float(galore_loss(m(padded_batch(docs[g * per:(g + 1) * per], L).to(dev)),
                                         padded_batch(docs[g * per:(g + 1) * per], L).to(dev)))
                       for g in range(groups)])
        w = step_weights(np.array([len(d) for d in docs]), groups)
        got = 0.0
        for mb in pack(docs, w.tolist(), 512):
            t = to_dev(mb, dev)
            got += float((forward_ce(m, t) * t["w"]).sum())
    assert abs(got - ref) < 1e-5


def test_gradient_matches_galore_ddp():
    torch.manual_seed(0)
    c = CONFIGS["tiny"]
    m = Llama(c).to(dev).float()
    groups, per = 2, 3
    docs = rand_docs(groups * per, seed=2)
    L = max(len(d) for d in docs)
    for g in range(groups):
        b = padded_batch(docs[g * per:(g + 1) * per], L).to(dev)
        (galore_loss(m(b), b) / groups).backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters()}
    m.zero_grad()
    w = step_weights(np.array([len(d) for d in docs]), groups)
    for mb in pack(docs, w.tolist(), 400):
        t = to_dev(mb, dev)
        (forward_ce(m, t) * t["w"]).sum().backward()
    for n, p in m.named_parameters():
        assert torch.allclose(p.grad, ref[n], atol=1e-6, rtol=1e-4), n


def test_lr_schedule():
    f = lambda s: galore_lr_lambda(s, 1000, 3000, 0.1)  # noqa: E731
    assert f(0) == 0.0 and f(500) == 0.5 and f(1000) == 1.0
    assert math.isclose(f(2000), 0.1 + 0.9 * 0.5)
    assert 0.1 < f(2999) < 0.1001
