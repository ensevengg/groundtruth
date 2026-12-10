"""LLaMA-350M as in GaLore's peft_pretraining/modeling_llama.py + configs/llama_350m.json.

Same math as GaLore's model:
  - RMSNorm (eps 1e-6): variance in fp32, normalized activations cast back to the weight dtype
  - rotate-half RoPE (base 10000), cos/sin cast to the activation dtype
  - attention = SDPA with is_causal=True (GaLore ignores the padding mask; with right-padding,
    real tokens never see pads anyway)
  - SwiGLU MLP: down(silu(gate(x)) * up(x)), no biases anywhere
  - untied lm_head; init N(0, 0.02) for every Linear and Embedding, norms = 1
  - embedding padding_idx = config.pad_token_id = -1 (i.e. row vocab-1 is zero and frozen)

Two attention modes with identical per-document math:
  padded: input [B, L], positions 0..L-1, causal SDPA          (GaLore's layout, used by tests)
  packed: input [1, T], documents back to back, positions restart at 0 for every document,
          flex_attention with a causal & same-document mask   (used for training: no pad FLOPs)
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


@dataclass
class Config:
    vocab_size: int = 32000
    hidden: int = 1024
    layers: int = 24
    heads: int = 16
    ffn: int = 2736
    eps: float = 1e-6
    rope_base: float = 10000.0
    max_pos: int = 1024
    init_std: float = 0.02
    pad_idx: int = -1


CONFIGS = {
    "350m": Config(),
    # laptop dev / tests only
    "tiny": Config(hidden=128, layers=2, heads=4, ffn=352),
    "small": Config(hidden=512, layers=8, heads=8, ffn=1368),
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        var = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(var + self.eps)
        if self.weight.dtype in (torch.float16, torch.bfloat16):
            x = x.to(self.weight.dtype)
        return self.weight * x


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.h, self.hd = c.heads, c.hidden // c.heads
        self.q_proj = nn.Linear(c.hidden, c.hidden, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.hidden, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.hidden, bias=False)
        self.o_proj = nn.Linear(c.hidden, c.hidden, bias=False)

    def forward(self, x, cos, sin, block_mask):
        B, T, D = x.shape
        q, k, v = (p(x).view(B, T, self.h, self.hd).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)  # [B, 1, T, hd]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if block_mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            o = flex_attention(q, k, v, block_mask=block_mask)
        return self.o_proj(o.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden, c.ffn, bias=False)
        self.up_proj = nn.Linear(c.hidden, c.ffn, bias=False)
        self.down_proj = nn.Linear(c.ffn, c.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)
        self.mlp = MLP(c)

    def forward(self, x, cos, sin, block_mask):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, block_mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class Llama(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden, padding_idx=c.pad_idx)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = RMSNorm(c.hidden, c.eps)
        self.lm_head = nn.Linear(c.hidden, c.vocab_size, bias=False)
        hd = c.hidden // c.heads
        inv_freq = 1.0 / (c.rope_base ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(c.max_pos).float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
        self.apply(self._init)

    def _init(self, m):
        std = self.config.init_std
        if isinstance(m, nn.Linear):
            m.weight.data.normal_(0.0, std)
        elif isinstance(m, nn.Embedding):
            m.weight.data.normal_(0.0, std)
            if m.padding_idx is not None:
                m.weight.data[m.padding_idx].zero_()

    def forward(self, input_ids, position_ids=None, block_mask=None):
        """input_ids [B, T] -> logits [B, T, V]."""
        B, T = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(T, device=input_ids.device).expand(B, T)
        cos = self.cos_cached[position_ids].unsqueeze(1)
        sin = self.sin_cached[position_ids].unsqueeze(1)
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x, cos, sin, block_mask)
        return self.lm_head(self.norm(x))


def document_block_mask(doc_ids: torch.Tensor):
    """Causal mask restricted to tokens of the same document. doc_ids: [T] int32 on device."""
    T = doc_ids.numel()

    def mask_mod(b, h, q, kv):
        return (doc_ids[q] == doc_ids[kv]) & (q >= kv)

    return create_block_mask(mask_mod, None, None, T, T, device=doc_ids.device)


def muon_and_adam_params(model: Llama):
    """Muon: the 2D matrices inside transformer blocks. AdamW: embeddings, lm_head, norms."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        (muon if (name.startswith("layers.") and p.ndim == 2) else adam).append(p)
    return muon, adam
