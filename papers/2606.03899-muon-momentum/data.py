"""Pre-tokenize C4 (en) the way GaLore's torchrun_main.py does, minus the padding.

GaLore (whose LLaMA-350M config, data pipeline and eval loop the paper's Table 2 matches):
    tokenizer = AutoTokenizer.from_pretrained("t5-base", model_max_length=1024)
    tokenizer(text, max_length=1024, truncation=True, padding="max_length")
We call the same tokenizer with the same truncation but no padding, and store each document's
tokens contiguously. The trainer packs documents and masks attention per document, which gives
the same per-document computation as right-padding with a causal mask (tests/test_model.py).

Output layout (one directory per split):
    tokens.bin    uint16, all documents concatenated (t5-base vocab is 32100 < 65536)
    offsets.npy   int64 [n_docs + 1], document d is tokens[offsets[d]:offsets[d+1]]
    shard.npy     int16 [n_docs], which C4 shard the document came from (val: GaLore's per-rank split)
    meta.json

Train: shards 0..k-1 of c4/en train are tokenized, all documents are shuffled with one seeded
permutation, and the first n_docs are kept (3000 steps x 1024 docs = 3,072,000).
GaLore streams with .shuffle(seed=42) (shard order + a 1000-doc buffer); the exact order cannot be
recreated, so we use a fixed seeded order that is identical for every pipeline and seed.

Val: GaLore evaluates on c4/en validation with each of the 8 DDP ranks reading its own shard
(8 shards / 8 ranks under split_dataset_by_node). We keep that structure: rank r = validation
shard r, shuffled with seed 42 + r, first n_val_per_rank docs.

    python data.py --split val   --out data/val
    python data.py --split train --out data/train --shards 10 --n-docs 3072000
    python data.py --split train --out data/train_dev --shards 1 --n-docs 20000     # laptop dev
"""

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

# Xet transfers of allenai/c4 hung at 0 bytes on 2026-12-10 (laptop); plain HTTP works.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

REPO = "allenai/c4"
MAX_LEN = 1024


def shard_file(split: str, i: int) -> str:
    n = 1024 if split == "train" else 8
    return f"en/c4-{split}.{i:05d}-of-{n:05d}.json.gz"


def read_texts(split: str, i: int) -> list[str]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, shard_file(split, i), repo_type="dataset")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line)["text"] for line in f]


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("t5-base", model_max_length=MAX_LEN)


def tokenize(tok, texts: list[str], bs: int = 4096) -> list[list[int]]:
    out = []
    for i in range(0, len(texts), bs):
        out.extend(tok(texts[i:i + bs], max_length=MAX_LEN, truncation=True)["input_ids"])
    return out


def write(out: Path, docs: list[list[int]], shard: np.ndarray, meta: dict):
    out.mkdir(parents=True, exist_ok=True)
    lens = np.fromiter((len(d) for d in docs), dtype=np.int64, count=len(docs))
    offsets = np.zeros(len(docs) + 1, dtype=np.int64)
    np.cumsum(lens, out=offsets[1:])
    tokens = np.empty(int(offsets[-1]), dtype=np.uint16)
    for d, (a, b) in zip(docs, zip(offsets[:-1], offsets[1:])):
        tokens[a:b] = d
    tokens.tofile(out / "tokens.bin")
    np.save(out / "offsets.npy", offsets)
    np.save(out / "shard.npy", shard.astype(np.int16))
    meta.update(n_docs=len(docs), n_tokens=int(offsets[-1]), mean_doc_len=float(lens.mean()),
                frac_truncated=float((lens == MAX_LEN).mean()))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


def build_train(out: Path, n_shards: int, n_docs: int, seed: int):
    tok = get_tokenizer()
    docs, shard = [], []
    for i in range(n_shards):
        t0 = time.time()
        texts = read_texts("train", i)
        ids = tokenize(tok, texts)
        docs.extend(ids)
        shard.extend([i] * len(ids))
        print(f"train shard {i}: {len(ids)} docs, {time.time() - t0:.0f}s", flush=True)
    assert len(docs) >= n_docs, f"only {len(docs)} docs in {n_shards} shards, need {n_docs}"
    perm = np.random.default_rng(seed).permutation(len(docs))[:n_docs]
    docs = [docs[j] for j in perm]
    write(out, docs, np.asarray(shard)[perm],
          dict(split="train", shards=list(range(n_shards)), seed=seed, tokenizer="t5-base", max_len=MAX_LEN))


def build_val(out: Path, n_per_rank: int, seed: int):
    tok = get_tokenizer()
    docs, shard = [], []
    for r in range(8):
        texts = read_texts("validation", r)
        perm = np.random.default_rng(seed + r).permutation(len(texts))[:n_per_rank]
        docs.extend(tokenize(tok, [texts[j] for j in perm]))
        shard.extend([r] * len(perm))
        print(f"val shard {r}: {len(perm)} docs", flush=True)
    write(out, docs, np.asarray(shard),
          dict(split="validation", ranks=8, seed=seed, tokenizer="t5-base", max_len=MAX_LEN))


class Docs:
    """Memory-mapped view of a split written by this script."""

    def __init__(self, path):
        path = Path(path)
        self.offsets = np.load(path / "offsets.npy")
        self.shard = np.load(path / "shard.npy")
        self.tokens = np.memmap(path / "tokens.bin", dtype=np.uint16, mode="r")
        self.meta = json.loads((path / "meta.json").read_text())

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, d) -> np.ndarray:
        return np.asarray(self.tokens[self.offsets[d]:self.offsets[d + 1]], dtype=np.int64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=10)
    ap.add_argument("--n-docs", type=int, default=3000 * 1024)
    ap.add_argument("--n-val-per-rank", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
    if a.split == "train":
        build_train(a.out, a.shards, a.n_docs, a.seed)
    else:
        build_val(a.out, a.n_val_per_rank, a.seed)
