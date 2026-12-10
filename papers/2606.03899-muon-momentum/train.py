"""Train LLaMA-350M on C4 with one of the paper's three Muon pipelines (Table 6 setup).

    python train.py --pipeline pre  --lr-muon 0.020 --beta 0.95 --seed 0 --out runs/pre_s0
    python train.py --pipeline post --lr-muon 0.020 --beta 0.95 --seed 0 --out runs/post_s0
    python train.py --pipeline flat --lr-muon 0.035             --seed 0 --out runs/flat_s0

Paper (App. F.4.5, Table 2) / GaLore torchrun_main.py settings reproduced here:
  - 3000 updates, 1024 documents per update, each document truncated to 1024 t5-base tokens
  - cosine schedule, 1000 linear-warmup steps from 0, min LR ratio 0.1 (GaLore's lambda),
    applied to both the Muon and the AdamW group (as in the authors' NanoGPT driver)
  - Muon on block matrices (5 Newton-Schulz steps, Nesterov for pre/post, none for flat),
    AdamW lr 3e-4, betas (0.9, 0.95), eps 1e-10 on embeddings, head, norms; no weight decay, no clipping
  - optimizers are the authors' own code (optimizers/, vendored verbatim from Denoise-Ortho)
  - --param-dtype bf16 (default): parameters held in bf16, like GaLore's default --dtype bfloat16;
    --param-dtype fp32: fp32 master weights with bf16 autocast

Loss weighting: GaLore ran 8 GPUs x 128 documents; each GPU's loss is the mean over its own
non-pad label tokens and DDP averages the 8 gradients. We train on one GPU with packed documents
and weight every label token by 1 / (8 * label tokens in its 128-document group), which gives the
same objective and gradient.

Eval (GaLore evaluate_model, every 500 steps): rank r reads validation shard r in batches of 128
documents until its token counter (own non-pad tokens x 8) exceeds 10M; per-batch mean CE is
summed and divided by total_batches, which GaLore initializes to 1. We log three numbers:
  val_loss       token-weighted mean CE over all evaluated tokens (the real validation loss)
  val_loss_batch mean of per-batch means (GaLore without the off-by-one)
  val_loss_galore GaLore's formula, sum / (n_batches + 1), averaged over the 8 ranks
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import Docs
from model import CONFIGS, Llama, document_block_mask, muon_and_adam_params
from optimizers import Muon, MuonFlat, MuonReversed

PIPELINES = {"pre": Muon, "post": MuonReversed, "flat": MuonFlat}


def galore_lr_lambda(step, warmup, total, min_ratio):
    """GaLore training_utils._get_cyclical_cosine_schedule_with_min_lr_lambda with cycle_length = total."""
    cycle_step = step % total
    if cycle_step < warmup:
        if step != cycle_step and cycle_step < 2:
            return 1e-7
        return cycle_step / max(1, warmup)
    progress = (cycle_step - warmup) / max(1, total - warmup)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def pack(docs: list[np.ndarray], weights_per_doc: list[float], micro_tokens: int):
    """Greedy in-order packing into rows of exactly micro_tokens tokens.

    Returns a list of dicts of numpy arrays: ids, pos, doc (int32, -1 for filler), labels (-100 =
    no target), w (per-token loss weight). Label of token t is token t+1 of the same document.
    """
    rows, cur = [], []
    used = 0
    for d, w in zip(docs, weights_per_doc):
        assert len(d) <= micro_tokens
        if used + len(d) > micro_tokens:
            rows.append(cur)
            cur, used = [], 0
        cur.append((d, w))
        used += len(d)
    if cur:
        rows.append(cur)
    out = []
    for row in rows:
        ids = np.zeros(micro_tokens, np.int64)
        pos = np.zeros(micro_tokens, np.int64)
        doc = np.full(micro_tokens, -1, np.int32)
        labels = np.full(micro_tokens, -100, np.int64)
        w = np.zeros(micro_tokens, np.float32)
        o = 0
        for j, (d, dw) in enumerate(row):
            n = len(d)
            ids[o:o + n] = d
            pos[o:o + n] = np.arange(n)
            doc[o:o + n] = j
            labels[o:o + n - 1] = d[1:]
            w[o:o + n - 1] = dw
            o += n
        out.append(dict(ids=ids, pos=pos, doc=doc, labels=labels, w=w, n_docs=len(row)))
    return out


def to_dev(mb, device):
    t = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in mb.items() if isinstance(v, np.ndarray)}
    t["bm"] = document_block_mask(t["doc"])
    return t


def forward_ce(model, t):
    """Per-token CE (fp32) for a packed micro-batch, 0 where there is no label."""
    logits = model(t["ids"][None], t["pos"][None], t["bm"])[0]
    return F.cross_entropy(logits.float(), t["labels"], ignore_index=-100, reduction="none")


def step_weights(lens: np.ndarray, groups: int):
    """1 / (groups * label tokens in the document's group) for each document."""
    per = len(lens) // groups
    w = np.empty(len(lens), np.float64)
    for g in range(groups):
        sl = slice(g * per, (g + 1) * per if g < groups - 1 else len(lens))
        w[sl] = 1.0 / (groups * (lens[sl] - 1).sum())
    return w


@torch.no_grad()
def evaluate(model, val: Docs, micro_tokens, device, autocast, eval_batch=128, ranks=8,
             target_tokens=10_000_000, max_batches=None):
    model.eval()
    tot_ce, tot_n, rank_galore, rank_batch, n_batches_all, n_tok_all = 0.0, 0, [], [], 0, 0
    for r in range(ranks):
        idx = np.flatnonzero(val.shard == r)
        counter, total, total_batches = 0, 0.0, 1
        for b0 in range(0, len(idx), eval_batch):
            if counter > target_tokens or (max_batches is not None and total_batches > max_batches):
                break
            docs = [val[d] for d in idx[b0:b0 + eval_batch]]
            if len(docs) < eval_batch:
                raise RuntimeError(f"val rank {r} ran out of documents; rebuild data/val with more docs")
            total_batches += 1
            ce_sum, n_lab = 0.0, 0
            for mb in pack(docs, [1.0] * len(docs), micro_tokens):
                t = to_dev(mb, device)
                with autocast():
                    ce = forward_ce(model, t)
                ce_sum += float(ce.sum())
                n_lab += int((t["labels"] != -100).sum())
            total += ce_sum / n_lab
            tot_ce += ce_sum
            tot_n += n_lab
            n_tok = sum(len(d) for d in docs)
            counter += n_tok * ranks
            n_tok_all += n_tok
            n_batches_all += 1
        rank_galore.append(total / total_batches)
        rank_batch.append(total / (total_batches - 1))
    model.train()
    return dict(val_loss=tot_ce / tot_n, val_loss_batch=float(np.mean(rank_batch)),
                val_loss_galore=float(np.mean(rank_galore)), val_tokens=n_tok_all,
                val_label_tokens=tot_n, val_batches=n_batches_all)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=list(PIPELINES), required=True)
    ap.add_argument("--lr-muon", type=float, required=True)
    ap.add_argument("--beta", type=float, default=0.95)
    ap.add_argument("--no-nesterov", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="350m", choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--batch-docs", type=int, default=1024)
    ap.add_argument("--groups", type=int, default=8, help="GaLore DDP ranks emulated in the loss")
    ap.add_argument("--lr-adam", type=float, default=3e-4)
    ap.add_argument("--micro-tokens", type=int, default=32768)
    ap.add_argument("--param-dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-max-batches", type=int, default=None, help="dev only: cap batches per rank")
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--train-dir", default="data/train")
    ap.add_argument("--val-dir", default="data/val")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-steps-this-run", type=int, default=None, help="stop early (smoke tests)")
    a = ap.parse_args()

    device = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    a.out.mkdir(parents=True, exist_ok=True)
    train, val = Docs(a.train_dir), Docs(a.val_dir)
    assert len(train) >= a.steps * a.batch_docs, f"{len(train)} train docs < {a.steps} x {a.batch_docs}"

    torch.manual_seed(a.seed)
    model = Llama(CONFIGS[a.model])
    if a.param_dtype == "bf16":
        model = model.to(device=device, dtype=torch.bfloat16)
        autocast = lambda: torch.autocast("cuda", enabled=False)  # noqa: E731
    else:
        model = model.to(device)
        autocast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)  # noqa: E731
    n_params = sum(p.numel() for p in model.parameters())

    muon_p, adam_p = muon_and_adam_params(model)
    kw = dict(lr=a.lr_muon, weight_decay=0.0, ns_steps=5)
    if a.pipeline != "flat":
        kw.update(momentum=a.beta, nesterov=not a.no_nesterov)
    opt_muon = PIPELINES[a.pipeline](muon_p, **kw)
    opt_adam = torch.optim.AdamW(adam_p, lr=a.lr_adam, betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0)
    opts = [opt_muon, opt_adam]
    for o in opts:
        for g in o.param_groups:
            g["initial_lr"] = g["lr"]

    start = 0
    ckpt_path = a.out / "ckpt.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt_muon.load_state_dict(ck["opt_muon"])
        opt_adam.load_state_dict(ck["opt_adam"])
        start = ck["step"]
        print(f"resumed from step {start}", flush=True)

    fwd = torch.compile(model) if a.compile else model
    cfg = dict(vars(a), out=str(a.out), n_params=n_params, n_muon=sum(p.numel() for p in muon_p),
               n_adam=sum(p.numel() for p in adam_p), gpu=torch.cuda.get_device_name(),
               torch=torch.__version__, train_meta=train.meta, val_meta=val.meta)
    (a.out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = open(a.out / "log.jsonl", "a")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    def save(step):
        tmp = a.out / "ckpt.pt.tmp"
        torch.save(dict(model=model.state_dict(), opt_muon=opt_muon.state_dict(),
                        opt_adam=opt_adam.state_dict(), step=step), tmp)
        os.replace(tmp, ckpt_path)

    t_run = time.time()
    for step in range(start, a.steps):
        if a.max_steps_this_run is not None and step - start >= a.max_steps_this_run:
            break
        t0 = time.time()
        lam = galore_lr_lambda(step, a.warmup, a.steps, a.min_lr_ratio)
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["initial_lr"] * lam
        ids = range(step * a.batch_docs, (step + 1) * a.batch_docs)
        docs = [train[d] for d in ids]
        lens = np.array([len(d) for d in docs])
        mbs = pack(docs, step_weights(lens, a.groups).tolist(), a.micro_tokens)
        loss = torch.zeros((), device=device)
        for mb in mbs:
            t = to_dev(mb, device)
            with autocast():
                ce = forward_ce(fwd, t)
                l = (ce * t["w"]).sum()
            l.backward()
            loss += l.detach()
        for o in opts:
            o.step()
        for o in opts:
            o.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        emit(dict(step=step + 1, loss=float(loss), lr_mult=lam, lr_muon=a.lr_muon * lam,
                  tokens=int(lens.sum()), micro_batches=len(mbs), step_s=round(dt, 3),
                  tok_per_s=round(lens.sum() / dt), elapsed_s=round(time.time() - t_run, 1)))
        if not math.isfinite(float(loss)):
            emit(dict(step=step + 1, event="nonfinite_loss"))
            break
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            te = time.time()
            ev = evaluate(fwd, val, a.micro_tokens, device, autocast, max_batches=a.eval_max_batches)
            emit(dict(step=step + 1, event="eval", **ev, eval_s=round(time.time() - te, 1)))
        if (step + 1) % a.ckpt_every == 0 and step + 1 < a.steps:
            save(step + 1)
    else:
        if ckpt_path.exists():
            ckpt_path.unlink()
        torch.save({k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}, a.out / "final_model_bf16.pt")
        emit(dict(event="done", total_s=round(time.time() - t_run, 1)))
    log.close()


if __name__ == "__main__":
    main()
