"""Start training runs on the *deployed* Modal app, so they don't depend on a local client.

`modal run --detach` runs were stopped when the local client process was killed (2026-12-10,
all three at ~step 1400). Deployed functions started with .spawn() keep running regardless.

    uv run --group cloud modal deploy modal_app.py
    uv run --group cloud python spawn.py pre_s0 "--pipeline pre --lr-muon 0.020 --beta 0.95 --seed 0"

A run directory that already holds ckpt.pt resumes from it (train.py).
"""

import shlex
import sys

import modal

run, args = sys.argv[1], sys.argv[2]
fn = modal.Function.from_name("repro-2606-03899-muon-momentum", "train")
call = fn.spawn(run, shlex.split(args))
print(run, call.object_id)
