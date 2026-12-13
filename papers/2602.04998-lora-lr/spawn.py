"""Start one cell on the deployed app, so it doesn't depend on this machine: spawn.py METHOD LR SEED [extra run.py args]"""

import os
import sys

import modal

app = os.environ.get("REPRO_APP", "repro-2602-04998-lora-lr")
method, lr, seed = sys.argv[1:4]
call = modal.Function.from_name(app, "cell").spawn(method, lr, int(seed), sys.argv[4:])
print(app, method, lr, seed, *sys.argv[4:], call.object_id)
