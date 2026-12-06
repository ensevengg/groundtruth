# Failed and incomplete runs

## 2026-12-01: first Modal H100 attempt, never started

`uv run modal run modal_app.py --gpu H100 --torch-stack current --extra "--sweep"`

Both container images built (torch 2.14.1+cu130 with jax[cuda13]==0.12.1, and torch 2.8.0+cu128 with jax[cuda12]==0.7.1). Then Modal refused to start the GPU function:

```
Stopping app - uncaught exception raised locally: InvalidError('Please add a payment method to use H100 GPU functions.').
Error: Please add a payment method to use H100 GPU functions.
```

The cause was account setup, not the code: the hackathon's Modal credits need a card on file before H100s can be used. No benchmark code ran and nothing was measured. The same command succeeded on 2026-12-03 once a card was added (`modal-h100-current-20261203-230952`).

The full client output of this attempt, and of the local RTX 5060 development run, were in temporary files that were lost in a reboot. What survives for the local run is its `results/local-rtx5060/results.json` and `summary.md`. The three Modal GPU runs have complete logs in this folder.
