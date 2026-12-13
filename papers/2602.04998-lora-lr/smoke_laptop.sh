#!/bin/bash
# Laptop check of all five methods: 3 training steps, then generation + scoring on 48 problems.
# data/mini holds the first 1000 train / 24+24 test rows, and the model with its context capped at 2048 so vLLM fits in 8 GB.
# taskset: this laptop's unstable TSC occasionally trips a PyTorch clock assert when threads migrate.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in ${@:-LoRA PiSSA MiLoRA InitAB DoRA}; do
  taskset -c 2-5 .venv/bin/python run.py --method $m --lr 2.0000e-5 --task metamath:192 --per-bs 1 \
    --data "$PWD/data/mini" --work work/mini --out results/laptop_dev || echo "$m FAILED"
done
