#!/bin/bash
# Fetch the authors' code at a pinned commit (it has no licence file, so it is not vendored here).
set -euo pipefail
dest="${1:-third_party/lr-matters-lora}"
commit=d007318e2840f178e23c0ca9cf2232542f75d905
[ -d "$dest/.git" ] || git clone -q https://github.com/yuang-lee/lr-matters-lora "$dest"
git -C "$dest" checkout -q "$commit"
git -C "$dest" status --short
echo "upstream at $(git -C "$dest" rev-parse HEAD)"
