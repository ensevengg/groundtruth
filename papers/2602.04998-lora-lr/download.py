"""Download the base model and the MetaMath split of the PiSSA dataset, at pinned revisions."""

import sys

from huggingface_hub import snapshot_download

MODEL, MODEL_REV = "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
DATA, DATA_REV = "fxmeng/pissa-dataset", "d4746ceca8314940af8a61333bc2d395d9e259c9"

dest = sys.argv[1] if len(sys.argv) > 1 else "data"
snapshot_download(MODEL, revision=MODEL_REV, local_dir=f"{dest}/qwen3-0.6b-base")
snapshot_download(DATA, revision=DATA_REV, repo_type="dataset", allow_patterns=["metamath/*"],
                  local_dir=f"{dest}/pissa-dataset")
