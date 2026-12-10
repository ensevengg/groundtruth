#!/usr/bin/env bash
# Build the official InfLLMv2 CUDA kernels (the paper's InfLLMv2 baseline) into the current Python env.
#
#   INFLLM_V2_ARCHS=120 ./build_infllmv2.sh          # laptop (RTX 5060, sm_120), dev only
#   INFLLM_V2_ARCHS=90  ./build_infllmv2.sh          # H100 (Modal image)
#
# Pinned upstream commit + cutlass typo fix (below); the only other change is a 2-line setup.py patch that lets us choose the GPU
# archs (upstream always builds sm_80+sm_90+sm_120, which triples compile time). Kernel code is untouched.
set -euo pipefail
COMMIT=93cf2ec28e5a7acebe3f0bb7329b6c73a1be91f6
DIR=${BUILD_DIR:-$(dirname "$0")/.build}/infllmv2_cuda_impl
PY=${PYTHON:-python}

if [ ! -d "$DIR/.git" ]; then
  git clone -q https://github.com/OpenBMB/infllmv2_cuda_impl "$DIR"
fi
cd "$DIR"
git checkout -q "$COMMIT"
git submodule update --init --recursive --depth 1 -q
# The submodule pin (cutlass fork 424c5a0) has a typo in cuda_host_adapter.hpp ("if (" missing its "#")
# that breaks every CUDA >= 13 build. The fork's own branch head fixes exactly that line, so use it.
CUTLASS_FIX=e8beb1515e477d0619f4c616aa782c84555a82d3
git -C csrc/cutlass fetch -q --depth 1 origin "$CUTLASS_FIX"
git -C csrc/cutlass checkout -q "$CUTLASS_FIX"

"$PY" - <<'EOF'
s = open("setup.py").read()
old = "    for arch in supported_archs:\n        cc_flag.extend"
if "INFLLM_V2_ARCHS" not in s:
    assert s.count(old) == 1, "setup.py changed upstream; re-check the arch patch"
    s = s.replace(old, '    if os.getenv("INFLLM_V2_ARCHS"):  # repro patch: build only the archs we need\n'
                       '        supported_archs = os.getenv("INFLLM_V2_ARCHS").split(",")\n' + old)
    open("setup.py", "w").write(s)
EOF
git diff --stat

export INFLLM_V2_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-4}
LOG=${BUILD_LOG:-$PWD/pip-build.log}
if ! "$PY" -m pip install --no-build-isolation --no-deps -v . > "$LOG" 2>&1; then
  echo "=== InfLLMv2 build FAILED; compiler errors (full log: $LOG) ==="
  grep -n -B2 -A8 -E "error[: ]|Error |Killed|fatal" "$LOG" | grep -v -- "-I/" | head -120
  tail -40 "$LOG"
  exit 1
fi
tail -5 "$LOG"
(cd / && "$PY" -c "import infllm_v2; print('infllm_v2 import OK', infllm_v2.__file__)")
