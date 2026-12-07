"""Compare a bench.py results.json against the paper's Table 5 and write summary.md / summary.json.

    uv run python summarize.py results/modal-h100-full-default-<stamp>
"""

import json
import sys
from pathlib import Path

NS = (16384, 32768, 65536, 98304)
SPS = (0.75, 0.875, 0.9375)
# Paper Table 5 (GH200), speedup over FlashAttention-3: [mode][N][s] = (NSA, InfLLMv2, DashAttention)
PAPER = {
    "prefill": {
        16384: {0.75: (0.71, 0.96, 1.34), 0.875: (1.23, 1.63, 2.09), 0.9375: (1.91, 2.40, 2.87)},
        32768: {0.75: (0.76, 1.04, 1.39), 0.875: (1.25, 1.67, 2.11), 0.9375: (2.19, 2.78, 2.94)},
        65536: {0.75: (0.82, 1.01, 1.55), 0.875: (1.33, 1.77, 2.28), 0.9375: (2.24, 2.86, 3.02)},
        98304: {0.75: (0.82, 1.04, 1.63), 0.875: (1.31, 1.73, 2.34), 0.9375: (2.32, 3.06, 3.09)},
    },
    "decode": {
        16384: {0.75: (0.40, 1.20, 1.54), 0.875: (0.43, 1.43, 1.67), 0.9375: (0.46, 1.73, 1.93)},
        32768: {0.75: (0.57, 1.46, 1.69), 0.875: (0.65, 1.85, 2.26), 0.9375: (0.73, 2.29, 2.69)},
        65536: {0.75: (0.71, 1.59, 1.97), 0.875: (0.95, 2.28, 2.69), 0.9375: (1.12, 2.92, 3.27)},
        98304: {0.75: (0.80, 1.73, 1.96), 0.875: (1.04, 2.38, 2.72), 0.9375: (1.34, 3.10, 3.36)},
    },
}


def main(run_dir):
    run_dir = Path(run_dir)
    d = json.loads((run_dir / "results.json").read_text())
    rows = d["rows"]

    def cell(mode, N, s, backend, key="speedup_vs_dense"):
        r = [x for x in rows if x["mode"] == mode and x["N"] == N and x["s"] == s and x["backend"] == backend]
        return r[0].get(key) if r else None

    def dense_ms(mode, N):
        r = [x for x in rows if x["mode"] == mode and x["N"] == N and x["s"] == 0.0 and "median_ms" in x]
        return r[0]["median_ms"] if r else None

    out = {"env": d["env"], "cells": []}
    md = [f"# Table 5 reproduction: {d['env']['gpu']} vs paper (GH200)\n",
          f"torch {d['env']['torch']}, triton {d['env']['triton']}, dense baseline `{d['env']['dense_backend']}`, "
          f"{d['env']['args']['repeats']} do_bench repeats per cell (median reported).\n",
          "Speedup over dense FlashAttention-3 (higher is better). `DA` = DashAttention all three stages "
          "(paper setup); `DA s2` = Stage 2 only (diagnostic).\n"]
    for mode in ("prefill", "decode"):
        md.append(f"\n## {mode.capitalize()} ({'batch 1' if mode == 'prefill' else 'batch 24'})\n")
        md.append("| N | s | FA3 ms | NSA ours / paper | InfLLMv2 ours / paper | **DA ours / paper** | DA s2 ours | DA / InfLLMv2 ours |")
        md.append("|---|---|---|---|---|---|---|---|")
        for N in NS:
            for s in SPS:
                p_nsa, p_iv2, p_da = PAPER[mode][N][s]
                nsa, iv2 = cell(mode, N, s, "nsa"), cell(mode, N, s, "infllmv2")
                da, da2 = cell(mode, N, s, "da_full"), cell(mode, N, s, "da_stage2")
                f = lambda x: "ERR" if x is None else f"{x:.2f}"  # noqa: E731
                ratio = (da / iv2) if (da and iv2) else None
                md.append(f"| {N // 1024}K | {s * 100:g}% | {dense_ms(mode, N):.3f} | {f(nsa)} / {p_nsa} | "
                          f"{f(iv2)} / {p_iv2} | **{f(da)}** / {p_da} | {f(da2)} | {f(ratio)} |")
                out["cells"].append({"mode": mode, "N": N, "s": s, "fa3_ms": dense_ms(mode, N),
                                     "ours": {"nsa": nsa, "infllmv2": iv2, "da": da, "da_stage2": da2},
                                     "paper": {"nsa": p_nsa, "infllmv2": p_iv2, "da": p_da}})

    # falsification criterion from the claim card
    pre75 = [c for c in out["cells"] if c["mode"] == "prefill" and c["s"] == 0.75]
    dec = [c for c in out["cells"] if c["mode"] == "decode"]
    crit = {
        "prefill_75_da_over_fa3": [round(c["ours"]["da"], 3) for c in pre75],
        "prefill_75_below_1.2x_fa3": any(c["ours"]["da"] < 1.2 for c in pre75),
        "prefill_75_within_10pct_of_infllmv2": any(c["ours"]["da"] / c["ours"]["infllmv2"] < 1.10 for c in pre75),
        "decode_infllmv2_matches_or_beats_da": any(c["ours"]["infllmv2"] >= c["ours"]["da"] for c in dec),
    }
    out["falsification"] = crit
    md.append("\n## Falsification criterion (claim card)\n")
    md.append("> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% "
              "sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 "
              "below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.\n")
    md.append(f"- DA prefill speedup over FA3 at s=75%, N=16K..96K: {crit['prefill_75_da_over_fa3']}")
    md.append(f"- Any prefill s=75% cell below 1.2x FA3: **{crit['prefill_75_below_1.2x_fa3']}**")
    md.append(f"- Any prefill s=75% cell within 10% of InfLLMv2: **{crit['prefill_75_within_10pct_of_infllmv2']}**")
    md.append(f"- InfLLMv2 matches/beats DA in any decode cell: **{crit['decode_infllmv2_matches_or_beats_da']}**")
    if d.get("compile_fallbacks"):
        md.append(f"\nNote: {len(d['compile_fallbacks'])} cells fell back from torch.compile to eager "
                  "(InfLLMv2's C++ ops are not traceable); those cells are timed eagerly.")
    (run_dir / "summary.md").write_text("\n".join(md) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])
