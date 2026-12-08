"""Compare a bench.py results.json against the paper's Table 5 and write summary.md / summary.json.

    uv run python summarize.py results/modal-h100-full-default-<stamp> [repeat_run_dir ...]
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


METHODS = (  # (backend key in results.json, display name, index into PAPER tuple or None)
    ("da_full", "**DashAttention** (all 3 stages, paper setup)", 2),
    ("da_stage2", "DashAttention, Stage 2 only (diagnostic, routing not timed)", None),
    ("infllmv2", "**InfLLMv2**", 1),
    ("nsa", "**NSA** (Native Sparse Attention)", 0),
)


def load(run_dir):
    return json.loads((Path(run_dir) / "results.json").read_text())


def lookup(rows, mode, N, s, backend):
    r = [x for x in rows if x["mode"] == mode and x["N"] == N and x["s"] == s and x["backend"] == backend]
    return r[0] if r else None


def dense_row(rows, mode, N):
    r = [x for x in rows if x["mode"] == mode and x["N"] == N and x["s"] == 0.0 and "median_ms" in x]
    return r[0] if r else None


def fmt_ms(ms):
    return f"{ms:.3f} ms" if ms < 1 else f"{ms:.1f} ms"


def main(run_dir, *repeat_dirs):
    run_dir = Path(run_dir)
    d = load(run_dir)
    rows, env = d["rows"], d["env"]
    dense_name = {"fa3": "FlashAttention-3"}.get(env["dense_backend"], env["dense_backend"])

    out = {"env": env, "cells": []}
    md = [f"# Table 5 reproduction: {env['gpu']} vs paper (GH200)\n",
          f"torch {env['torch']}, triton {env['triton']}, CUDA {env['cuda']}, bf16, Hq=32 / Hkv=2 / D=128, chunk 64. "
          f"Dense baseline: {dense_name} (`{env['dense_backend']}`). Every kernel wrapped in torch.compile and timed "
          f"with `triton.testing.do_bench`; {env['args']['repeats']} independent do_bench calls per cell, median reported"
          + (" ; Triton autotune + torch.compile state reset before every cell (`--retune`)" if env["args"].get("retune") else "")
          + ".\n",
          f"Each cell: our median time, then **(our speedup over {dense_name})**, then the paper's speedup for the same "
          "cell. Speedup > 1x means faster than the dense baseline.\n"]
    for mode in ("prefill", "decode"):
        md.append(f"\n## {mode.capitalize()} ({'batch 1' if mode == 'prefill' else 'batch 24, one new token'})\n")
        for s in SPS:
            md.append(f"\n### {mode.capitalize()}, {s * 100:g}% sparsity (top-k = {', '.join(str(round((1 - s) * N / 64)) for N in NS)} chunks)\n")
            md.append("| Method | " + " | ".join(f"{N // 1024}K" for N in NS) + " |")
            md.append("|---|" + "---|" * len(NS))
            md.append(f"| **{dense_name}** (dense baseline) | "
                      + " | ".join(fmt_ms(dense_row(rows, mode, N)["median_ms"]) for N in NS) + " |")
            for key, label, pidx in METHODS:
                cells = []
                for N in NS:
                    r = lookup(rows, mode, N, s, key)
                    if r is None or "median_ms" not in r:
                        cells.append("ERR" if r else "n/a")
                        continue
                    sp = r["speedup_vs_dense"]
                    c = f"{fmt_ms(r['median_ms'])} ({'**' if sp >= 1 else ''}{sp:.2f}x{'**' if sp >= 1 else ''})"
                    if pidx is not None:
                        c += f" · paper {PAPER[mode][N][s][pidx]:.2f}x"
                    cells.append(c)
                md.append(f"| {label} | " + " | ".join(cells) + " |")
            for N in NS:
                g = lambda b: (lookup(rows, mode, N, s, b) or {}).get("speedup_vs_dense")  # noqa: E731
                p_nsa, p_iv2, p_da = PAPER[mode][N][s]
                out["cells"].append({"mode": mode, "N": N, "s": s, "fa3_ms": dense_row(rows, mode, N)["median_ms"],
                                     "ms": {b: (lookup(rows, mode, N, s, b) or {}).get("median_ms")
                                            for b in ("da_full", "da_stage2", "infllmv2", "nsa")},
                                     "ours": {"nsa": g("nsa"), "infllmv2": g("infllmv2"), "da": g("da_full"),
                                              "da_stage2": g("da_stage2")},
                                     "paper": {"nsa": p_nsa, "infllmv2": p_iv2, "da": p_da}})
        # DA vs InfLLMv2 head-to-head
        md.append(f"\n### {mode.capitalize()}: DashAttention speedup over InfLLMv2 (ours / paper)\n")
        md.append("| Sparsity | " + " | ".join(f"{N // 1024}K" for N in NS) + " |")
        md.append("|---|" + "---|" * len(NS))
        for s in SPS:
            cs = [c for c in out["cells"] if c["mode"] == mode and c["s"] == s]
            md.append(f"| {s * 100:g}% | " + " | ".join(
                f"{c['ours']['da'] / c['ours']['infllmv2']:.2f}x / {c['paper']['da'] / c['paper']['infllmv2']:.2f}x"
                for c in cs) + " |")

    # falsification criterion from the claim card
    pre75 = [c for c in out["cells"] if c["mode"] == "prefill" and c["s"] == 0.75]
    dec = [c for c in out["cells"] if c["mode"] == "decode"]
    crit = {
        "prefill_75_da_over_fa3": [round(c["ours"]["da"], 3) for c in pre75],
        "prefill_75_da_over_infllmv2": [round(c["ours"]["da"] / c["ours"]["infllmv2"], 3) for c in pre75],
        "prefill_75_below_1.2x_fa3": any(c["ours"]["da"] < 1.2 for c in pre75),
        "prefill_75_within_10pct_of_infllmv2": any(c["ours"]["da"] / c["ours"]["infllmv2"] < 1.10 for c in pre75),
        "decode_infllmv2_matches_or_beats_da": any(c["ours"]["infllmv2"] >= c["ours"]["da"] for c in dec),
    }
    out["falsification"] = crit
    md.append("\n## Falsification criterion (claim card)\n")
    md.append("> On a comparable Hopper GPU with the same configuration, DashAttention's prefill kernel at 75% "
              "sparsity is not faster than both FlashAttention-3 and InfLLMv2 at 16K-96K (e.g. speedup over FA3 "
              "below about 1.2x or within ~10% of InfLLMv2), or InfLLMv2 matches or beats DashAttention in decoding.\n")
    md.append(f"- DashAttention prefill speedup over FA3 at 75%, N=16K..96K: {crit['prefill_75_da_over_fa3']}")
    md.append(f"- DashAttention prefill speedup over InfLLMv2 at 75%, N=16K..96K: {crit['prefill_75_da_over_infllmv2']}")
    md.append(f"- Any prefill 75% cell below 1.2x FA3: **{crit['prefill_75_below_1.2x_fa3']}**")
    md.append(f"- Any prefill 75% cell within 10% of InfLLMv2: **{crit['prefill_75_within_10pct_of_infllmv2']}**")
    md.append(f"- InfLLMv2 matches/beats DashAttention in any decode cell: **{crit['decode_infllmv2_matches_or_beats_da']}**")

    if repeat_dirs:
        runs = [(run_dir.name, d)] + [(Path(r).name, load(r)) for r in repeat_dirs]
        md.append("\n## Run-to-run check: DashAttention (all stages) speedup over FA3 in each run\n")
        md.append("| Mode | N | s | " + " | ".join(f"`{n}`" for n, _ in runs) + " | paper |")
        md.append("|---|---|---|" + "---|" * (len(runs) + 1))
        for mode in ("prefill", "decode"):
            for N in NS:
                for s in SPS:
                    vals = [(lookup(rd["rows"], mode, N, s, "da_full") or {}).get("speedup_vs_dense") for _, rd in runs]
                    md.append(f"| {mode} | {N // 1024}K | {s * 100:g}% | "
                              + " | ".join("ERR" if v is None else f"{v:.2f}x" for v in vals)
                              + f" | {PAPER[mode][N][s][2]:.2f}x |")
        out["repeats"] = [n for n, _ in runs]

    if d.get("compile_fallbacks"):
        md.append(f"\nNote: {len(d['compile_fallbacks'])} cells fell back from torch.compile to eager "
                  "(InfLLMv2's C++ ops are not traceable by torch.compile); those cells are timed eagerly.")
    (run_dir / "summary.md").write_text("\n".join(md) + "\n")
    (run_dir / "summary.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main(*sys.argv[1:])
