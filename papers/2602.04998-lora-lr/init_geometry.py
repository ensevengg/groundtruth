"""How far does the same small step in A and B move the layer's weight, for each starting point? CPU, about a minute.

W + B A, with W of shape (m, n). If every entry of A and B moves by +-lr (as in an early Adam step, random signs),
the expected size of the weight change is  lr * sqrt(m*|A|^2 + n*|B|^2).  This is a rough picture of why bigger
A and B need a smaller learning rate. It is not the paper's Hessian measurement.
"""

import json
import statistics as st
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent
R = 128
torch.manual_seed(0)
rows = []
with safe_open(next((HERE / "data/qwen3-0.6b-base").glob("*.safetensors")), "pt") as f:
    for k in sorted(f.keys()):
        if not k.endswith("self_attn.q_proj.weight"):
            continue
        W = f.get_tensor(k).float()
        m, n = W.shape
        s = torch.linalg.svdvals(W)
        size = {  # (|A|^2, |B|^2)
            "LoRA": (R / 3, 0.0),  # A uniform in +-1/sqrt(n), B = 0
            "PiSSA": (s[:R].sum().item(),) * 2,
            "MiLoRA": (s[-R:].sum().item(),) * 2,
        }
        step = {a: (m * x + n * y) ** .5 for a, (x, y) in size.items()}
        rows.append({"layer": int(k.split(".")[2]), "shape": [m, n], "top128_energy": (s[:R] ** 2).sum().item() / (s ** 2).sum().item(),
                     "bottom128_energy": (s[-R:] ** 2).sum().item() / (s ** 2).sum().item(), "s_max": s[0].item(),
                     "step_vs_lora": {a: v / step["LoRA"] for a, v in step.items()}})
        if "layers.14." in k:
            spectrum = [round(x, 4) for x in s.tolist()]
out = {"rank": R, "median": {"top128_energy": st.median(r["top128_energy"] for r in rows),
       "bottom128_energy": st.median(r["bottom128_energy"] for r in rows),
       "step_vs_lora": {a: st.median(r["step_vs_lora"][a] for r in rows) for a in ("PiSSA", "MiLoRA")}},
       "layer14_q_proj_singular_values": spectrum, "layers": sorted(rows, key=lambda r: r["layer"])}
(HERE / "results/init_geometry.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out["median"], indent=1), rows[0]["shape"], len(rows), spectrum[:5], spectrum[126:130], spectrum[-3:], len(spectrum))
