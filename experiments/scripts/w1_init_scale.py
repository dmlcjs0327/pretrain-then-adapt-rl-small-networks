"""W1a (pre-registration v2, section 32): per-seed, per-tensor factors that scale the default initialization of the
untrained backbone to the weight std of the pretrained MAE backbone of the same seed.
Default std (PyTorch): nn.Linear weight U(-1/sqrt(fan_in), 1/sqrt(fan_in)) -> 1/sqrt(3 fan_in); nn.GRU weights
U(-1/sqrt(H), 1/sqrt(H)) -> 1/sqrt(3 H). Only weight matrices are scaled (biases keep their default), per tensor.
Output: experiments/logs/study2/analysis/w1_init_scale.json {seed: {parameter name: factor}}.
Usage: python w1_init_scale.py
"""
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
_AG_ROOT = _os.environ.get("AERIAL_GYM_ROOT", "/opt/aerial_gym_simulator")
import json
import math
from pathlib import Path

import torch

CKPT = Path(_AG_ROOT + "/aerial_gym/ssl_pretrain/ckpt_time_ordered_v3")
OUT = Path(__file__).resolve().parent.parent / "logs" / "study2" / "analysis" / "w1_init_scale.json"
S10 = [7, 13, 21, 42, 99, 123, 256, 512, 777, 2024]
out = {}
for seed in S10:
    sd = torch.load(CKPT / f"P_MAE__seed{seed}__srcmixed__backbone.pt", map_location="cpu")["backbone_state_dict"]
    fac = {}
    for k, v in sd.items():
        if not k.endswith("weight") and not k.startswith("gru.weight"):
            continue
        if k.startswith("gru."):
            default = 1.0 / math.sqrt(3 * (v.shape[0] // 3))
        else:
            default = 1.0 / math.sqrt(3 * v.shape[1])
        fac[k] = round(float(v.std()) / default, 5)
    out[str(seed)] = fac
OUT.write_text(json.dumps(out, indent=1))
keys = list(out["7"])
for k in keys:
    vals = [out[str(s)][k] for s in S10]
    print(f"{k:24s} mean {sum(vals) / len(vals):.3f}  range {min(vals):.3f}-{max(vals):.3f}")
print("written", OUT)
