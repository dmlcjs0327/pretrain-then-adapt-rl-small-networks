"""W7 selection rule (pre-registration v2, section 32): for each arm (training from scratch = random, MAE), among the
eight pipelines {C3, C5} x {bptt 4, 32} x {fixed, running input normalization}, pick the one with the highest mean
terminal return (iterations 541-600) on the six screening settings and seeds 7, 42, 99, each return divided by the
seed-mean terminal return of training from scratch with the study pipeline (C3, bptt 4, fixed) in the same setting.
Ties within 0.01 go to the pipeline with fewer switches (C3 counts as no switch). Writes analysis/w7_selection.json
only when every cell is finished. Cells: study pipeline = stage 1; C3+bptt32 = stage 28; C3+runnorm = stage 28
(random) or 46 (MAE); C5 = stage 47; the other four = stage 51.
Usage: python w7_select.py   (runs study2_parse.py first)
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A = HERE.parent / "logs" / "study2" / "analysis"
TASKS = ["state_setpoint_x500_clean", "recovery_x500", "agg_x500", "ss_lmf2_clean", "recovery_lmf2", "agg_lmf2"]
SEEDS = [7, 42, 99]
COMBOS = {("C3", ""): (1, ""), ("C3", "bptt32"): (28, "_bptt32"), ("C5", ""): (47, "_C5"),
          ("C3", "bptt32+runnorm"): (51, "_C3_bptt32_runnorm"), ("C5", "bptt32"): (51, "_C5_bptt32"),
          ("C5", "runnorm"): (51, "_C5_runnorm"), ("C5", "bptt32+runnorm"): (51, "_C5_bptt32_runnorm")}

def cells(arm, cand, pipe):
    if (cand, pipe) == ("C3", "runnorm"):
        st, tag = (28 if arm == "random" else 46), "_runnorm"
    else:
        st, tag = COMBOS[(cand, pipe)]
    return [f"s2__st{st}__{t}__{arm}{tag}__FullFT__seed{s}__it600" for t in TASKS for s in SEEDS]

def main():
    subprocess.run([sys.executable, str(HERE / "study2_parse.py")], check=True, capture_output=True)
    b = pd.read_csv(A / "budgets.csv")
    b = b[b.K == 600].set_index("run_id")["ret"]
    base = {t: b[[f"s2__st1__{t}__random__FullFT__seed{s}__it600" for s in SEEDS]].mean() for t in TASKS}
    out, scores = {}, {}
    for arm in ("random", "MAE"):
        sc = {}
        for cand, pipe in list(COMBOS) + [("C3", "runnorm")]:
            ids = cells(arm, cand, pipe)
            if any(i not in b.index for i in ids):
                print("incomplete:", arm, cand, pipe, sum(i not in b.index for i in ids), "missing")
                return
            vals = [b[i] / base[i.split("__")[2]] for i in ids]
            sc[f"{cand}|{pipe}"] = round(float(sum(vals) / len(vals)), 4)
        best = max(sc.values())
        cands = [k for k, v in sc.items() if v >= best - 0.01]
        cands.sort(key=lambda k: (k.split("|")[0] != "C3") + len([p for p in k.split("|")[1].split("+") if p]))
        cand, pipe = cands[0].split("|")
        out[arm] = {"cand": cand, "pipe": pipe}
        scores[arm] = sc
    out["scores"] = scores
    (A / "w7_selection.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
