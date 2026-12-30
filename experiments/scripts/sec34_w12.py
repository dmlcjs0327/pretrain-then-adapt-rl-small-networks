"""W12 (section 34 of the pre-registration, stage 57): far-target reach rate of the MAE variants with 10 seeds.
Measure: fixed-state evaluation, reached_05 averaged over iterations 550, 575, 600, then over agg_x500 and agg_lmf2.
Output: per-variant mean with Student-t and seed-bootstrap 95% intervals, and paired differences over the seeds:
(a) original MAE - variant, (b) variant - training from scratch. Usage: python sec34_w12.py [--seeds3]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

A = Path(__file__).resolve().parent.parent / "logs/study2/analysis"
S10 = [7, 13, 21, 42, 99, 123, 256, 512, 777, 2024]
S = [7, 42, 99] if "--seeds3" in sys.argv else S10
T = ["agg_x500", "agg_lmf2"]
STAGES = {"random": [1, 2], "MAE": [1, 2], "MAEtswap": [8, 57], "MAEtshuf": [17, 57], "MAEshuf": [5, 57]}
e = pd.read_csv(A / "eval_fixed.csv").drop_duplicates(["run_id", "iter", "disturb"], keep="last")
e = e[(e.disturb == 0) & e.iter.isin([550, 575, 600]) & e.task.isin(T) & (e["mode"] == "FullFT")]
rng = np.random.default_rng(0)
boot = rng.integers(0, len(S), size=(10000, len(S)))

def ci(x):
    x = np.asarray(x, float); m = x.mean(); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    b = np.percentile(x[boot].mean(1), [2.5, 97.5])
    return f"{m:6.1f}  t [{m - h:6.1f}, {m + h:6.1f}]  boot [{b[0]:6.1f}, {b[1]:6.1f}]"

R = {}
for i, st in STAGES.items():
    d = e[(e.init == i) & e.stage.isin(st) & e.seed.isin(S)]
    p = 100 * d.groupby(["task", "seed", "run_id"]).reached_05.mean().groupby(["task", "seed"]).last().unstack()
    n = int(p.notna().sum().sum()) if len(p) else 0
    print(f"{i:9s} runs {n:2d}/{len(S) * 2}", end="  ")
    if n < len(S) * 2:
        print("incomplete"); continue
    p = p.loc[T, S]; R[i] = p.mean(0)
    print(ci(R[i]), " by airframe", {t: round(p.loc[t].mean(), 1) for t in T}, " runs above 4.4%:", int((p.values > 4.4).sum()))
for i in ("MAEtswap", "MAEtshuf", "MAEshuf"):
    if i in R:
        print(f"MAE - {i:9s}", ci(R["MAE"] - R[i]), " | ", f"{i} - scratch", ci(R[i] - R["random"]))
