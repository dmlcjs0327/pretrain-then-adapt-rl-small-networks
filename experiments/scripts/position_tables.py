"""Position of an altered backbone between training from scratch (0) and MAE (1), from the fixed-state evaluation and the
training return (stages 1, 5, 8, 17, and 37). Imported by study2_v6_v7_v14_eval.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

A = Path(__file__).resolve().parent.parent / "logs" / "study2" / "analysis"
T12 = ["state_setpoint_x500_clean", "ss_lmf2_clean", "recovery_x500", "recovery_lmf2"]
T3 = ["agg_x500", "agg_lmf2"]
SEEDS = [7, 42, 99]


def boot(fn):
    """The value over the three seeds and the range of its single-seed values."""
    pt = fn(SEEDS)
    singles = [fn([sd]) for sd in SEEDS]
    return pt, np.nanmin(singles), np.nanmax(singles)


def ev_table():
    ev = pd.read_csv(A / "eval_fixed.csv").drop_duplicates(["run_id", "iter", "disturb"], keep="last")
    return ev[(ev.disturb == 0) & ev.seed.isin(SEEDS)]


def positions(ev, alt, stage):
    """P = G(alt, random) / G(MAE, random), early on the 100-iteration evaluation in T1-T2, final on the training
    return at 600 iterations in T3 (FullFT), as study2_s10.py."""
    e = ev[(ev["mode"] == "FullFT") & (((ev.stage == 1) & ev.init.isin(["random", "MAE"])) | ((ev.stage == stage) & (ev.init == alt)))]
    if alt not in set(e.init):
        return None
    e100 = e[e.iter == 100].pivot_table(index=["task", "seed"], columns="init", values="ret")
    eterm = e[e.iter >= 550].groupby(["task", "init", "seed"]).ret.mean().unstack("init")
    den_e = eterm["random"].groupby("task").mean()
    b = pd.read_csv(A / "budgets.csv")
    b = b[(b.K == 600) & b.seed.isin(SEEDS) & (b["mode"] == "FullFT") & b.task.isin(T3)]
    b = b[((b.stage == 1) & b.init.isin(["random", "MAE"])) | ((b.stage == stage) & (b.init == alt))]
    tr = b.pivot_table(index=["task", "seed"], columns="init", values="ret")
    den_t = tr["random"].groupby("task").mean()

    def G(tab, tasks, den, x, ss):
        return np.mean([(tab.loc[t].reindex(ss)[x].mean() - tab.loc[t].reindex(ss)["random"].mean()) / den[t] for t in tasks])
    out = {}
    for name, tab, tasks, den in (("early", e100, T12, den_e), ("final", tr, T3, den_t)):
        if alt not in tab.columns or tab[alt].reindex(pd.MultiIndex.from_product([tasks, SEEDS])).isna().any():
            return None
        out[name] = boot(lambda ss: G(tab, tasks, den, alt, ss) / G(tab, tasks, den, "MAE", ss))
    return out
