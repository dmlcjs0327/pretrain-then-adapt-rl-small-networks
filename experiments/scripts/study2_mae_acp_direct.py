"""Exploratory direct comparison of MAE + FullFT and ACP (run name PIDM) + FullFT from existing runs (no new runs).
Part 6 compares MAE + FullFT with ACP + Aux-SSL. Part 1 (quadrotor): estimator of study2_review_stats.contrast
(t intervals over seeds). Part 2 (quadruped): estimator of study2_analyze.delta (seed bootstrap), as in the quadruped section.
Usage: python study2_mae_acp_direct.py  -> logs/study2/analysis/mae_acp_direct.json, mae_acp_direct_quadruped.json"""
import os as _os
from pathlib import Path as _Path
_REPO = _Path(__file__).resolve().parents[2]
_EXP_ROOT = _os.environ.get("PACE_EXPERIMENTS", str(_REPO / "experiments"))
import sys, json
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, _EXP_ROOT + "/scripts")
import study2_review_stats as R

b = R.load_budgets()
out = {}

def con(d, A, B, U, col="ret", absolute=False):
    d = d.assign(cond=d.init + "|" + d["mode"])
    piv = d[d.cond.isin([A, B, U])].pivot_table(index=["task", "seed"], columns="cond", values=col).dropna()
    if absolute:
        diff = piv[A] - piv[B]
    else:
        z = piv[U].groupby("task").mean()
        diff = (piv[A] - piv[B]) / piv.index.get_level_values("task").map(z).values
    ps = diff.groupby("seed").mean(); n = len(ps)
    m, se = ps.mean(), ps.std(ddof=1) / np.sqrt(n); tc = stats.t.ppf(0.975, n - 1)
    p = 2 * stats.t.sf(abs(m / se), n - 1)
    win = ((piv[A] > piv[B]) + 0.5 * (piv[A] == piv[B])).mean()
    nw = int((ps > 0).sum())
    return dict(mean=round(m, 3), t95=[round(m - tc * se, 3), round(m + tc * se, 3)], p=round(p, 4),
                p_A_gt_B=round(float(win), 3), seeds_A_ahead=f"{nw}/{n}", cells=len(piv),
                A_mean=round(float(piv[A].mean()), 4), B_mean=round(float(piv[B].mean()), 4), U_mean=round(float(piv[U].mean()), 4))

def show(k, r):
    out[k] = r; print(f"{k:58s} {r}")

A, B, U = "MAE|FullFT", "PIDM|FullFT", "random|FullFT"
# 1. confirmation, 10 seeds, nine settings and per family, 600 and 100 iterations
for K in (600, 100):
    d2 = b[(b.stage == 2) & (b.K == K) & b.seed.isin(R.S10)]
    for fam in (None, "T1", "T2", "T3"):
        T = R.fam_tasks(sorted(d2.task.unique()), fam)
        show(f"conf K{K} {fam or '9 settings'} return", con(d2[d2.task.isin(T)], A, B, U))
# fixed-state evaluation return, 600
d2 = b[(b.stage == 2) & (b.K == 600) & b.seed.isin(R.S10)]
show("conf K600 9 settings fixed-state return (eterm)", con(d2, A, B, U, col="eterm"))
# 2. T3 reach rate, fixed-state evaluation (mean of 550/575/600), percentage points
ev = pd.read_csv(R.A_DIR / "eval_fixed.csv")
for L in (0.0, 1.0, 2.0):
    e = ev[(ev.disturb == L) & ev.iter.isin([550, 575, 600])]
    reach = e.groupby("run_id").reached_05.mean(); wret = e.groupby("run_id").ret.mean()
    d = d2.copy(); d["reach"] = d.run_id.map(reach); d["wret"] = d.run_id.map(wret)
    dT3 = d[d.task.str.startswith("agg")]
    show(f"conf T3 reach (abs) wind L{L:g}", con(dT3, A, B, U, col="reach", absolute=True))
    if L > 0:
        show(f"conf 9 settings fixed-state return wind L{L:g}", con(d, A, B, U, col="wret"))
# 2b. T3 reach on R2 and R3 only, the basis of the reach rates in the text (MAE 27%, ACP 22%, scratch 1%)
e = ev[(ev.disturb == 0.0) & ev.iter.isin([550, 575, 600])]
d = d2.copy(); d["reach"] = d.run_id.map(e.groupby("run_id").reached_05.mean())
show("conf T3 reach (abs) R2 and R3", con(d[d.task.isin(["agg_lmf2", "agg_x500"])], A, B, U, col="reach", absolute=True))
# 3. broad comparison (stage 1), six settings, 3 seeds
d1 = b[(b.stage == 1) & (b.K == 600)]
show("broad K600 6 settings return", con(d1, A, B, U))
for fam in ("T1", "T2", "T3"):
    T = R.fam_tasks(sorted(d1.task.unique()), fam)
    show(f"broad K600 {fam} return", con(d1[d1.task.isin(T)], A, B, U))
# 4. quadruped: stage 40 (flat, flat without base velocity), stage 41 (rough with and without curriculum), 5 seeds
for st in (40, 41):
    dq = b[(b.stage == st) & (b.K == 600)]
    for t in sorted(dq.task.unique()):
        show(f"quadruped {t}", con(dq[dq.task == t], A, B, U))
    show(f"quadruped stage{st} both", con(dq, A, B, U))
dq = b[b.stage.isin([40, 41]) & (b.K == 600)]
show("quadruped 4 settings", con(dq, A, B, U))
# 5. progress reward (stage 29)
dp = b[(b.stage == 29) & (b.K == 600)]
for s in ("prog10", "prog100"):
    show(f"progress {s} T3 reach-type return", con(dp, f"MAE_{s}|FullFT", f"PIDM_{s}|FullFT", f"random_{s}|FullFT"))
# 6. ACP with Aux-SSL, the other top combination, same estimators
C = "PIDM|AuxSSL"
d2 = b[(b.stage == 2) & (b.K == 600) & b.seed.isin(R.S10)]
show("conf K600 9 settings return MAE|FullFT vs ACP|AuxSSL", con(d2, A, C, U))
show("conf K600 9 settings return ACP|AuxSSL vs scratch", con(d2, C, U, U))
show("conf K600 9 settings fixed-state return MAE|FullFT vs ACP|AuxSSL", con(d2, A, C, U, col="eterm"))
d1 = b[(b.stage == 1) & (b.K == 600)]
show("broad K600 6 settings return MAE|FullFT vs ACP|AuxSSL", con(d1, A, C, U))
for X in (A, B, C):
    show(f"broad K600 6 settings return {X} vs scratch", con(d1, X, U, U))
json.dump(out, open(R.A_DIR / "mae_acp_direct.json", "w"), indent=1)

# ---- quadruped ----
import study2_analyze as AN
b = R.load_budgets()
out = {}
for st in (40, 41):
    d = b[b.stage == st]
    for t in sorted(d.task.unique()):
        f = d[d.task == t].assign(stage=1)
        for K in (100, 600):
            out[f"{t}|ACP-MAE|K{K}"] = AN.delta(f, 1, ("PIDM", "FullFT"), ("MAE", "FullFT"), K)
            out[f"{t}|ACP-scratch|K{K}"] = AN.delta(f, 1, ("PIDM", "FullFT"), ("random", "FullFT"), K)
            out[f"{t}|MAE-scratch|K{K}"] = AN.delta(f, 1, ("MAE", "FullFT"), ("random", "FullFT"), K)
f = b[b.stage.isin([40, 41])].assign(stage=1)
out["4 settings|ACP-MAE|K600"] = AN.delta(f, 1, ("PIDM", "FullFT"), ("MAE", "FullFT"), 600)
# quadrotor confirmation with the same bootstrap estimator, for comparison with the t interval
d2 = b[b.stage == 2].assign(stage=1)
out["quadrotor conf 9 settings|MAE-ACP|K600 (bootstrap)"] = AN.delta(d2, 1, ("MAE", "FullFT"), ("PIDM", "FullFT"), 600, seeds=R.S10)
for k, v in out.items():
    print(f"{k:50s} {v}")
json.dump(out, open(R.A_DIR / "mae_acp_direct_quadruped.json", "w"), indent=1)
