"""Section 33 of the pre-registration, expected-value analysis (exploratory): compare training from scratch and MAE
with full fine-tuning over the distribution of pipeline choices, not only at the best pipeline.

Data: the W7 screening grid of section 32 (scripts/w7_select.py), 8 pipelines {C3, C5} x {bptt 4, 32} x {fixed,
running input normalization} x 6 settings (T1-T3 on R2 and R3) x seeds 7, 42, 99, for both arms. Final return = the
terminal return at K = 600 (budgets.csv), divided by the seed-mean final return of training from scratch with the study
pipeline in the same setting (the unit of w7_select.py).
  (i)   expected normalized final return over the 8 pipelines (uniform), per arm, and the difference MAE - scratch;
        seed bootstrap (4,000, the 3 seeds resampled jointly over pipelines and settings) and per-task-family values.
  (ii)  probability that MAE beats scratch in a matched (pipeline, setting, seed) cell.
  (iii) T3: probability that a run lifts off (fixed-state reach rate > 5%, mean over 550/575/600; training-log reach
        where a run has no fixed-state evaluation), per arm, for a pipeline drawn uniformly; Clopper-Pearson 95%.
  (iv)  how often a scratch pipeline matches MAE with the study pipeline: share of pipelines whose mean exceeds it, and
        share of matched cells; tuning cost of the pipeline search in units of one 600-iteration run against the cost of
        pretraining (MAE 1.06 + data 0.20, Table 2 of the manuscript).
Output: logs/study2/analysis/sec33/expected.csv.  Usage: python sec33_expected.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w7_select as W  # noqa: E402

A = HERE.parent / "logs" / "study2" / "analysis"
OUT = A / "sec33"
FAM = {"state_setpoint_x500_clean": "T1", "ss_lmf2_clean": "T1", "recovery_x500": "T2", "recovery_lmf2": "T2",
       "agg_x500": "T3", "agg_lmf2": "T3"}
PIPES = list(W.COMBOS) + [("C3", "runnorm")]
RNG = np.random.default_rng(20261116)

def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return lo, hi

def main():
    OUT.mkdir(exist_ok=True)
    b = pd.read_csv(A / "budgets.csv")
    b6 = b[b.K == 600].set_index("run_id")
    ret = b6["ret"]
    base = {t: ret[[f"s2__st1__{t}__random__FullFT__seed{s}__it600" for s in W.SEEDS]].mean() for t in W.TASKS}
    ev = pd.read_csv(A / "eval_fixed.csv", usecols=["run_id", "iter", "disturb", "reached_05"])
    ev = ev[(ev.disturb == 0) & ev.iter.isin([550, 575, 600])].groupby("run_id").reached_05.mean()
    rows = []
    for arm in ("random", "MAE"):
        for cand, pipe in PIPES:
            for rid in W.cells(arm, cand, pipe):
                t, s = rid.split("__")[2], int(rid.split("__seed")[1].split("__")[0])
                reach = ev.get(rid, np.nan)
                src = "fixed"
                if np.isnan(reach) and "reached_05" in b6.columns:
                    reach, src = b6.loc[rid, "reached_05"], "train"
                rows.append(dict(arm=arm, pipe=f"{cand}|{pipe}", task=t, fam=FAM[t], seed=s,
                                 r=ret[rid] / base[t], reach=reach, reach_src=src))
    d = pd.DataFrame(rows)
    piv = d.pivot_table(index=["pipe", "task", "seed"], columns="arm", values="r")
    res = []

    def add(measure, scope, est, lo=None, hi=None, note=""):
        res.append(dict(measure=measure, scope=scope, est=est, lo=lo, hi=hi, note=note))

    # (i) expected normalized return over the uniform pipeline distribution, seed bootstrap
    for scope, sel in [("all", d.fam.notna()), ("T1", d.fam == "T1"), ("T2", d.fam == "T2"), ("T3", d.fam == "T3")]:
        dd = d[sel]
        m = dd.groupby(["arm", "seed"]).r.mean().unstack("arm")       # per seed: mean over pipelines and settings
        est = {a: dd[dd.arm == a].r.mean() for a in ("random", "MAE")}
        boots = []
        for _ in range(4000):
            ss = RNG.choice(m.index.values, size=len(m), replace=True)
            boots.append((m.loc[ss, "MAE"].mean(), m.loc[ss, "random"].mean()))
        boots = np.array(boots)
        for k, a in enumerate(("MAE", "random")):
            add(f"expected_return_{a}", scope, est[a], *np.percentile(boots[:, k], [2.5, 97.5]))
        diff = boots[:, 0] - boots[:, 1]
        add("expected_diff_MAE_minus_scratch", scope, est["MAE"] - est["random"], *np.percentile(diff, [2.5, 97.5]))
        best = dd.groupby(["arm", "pipe"]).r.mean()
        add("best_pipeline_MAE_minus_scratch", scope, best["MAE"].max() - best["random"].max(),
            note="screening seeds, maximum over pipelines (selection-biased)")
    # (ii) probability of improvement over matched cells
    for scope, fam in [("all", None), ("T1", "T1"), ("T2", "T2"), ("T3", "T3")]:
        p = piv if fam is None else piv[[FAM[t] == fam for t in piv.index.get_level_values("task")]]
        add("P_MAE_beats_scratch", scope, float((p["MAE"] > p["random"]).mean()), note=f"cells {len(p)}")
    # per-pipeline means and wins
    pm = d.groupby(["pipe", "arm"]).r.mean().unstack("arm")
    for pp, row in pm.iterrows():
        add("pipeline_mean_scratch", pp, row["random"]); add("pipeline_mean_MAE", pp, row["MAE"])
    add("pipelines_where_MAE_beats_scratch", "all", int((pm["MAE"] > pm["random"]).sum()), note=f"of {len(pm)}")
    # (iii) T3 lift-off probability for a uniformly drawn pipeline
    t3 = d[d.fam == "T3"]
    for a in ("random", "MAE"):
        x = t3[t3.arm == a]
        k, n = int((x.reach > 0.05).sum()), int(x.reach.notna().sum())
        add(f"T3_liftoff_{a}", "uniform pipeline", k / n, *cp(k, n), note=f"{k}/{n} runs; reach source "
            + ", ".join(f"{s} {c}" for s, c in x.reach_src.value_counts().items()))
        add(f"T3_reach_mean_{a}", "uniform pipeline", float(x.reach.mean()))
    # (iv) how often a scratch pipeline matches MAE with the study pipeline, and the tuning cost
    mae_default = pm.loc["C3|", "MAE"]
    add("scratch_pipelines_above_MAE_default", "all", int((pm["random"] > mae_default).sum()), note=f"of {len(pm)}")
    md = {(x.task, int(x.seed)): x.r for x in d[(d.arm == "MAE") & (d["pipe"] == "C3|")].itertuples()}
    sc = d[d.arm == "random"]
    add("P_scratch_cell_beats_MAE_default", "all",
        float(np.mean([r.r > md[(r.task, int(r.seed))] for r in sc.itertuples()])), note=f"cells {len(sc)}")
    add("tuning_cost_runs_per_arm", "pipeline search", 7 * len(W.TASKS) * len(W.SEEDS),
        note="7 extra pipelines x 6 settings x 3 seeds, in 600-iteration runs")
    add("pretraining_cost_runs", "MAE", 1.06 + 0.20, note="MAE pretraining 1.06 + flight data 0.20")
    out = pd.DataFrame(res)
    out.to_csv(OUT / "expected.csv", index=False)
    print("written", OUT / "expected.csv")

if __name__ == "__main__":
    main()
