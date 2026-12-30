"""Section 32 of the pre-registration (W1-W10 = stages 43-55): every measure the section promises.

Pre-registration: experiments/configs/study2_prereg_v2_ko.md, section 32. Definitions are
those of the earlier sections and are computed with the earlier analysis code wherever it exists:
  G          section 6 main measure, study2_analyze.delta: mean over settings of (R(A) - R(B)) / R(scratch), R the seed
             mean of the training return over (0.9K, K], joint seed bootstrap (4,000). Next to it the seed-level
             Student-t interval of study2_review_stats.contrast (section 25 convention). K = 100, 300, 600 for task
             families and the setting mean, K = 600 for single settings (the quadruped: all three).
  G_fixed    the same with the fixed-state evaluation return (mean of 550/575/600, no wind; study2_analyze.add_early_eval
             'eterm'), in units of the scratch evaluation return. Auxiliary.
  accel      section 24 speed-up (study2_time_to_level.table / boot): median over (setting, seed) of scratch iterations
             / iterations of the condition to reach q * F, F = the scratch return over 541-600 after a 10-iteration
             moving average; seed bootstrap (2,000). q = 0.5 ... 1.0; the main speed-up uses q = 1.0.
  share_extra_speed  V4 (study2_v4_shuffle_speed.py): (speed-up of X - 1) / (speed-up of the reference - 1), q = 1.0,
             seed bootstrap (2,000). Re-implemented here because it is a nested function there.
  recovered  V8 (study2_v8_features.py): per seed, ratio = mean over settings of return(frozen variant) / return(FullFT,
             same backbone) at 600 iterations; recovered = (ratio_variant - ratio_Frozen) / (1 - ratio_Frozen); mean over
             seeds, seed bootstrap (4,000) and t interval. Re-implemented because V8 hard-codes stages 1 and 31.
  reach_fixed / liftoff  fixed-state evaluation (eval_fixed.csv, disturb 0), per run the mean of reached_05
             over 550/575/600 (W3: 2950/2975/3000); mean over settings of the seed means, seed bootstrap (4,000);
             lift-off = run reach > 5%, count k/n with the Clopper-Pearson 95% interval and the exact one-sided 95% upper
             bound (study2_review_stats part F). reach_train / liftoff_train: the same from the training log
             (budgets reached_05 at K = 600), auxiliary, used where a reference stage has no fixed-state evaluation
             (stages 27, 28, 33, 34).
  floor      section 6 floor rule as coded in study2_analyze.main: settings where every compared condition has a mean
             training reach (reached_05, K = 600) below 5%; scope 'all_nofloor' repeats the setting mean without them.
             Quadruped (section 29): scratch return at 600 iterations <= 0.
Scratch reference ("same setting, same seed"): unless a W says otherwise, random + FullFT of stage 2 (stage-1 cells that
stage 2 reused are copied in by study2_analyze.with_reused) for 9-setting and 5-seed grids, stage 1 for the 3-seed
screening grids, and the W's own scratch arm inside a pipeline variant (W4, W5, W7; as study2_v5_pipeline.py).
Literal readings of ambiguous rules are marked "AMBIGUITY" below.

Outputs (logs/study2/analysis/sec32/): W1.csv ... W10.csv (W6a, W6b, W6c separately; long format, one row per measure x
condition x reference x scope x K or q), meta.json (status, floor settings, W7 selection, input files), coverage.txt, parse.out, errors.txt (only on errors).
Usage:
  python sec32_analyze.py --coverage   prints counts only (runs per cell found vs expected), no result values
  python sec32_analyze.py              runs study2_parse.py (incremental), then writes the outputs; prints file names
  options: --no-parse; --only W8 [W..] (recompute these Ws only; the other Ws are read back from their CSVs); --logs DIR
           (alternative logs/study2, synthetic tests only)
"""
import argparse
import json
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

sys.dont_write_bytecode = True  # importing the launcher must not write into automation/
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EXP / "automation"))
import study2_analyze as AN  # noqa: E402
import study2_review_stats as RS  # noqa: E402
import study2_supp as SU  # noqa: E402
import study2_time_to_level as TL  # noqa: E402
import w7_select as W7S  # noqa: E402
import run_study2 as RUN  # noqa: E402  (cell lists and run names only; nothing is launched)

L = EXP / "logs" / "study2"
A = L / "analysis"
OUT = A / "sec32"
S3 = [7, 42, 99]
S5 = [7, 13, 21, 42, 99]
S10 = list(RUN.S10)
NEW7 = list(RUN.S7NEW)
D2_OLD, D2_NEW = list(RUN.S5_D2), list(RUN.S5_D2_NEW)
T6 = list(RUN.TASKS_R2R3)
T9 = list(RUN.TASKS9)
T12_9 = [t for t in T9 if not t.startswith("agg")]   # T1 and T2 on R1-R3 (section 24 confirmation cells)
T12_6 = [t for t in T6 if not t.startswith("agg")]   # T1 and T2 on R2 and R3
T3_6 = ["agg_x500", "agg_lmf2"]
ROB, TRACK = list(RUN.TASKS_ROB), list(RUN.TASKS_TRACK)
FLAT, ROUGH = list(RUN.TASKS_D3_FLAT), list(RUN.TASKS_D3_ROUGH)
SYN = 900          # stage number of combined frames (as study2_v5_pipeline.py and study2_v8_features.py)
LIFT = 0.05
B = 4000           # bootstrap draws (section 6)
SCR = ("random", "FullFT")
EV_ITERS = (550, 575, 600)
EV_ITERS_W3 = (2950, 2975, 3000)
W10_RESOLUTION = {"traj_circle_x500": 1.21e-1, "traj_circle_lmf2": 2.25e-1}
REUSE_KEEP = {(i, m) for i in ("random", "MAE", "PIDM") for m in ("FullFT", "AuxSSL")}  # study2_analyze.with_reused
rng = np.random.default_rng(32)
COLS = ["W", "measure", "cond", "ref", "scope", "K", "q", "est", "lo", "hi", "t_lo", "t_hi", "p_t", "n_seeds", "k", "n",
        "extra", "note"]
W_STAGES = {"W1": [43], "W2": [44], "W3": [45], "W4": [46], "W5": [47], "W6a": [48], "W6b": [49], "W6c": [50],
            "W7": [51, 52], "W8": [53], "W9": [54], "W10": [55]}

def jn(c):
    return "|".join(c)

def family(t):
    if t.startswith(("state_setpoint", "ss_")):
        return "T1"
    if t.startswith("recovery"):
        return "T2"
    if t.startswith("agg"):
        return "T3"
    if t.startswith("traj"):
        return "TR"
    return t

def fnum(x):
    try:
        return None if x is None or not np.isfinite(float(x)) else float(x)
    except (TypeError, ValueError):
        return None

class Rec:
    def __init__(self):
        self.rows, self.meta = {}, {}

    def add(self, W, **kw):
        r = {c: kw.get(c) for c in COLS}
        r["W"] = W
        for c in ("est", "lo", "hi", "t_lo", "t_hi", "p_t"):
            r[c] = fnum(r[c])
        self.rows.setdefault(W, []).append(r)

    def get(self, W, **key):
        for r in self.rows.get(W, []):
            if all(r.get(k) == v for k, v in key.items()):
                return r
        return None

# ---------------------------------------------------------------------------------------------------------- frames
def take(df, stage, inits, modes=("FullFT",), tasks=None, seeds=None, rename=None, iters=600):
    d = df[(df.stage == stage) & df.init.isin(list(inits)) & df["mode"].isin(list(modes))]
    if iters is not None and "iters" in d:
        d = d[d.iters == iters]
    if tasks is not None:
        d = d[d.task.isin(list(tasks))]
    if seeds is not None:
        d = d[d.seed.isin(list(seeds))]
    if rename:
        d = d.assign(init=d.init.map(lambda x: rename.get(x, x)))
    return d

def combine(*parts, key="K"):
    f = pd.concat([p for p in parts if len(p)], ignore_index=True)
    if f.empty:
        return f
    f = f.assign(stage=SYN)
    dup = f.duplicated(["task", "init", "mode", "seed", key])
    if dup.any():
        raise ValueError(f"combined frame has {int(dup.sum())} duplicate cells")
    return f

def strip(names, suffix):
    return {n: n[: -len(suffix)] for n in names if n.endswith(suffix)}

def scopes_std(tasks, floor=(), per_task=True):
    tasks = list(tasks)
    fam = {}
    for t in tasks:
        fam.setdefault(family(t), []).append(t)
    sc = {}
    for F in ("T1", "T2", "T3", "TR"):
        if F in fam:
            sc[F] = fam[F]
    if "T1" in fam and "T2" in fam:
        sc["T1T2"] = fam["T1"] + fam["T2"]
    r1 = [t for t in tasks if "baseQuad" in t]
    if r1:
        sc["R2R3"] = [t for t in tasks if t not in r1]
    sc["all"] = tasks
    nf = [t for t in tasks if t not in set(floor)]
    if floor and nf and len(nf) < len(tasks):
        sc["all_nofloor"] = nf
    if per_task:
        for t in tasks:
            sc["task:" + t] = [t]
    return sc

def t3_scopes(tasks):
    agg = [t for t in tasks if family(t) == "T3"]
    sc = {"T3": agg}
    r23 = [t for t in agg if "baseQuad" not in t]
    if len(r23) < len(agg):
        sc["T3_R2R3"] = r23
        sc["T3_R1"] = [t for t in agg if "baseQuad" in t]
    for t in agg:
        sc["task:" + t] = [t]
    return sc

def floor_tasks(fr, conds):
    """Section 6 floor rule as in study2_analyze.main (re-implemented: it is inline there)."""
    f6 = fr[(fr.K == 600) & ((fr.init + "|" + fr["mode"]).isin(conds))]
    if "reached_05" not in f6 or f6.reached_05.isna().all():
        return []
    reach = f6.groupby(["task", "init", "mode"]).reached_05.mean().groupby("task").max()
    return sorted(reach[reach < 0.05].index.tolist())

# ---------------------------------------------------------------------------------------------------------- G
def g(rec, W, fr, A_, B_, seeds, scopes, Ks=(100, 300, 600), task_Ks=(600,), col="ret", measure="G", lab=None,
      extra=None):
    """G of section 6 (study2_analyze.delta) with the seed t interval of study2_review_stats.contrast. The scratch
    reference of the frame must be labelled random|FullFT (study2_analyze.delta divides by it); lab maps internal
    labels to the labels written to the table."""
    lab = lab or {}
    for scope, tasks in scopes.items():
        f = fr[fr.task.isin(tasks)]
        for K in (task_Ks if scope.startswith("task:") else Ks):
            v = AN.delta(f, SYN, A_, B_, K, list(seeds), col, col) if len(f) else None
            t = RS.contrast(f, SYN, K, list(seeds), list(tasks), A_, B_, col) if v is not None else None
            rec.add(W, measure=measure, cond=lab.get(jn(A_), jn(A_)), ref=lab.get(jn(B_), jn(B_)), scope=scope, K=K,
                    est=v[0] if v else None, lo=v[1] if v else None, hi=v[2] if v else None,
                    t_lo=t["t95"][0] if t else None, t_hi=t["t95"][1] if t else None, p_t=t["p"] if t else None,
                    n_seeds=len(seeds), n=len(tasks), extra=extra, note=None if v else "incomplete")

def arrays(fr, conds, K, seeds, tasks, col="ret"):
    d = fr[(fr.K == K) & fr.seed.isin(seeds) & fr.task.isin(tasks)]
    d = d.assign(cond=d.init + "|" + d["mode"])
    piv = d[d.cond.isin(conds)].pivot_table(index=["task", "seed"], columns="cond", values=col)
    if any(c not in piv for c in conds):
        return None
    piv = piv.reindex(pd.MultiIndex.from_product([list(tasks), list(seeds)]))
    if piv[list(dict.fromkeys(conds))].isna().any().any():
        return None
    return {c: piv[c].values.reshape(len(tasks), len(seeds)) for c in conds}

def g_ratio(rec, W, fr, A_, R_, K, seeds, scopes, measure="G_ratio", lab=None, extra=None):
    """G(A | scratch) / G(R | scratch), the statistic of study2_analyze.delta for both, joint seed bootstrap."""
    lab = lab or {}
    ca, cr = lab.get(jn(A_), jn(A_)), lab.get(jn(R_), jn(R_))
    for scope, tasks in scopes.items():
        X = arrays(fr, [jn(A_), jn(R_), jn(SCR)], K, seeds, tasks)
        if X is None:
            rec.add(W, measure=measure, cond=ca, ref=cr, scope=scope, K=K, note="incomplete")
            continue
        Na, Nr, Z = X[jn(A_)], X[jn(R_)], X[jn(SCR)]

        def stat(idx):
            z = Z[:, idx].mean(1)
            ga = np.mean((Na[:, idx].mean(1) - z) / z)
            gr = np.mean((Nr[:, idx].mean(1) - z) / z)
            return ga / gr if abs(gr) > 1e-12 else np.nan
        S = len(seeds)
        pt = stat(np.arange(S))
        bs = [stat(rng.integers(0, S, S)) for _ in range(B)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rec.add(W, measure=measure, cond=ca, ref=cr, scope=scope, K=K, est=pt, lo=lo, hi=hi, n_seeds=S,
                n=len(tasks), extra=" ".join(x for x in ("G(cond|scratch)/G(ref|scratch)", extra) if x))

# ---------------------------------------------------------------------------------------------------------- reach
def run_reach(ev, iters):
    e = ev[ev.iter.isin(list(iters))]
    if e.empty:
        return {}
    piv = e.pivot_table(index="run_id", columns="iter", values="reached_05")
    return piv.reindex(columns=list(iters)).mean(1, skipna=False).dropna().to_dict()

def cp(k, n):
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    up1 = stats.beta.ppf(0.95, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi), float(up1)

def nmean(x, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(x, axis)

def mts(M):
    """Mean over settings of the seed means; missing runs are skipped."""
    return float(nmean(nmean(M, 1)))

def reach_mat(runs, cond, tasks, seeds, rmap):
    d = runs[((runs.init + "|" + runs["mode"]) == cond) & runs.task.isin(tasks) & runs.seed.isin(seeds)]
    M = np.full((len(tasks), len(seeds)), np.nan)
    ti, si = {t: i for i, t in enumerate(tasks)}, {s: j for j, s in enumerate(seeds)}
    for rid, t, s in zip(d.run_id, d.task, d.seed):
        M[ti[t], si[s]] = rmap.get(rid, np.nan)
    return M

def reach(rec, W, runs, conds, scopes, seeds, rmap, measure="reach_fixed", lift_measure="liftoff"):
    seeds = list(seeds)
    for cond in conds:
        for scope, tasks in scopes.items():
            tasks = list(tasks)
            M = reach_mat(runs, cond, tasks, seeds, rmap)
            v = M[~np.isnan(M)]
            n, N = int(len(v)), int(M.size)
            if n == 0:
                rec.add(W, measure=measure, cond=cond, scope=scope, n=0, note=f"no measured runs (0/{N})")
                rec.add(W, measure=lift_measure, cond=cond, scope=scope, n=0, note=f"no measured runs (0/{N})")
                continue
            note = None if n == N else f"measured {n}/{N} runs"
            S = len(seeds)
            bs = [mts(M[:, rng.integers(0, S, S)]) for _ in range(B)]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            rec.add(W, measure=measure, cond=cond, scope=scope, est=mts(M), lo=lo, hi=hi, n_seeds=S, n=n, note=note)
            k = int((v > LIFT).sum())
            clo, chi, up1 = cp(k, n)
            rec.add(W, measure=lift_measure, cond=cond, scope=scope, est=k / n, lo=clo, hi=chi, k=k, n=n,
                    extra=f"one-sided 95% upper {up1:.4f}", note=note)

def reach_diff(rec, W, runs, A_, B_, scopes, seeds, rmap, measure="reach_fixed_diff"):
    seeds = list(seeds)
    for scope, tasks in scopes.items():
        tasks = list(tasks)
        MA, MB = reach_mat(runs, A_, tasks, seeds, rmap), reach_mat(runs, B_, tasks, seeds, rmap)
        both = ~np.isnan(MA) & ~np.isnan(MB)
        n = int(both.sum())
        if n == 0:
            rec.add(W, measure=measure, cond=A_, ref=B_, scope=scope, n=0, note="no paired runs")
            continue
        MA, MB = np.where(both, MA, np.nan), np.where(both, MB, np.nan)
        S = len(seeds)

        def stat(idx):
            return mts(MA[:, idx]) - mts(MB[:, idx])
        bs = [stat(rng.integers(0, S, S)) for _ in range(B)]
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        rec.add(W, measure=measure, cond=A_, ref=B_, scope=scope, est=stat(np.arange(S)), lo=lo, hi=hi, n_seeds=S,
                n=n, note=None if n == MA.size else f"paired {n}/{MA.size} cells")

# ---------------------------------------------------------------------------------------------------------- speed
def accel(rec, W, s, combos, tasks, scope, qs=TL.QS):
    """Section 24 speed-up with study2_time_to_level.table and .boot."""
    d = s[s.task.isin(tasks)]
    tab = TL.table(d, combos, qs) if len(d) else pd.DataFrame()
    nneg = 0
    for _, gg in d.groupby(["task", "seed"]):
        cur = TL.curves(gg)
        if SCR in cur and cur[SCR].loc[541:600].mean() <= 0:
            nneg += 1  # the level q * F is not a share of progress when F <= 0 (count only)
    for i, m in combos:
        h = tab[(tab.init == i) & (tab["mode"] == m)] if len(tab) else tab
        for q in qs:
            if h is None or len(h) == 0:
                rec.add(W, measure="accel", cond=f"{i}|{m}", ref=jn(SCR), scope=scope, q=q, note="incomplete")
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = TL.boot(h, q)
            rec.add(W, measure="accel", cond=f"{i}|{m}", ref=jn(SCR), scope=scope, q=q, est=r["speedup"][0],
                    lo=r["speedup"][1], hi=r["speedup"][2], n_seeds=int(h.seed.nunique()), n=r["n"],
                    extra=json.dumps(dict(saved=r["saved"], reached=r["reached"], iters_scratch=r["iters_scratch"],
                                          iters_pre=r["iters_pre"], scratch_F_nonpositive_cells=nneg)))
    return tab

def share(rec, W, tab, base, other, scope, q=1.0, nb=2000):
    """V4 share of the extra speed, (speed-up(other) - 1) / (speed-up(base) - 1) (study2_v4_shuffle_speed.py)."""
    if tab is None or len(tab) == 0:
        rec.add(W, measure="share_extra_speed", cond=other + "|FullFT", ref=base + "|FullFT", scope=scope, q=q,
                note="incomplete")
        return
    seeds = sorted(tab.seed.unique())

    def med(init, ss):
        x = pd.concat([tab[(tab.init == init) & (tab.seed == s_)] for s_ in ss])
        x = x[x[f"s{q}"].notna() & x[f"p{q}"].notna()]
        return float(np.median(x[f"s{q}"] / x[f"p{q}"])) if len(x) else np.nan

    def sh(ss):
        o = med(base, ss)
        return (med(other, ss) - 1) / (o - 1) if np.isfinite(o) and abs(o - 1) > 1e-9 else np.nan
    pt = sh(seeds)
    bs = [sh(list(rng.choice(seeds, len(seeds)))) for _ in range(nb)]
    lo, hi = np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (np.nan, np.nan)
    rec.add(W, measure="share_extra_speed", cond=other + "|FullFT", ref=base + "|FullFT", scope=scope, q=q, est=pt,
            lo=lo, hi=hi, n_seeds=len(seeds))

# ---------------------------------------------------------------------------------------------------------- V8 share
def ratio_per_seed(fr, cv, cf, tasks, seeds):
    f = fr[(fr.K == 600) & fr.task.isin(tasks) & fr.seed.isin(seeds)]
    c = f.init + "|" + f["mode"]
    full = pd.MultiIndex.from_product([list(tasks), list(seeds)], names=["task", "seed"])
    v = f[c == cv].set_index(["task", "seed"]).ret.reindex(full)
    ff = f[c == cf].set_index(["task", "seed"]).ret.reindex(full)
    if v.isna().any() or ff.isna().any():
        return None
    return (v / ff).groupby(level="seed").mean()

def seed_summary(x):
    """Mean of per-seed values with a seed bootstrap (4,000) and a Student-t interval."""
    x = np.asarray(x, float)
    n = len(x)
    bs = [float(np.mean(x[rng.integers(0, n, n)])) for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    m = float(x.mean())
    if n > 1 and x.std(ddof=1) > 0:
        se = x.std(ddof=1) / np.sqrt(n)
        tc = stats.t.ppf(0.975, n - 1)
        tl, th, p = m - tc * se, m + tc * se, float(2 * stats.t.sf(abs(m / se), n - 1))
    else:
        tl = th = p = None
    return m, lo, hi, tl, th, p

def recovered(rec, W, fr, init, variant, scopes, seeds, tag):
    """V8 recovered share of the frozen-FullFT gap for <init>_<variant> (frozen) against plain frozen <init>."""
    out = {}
    for scope, tasks in scopes.items():
        rf = ratio_per_seed(fr, f"{init}|EncFrozen", f"{init}|FullFT", tasks, seeds)
        rv = ratio_per_seed(fr, f"{init}_{variant}|EncFrozen", f"{init}|FullFT", tasks, seeds)
        key = dict(cond=f"{init}_{variant}|EncFrozen", ref=f"{init}|EncFrozen", scope=scope)
        if rf is None or rv is None:
            rec.add(W, measure="recovered", **key, note=f"incomplete ({tag})")
            continue
        r = ((rv - rf) / (1 - rf)).values
        m, lo, hi, tl, th, p = seed_summary(r)
        rec.add(W, measure="recovered", **key, est=m, lo=lo, hi=hi, t_lo=tl, t_hi=th, p_t=p, n_seeds=len(seeds),
                n=len(tasks), extra=tag)
        for lab, rr in (("frozen_ratio", rf), ("variant_ratio", rv)):
            mm, l2, h2, _, _, _ = seed_summary(rr.values)
            rec.add(W, measure=lab, cond=key["cond"] if lab == "variant_ratio" else key["ref"],
                    ref=f"{init}|FullFT", scope=scope, est=mm, lo=l2, hi=h2, n_seeds=len(seeds), n=len(tasks),
                    extra=tag)
        out[scope] = r
    return out

# ---------------------------------------------------------------------------------------------------------- W1-W10
def w1(rec, D):
    W = "W1"
    b, s = D["b"], D["s"]
    inits = ["random_wscale", "random_orth"]
    fb = combine(take(b, 2, ["random", "MAE"], tasks=T9, seeds=S10), take(b, 43, inits, tasks=T9, seeds=S10))
    conds = ["random|FullFT", "MAE|FullFT", "random_wscale|FullFT", "random_orth|FullFT"]
    fl = floor_tasks(fb, conds)
    rec.meta[W] = {"floor_settings": fl}
    sc = scopes_std(T9, fl)
    for i in inits + ["MAE"]:
        g(rec, W, fb, (i, "FullFT"), SCR, S10, sc)
    for i in inits:
        g(rec, W, fb, ("MAE", "FullFT"), (i, "FullFT"), S10, sc)
    sub = {k: sc[k] for k in ("all", "all_nofloor", "T1", "T2", "T3", "T1T2", "R2R3") if k in sc}
    for i in inits:
        g_ratio(rec, W, fb, (i, "FullFT"), ("MAE", "FullFT"), 100, S10, sub)
    fam = {k: sc[k] for k in ("all", "T1", "T2", "T3", "R2R3") if k in sc}
    for i in inits + ["MAE"]:
        g(rec, W, fb, (i, "FullFT"), SCR, S10, fam, Ks=(600,), col="eterm", measure="G_fixed")
    runs = fb[fb.K == 600]
    t3 = t3_scopes(T9)
    reach(rec, W, runs, conds, t3, S10, D["reach"])
    for a_, b_ in (("random_wscale|FullFT", "random|FullFT"), ("random_orth|FullFT", "random|FullFT"),
                   ("MAE|FullFT", "random_wscale|FullFT"), ("MAE|FullFT", "random_orth|FullFT"),
                   ("MAE|FullFT", "random|FullFT")):
        reach_diff(rec, W, runs, a_, b_, t3, S10, D["reach"])
    reach(rec, W, runs, conds, t3, S10, D["reach_train"], "reach_train", "liftoff_train")
    # T1-T2 speed-up on R1-R3, ten seeds (the V4 cells; shuffled backbones of stages 5 and 27 alongside)
    fs = combine(take(s, 2, ["random", "MAE"], tasks=T12_9, seeds=S10), take(s, 43, inits, tasks=T12_9, seeds=S10),
                 take(s, 5, ["MAEshuf"], tasks=T12_9, seeds=S10), take(s, 27, ["MAEshuf"], tasks=T12_9, seeds=S10),
                 key="iter")
    tab = accel(rec, W, fs, [(i, "FullFT") for i in ("MAE", "random_wscale", "random_orth", "MAEshuf")], T12_9, "T1T2")
    for o in ("random_wscale", "random_orth", "MAEshuf"):
        share(rec, W, tab, "MAE", o, "T1T2")

def w2(rec, D):
    W = "W2"
    b = D["b"]
    fb = combine(take(b, 2, ["random", "MAE", "PIDM"], tasks=T9, seeds=S10),
                 take(b, 44, ["random"], modes=("BCreg",), tasks=T9, seeds=S10),
                 take(b, 34, ["random"], modes=("AuxSSLap",), tasks=T9, seeds=S10))
    conds = ["random|FullFT", "MAE|FullFT", "PIDM|FullFT", "random|BCreg", "random|AuxSSLap"]
    fl = floor_tasks(fb, conds)
    rec.meta[W] = {"floor_settings": fl}
    sc = scopes_std(T9, fl)
    for c in (("random", "BCreg"), ("random", "AuxSSLap"), ("MAE", "FullFT"), ("PIDM", "FullFT")):
        g(rec, W, fb, c, SCR, S10, sc)
    for c in (("MAE", "FullFT"), ("PIDM", "FullFT")):
        g(rec, W, fb, c, ("random", "BCreg"), S10, sc)
    g(rec, W, fb, ("MAE", "FullFT"), ("random", "AuxSSLap"), S10, sc)
    g(rec, W, fb, ("random", "BCreg"), ("random", "AuxSSLap"), S10, sc)
    fam = {k: sc[k] for k in ("all", "T1", "T2", "T3", "R2R3") if k in sc}
    for c in (("random", "BCreg"), ("MAE", "FullFT")):
        g(rec, W, fb, c, SCR, S10, fam, Ks=(600,), col="eterm", measure="G_fixed")
    runs = fb[fb.K == 600]
    t3 = t3_scopes(T9)
    reach(rec, W, runs, conds, t3, S10, D["reach"])  # stage 34 has no fixed-state evaluation: reported as missing
    for a_, b_ in (("random|BCreg", "random|FullFT"), ("MAE|FullFT", "random|BCreg"), ("PIDM|FullFT", "random|BCreg")):
        reach_diff(rec, W, runs, a_, b_, t3, S10, D["reach"])
    reach(rec, W, runs, conds, t3, S10, D["reach_train"], "reach_train", "liftoff_train")

def w3(rec, D):
    """AMBIGUITY: per-run reach of the 3,000-iteration runs = mean over the last three checkpoints 2950/2975/3000 (the
    analogue of 550/575/600); 'liftoff_any' and 'best_any' also use every checkpoint 600-3000."""
    W = "W3"
    led, ev = D["led"], D["ev"]
    runs = led[((led.stage == 3) & led.task.isin(T3_6) & (led.init == "random") & (led["mode"] == "FullFT")
                & led.seed.isin(S3) & (led.iters == 3000))
               | ((led.stage == 45) & (led.iters == 3000))].copy()
    seeds = sorted(runs.seed.unique())
    term = run_reach(ev, EV_ITERS_W3)
    e = ev[ev.run_id.isin(runs.run_id)]
    piv = e.pivot_table(index="run_id", columns="iter", values="reached_05") if len(e) else pd.DataFrame()
    anyck = piv.max(1).to_dict() if len(piv) else {}
    sc = {"T3": T3_6, "task:agg_x500": ["agg_x500"], "task:agg_lmf2": ["agg_lmf2"]}
    reach(rec, W, runs, ["random|FullFT"], sc, seeds, term)
    for scope, tasks in sc.items():
        r = runs[runs.task.isin(tasks)]
        v = pd.Series([term.get(x, np.nan) for x in r.run_id], dtype=float)
        va = pd.Series([anyck.get(x, np.nan) for x in r.run_id], dtype=float)
        n = int(v.notna().sum())
        rec.add(W, measure="best_terminal", cond="random|FullFT", scope=scope, est=v.max() if n else None, n=n,
                extra="max over runs of the 2950/2975/3000 reach")
        na = int(va.notna().sum())
        if na:
            k = int((va > LIFT).sum())
            lo, hi, up1 = cp(k, na)
            rec.add(W, measure="liftoff_any", cond="random|FullFT", scope=scope, est=k / na, lo=lo, hi=hi, k=k, n=na,
                    extra=f"any checkpoint 600-3000 above 5%; one-sided 95% upper {up1:.4f}")
            rec.add(W, measure="best_any", cond="random|FullFT", scope=scope, est=va.max(), n=na,
                    extra="max over runs and checkpoints 600-3000")
        if len(piv):
            for it in sorted(piv.columns):
                col = piv[it].reindex(r.run_id)
                if col.notna().any():
                    rec.add(W, measure="reach_curve", cond="random|FullFT", scope=scope, K=int(it), est=col.mean(),
                            n=int(col.notna().sum()), extra="mean over runs at this checkpoint")
    rec.meta[W] = {"runs": int(len(runs)), "stage3_runs": int((runs.stage == 3).sum()),
                   "stage45_runs": int((runs.stage == 45).sum())}

def w4(rec, D):
    """Within each variant (bptt32, runnorm) MAE against the scratch of the same variant, seeds 7, 13, 21, 42, 99
    (stage 28 seeds 7, 42, 99 + stage 46). AMBIGUITY: the T3 reach prediction (MAE 22% vs scratch 10%) is read as the
    runnorm arms (the 10% is the stage-28 runnorm scratch figure of section 25); every arm is reported. Stage 28 has no
    fixed-state evaluation, so reach_fixed covers only the stage-46 runs of those arms (n is given); reach_train covers
    all runs."""
    W = "W4"
    b = D["b"]
    fd_parts = [take(b, 2, ["random", "MAE"], tasks=T6, seeds=S5)]
    rec.meta[W] = {}
    for v in ("bptt32", "runnorm"):
        names = [f"random_{v}", f"MAE_{v}"]
        parts = [take(b, 28, names, tasks=T6, seeds=S3), take(b, 46, names, tasks=T6, seeds=S5)]
        fd_parts += parts
        fv = combine(*[p.assign(init=p.init.map(strip(names, "_" + v))) for p in parts])
        fl = floor_tasks(fv, ["random|FullFT", "MAE|FullFT"])
        rec.meta[W][f"floor_settings|{v}"] = fl
        g(rec, W, fv, ("MAE", "FullFT"), SCR, S5, scopes_std(T6, fl), extra=f"within {v}",
          lab={"MAE|FullFT": f"MAE_{v}|FullFT", "random|FullFT": f"random_{v}|FullFT"})
    fd = combine(*fd_parts)
    sc = scopes_std(T6, [])
    fam = {k: sc[k] for k in ("all", "T1", "T2", "T3", "T1T2")}
    ud = "units: default scratch"
    for v in ("bptt32", "runnorm"):  # in units of the default scratch (as study2_v5_pipeline.py (1), (2b))
        g(rec, W, fd, (f"random_{v}", "FullFT"), SCR, S5, fam, extra=ud)
        g(rec, W, fd, ("MAE", "FullFT"), (f"random_{v}", "FullFT"), S5, fam, extra=ud)
        g(rec, W, fd, (f"MAE_{v}", "FullFT"), SCR, S5, fam, extra=ud)
    g(rec, W, fd, ("MAE", "FullFT"), SCR, S5, fam, extra=ud)
    conds = ["random|FullFT", "MAE|FullFT"] + [f"{i}_{v}|FullFT" for v in ("bptt32", "runnorm") for i in ("random", "MAE")]
    runs = fd[fd.K == 600]
    t3 = t3_scopes(T6)
    reach(rec, W, runs, conds, t3, S5, D["reach"])
    reach(rec, W, runs, conds, t3, S5, D["reach_train"], "reach_train", "liftoff_train")
    for v in ("bptt32", "runnorm"):
        reach_diff(rec, W, runs, f"MAE_{v}|FullFT", f"random_{v}|FullFT", t3, S5, D["reach"])
        reach_diff(rec, W, runs, f"MAE_{v}|FullFT", f"random_{v}|FullFT", t3, S5, D["reach_train"], "reach_train_diff")

def w5(rec, D):
    """AMBIGUITY: 'MAE G' and 'ACP G' at C5 are read within C5 (scratch of C5 as reference and unit, as V5 'same
    variant'); the scratch change C5 - C3 is in units of the C3 scratch (stage 2 cells, seeds 7, 13, 21, 42, 99)."""
    W = "W5"
    b = D["b"]
    names = ["random_C5", "MAE_C5", "PIDM_C5"]
    p47 = take(b, 47, names, tasks=T6, seeds=S5)
    fv = combine(p47.assign(init=p47.init.map(strip(names, "_C5"))))
    fl = floor_tasks(fv, ["random|FullFT", "MAE|FullFT", "PIDM|FullFT"])
    rec.meta[W] = {"floor_settings": fl}
    sc = scopes_std(T6, fl)
    lab = {f"{i}|FullFT": f"{i}_C5|FullFT" for i in ("random", "MAE", "PIDM")}
    for i in ("MAE", "PIDM"):
        g(rec, W, fv, (i, "FullFT"), SCR, S5, sc, lab=lab, extra="within C5")
    fd = combine(take(b, 2, ["random", "MAE", "PIDM"], tasks=T6, seeds=S5), p47)
    scd = scopes_std(T6, [])
    fam = {k: scd[k] for k in ("all", "T1", "T2", "T3", "T1T2")}
    u3 = "units: C3 scratch"
    g(rec, W, fd, ("random_C5", "FullFT"), SCR, S5, scd, extra=u3)  # scratch change C5 - C3, units of C3 scratch
    for i in ("MAE", "PIDM"):
        g(rec, W, fd, (f"{i}_C5", "FullFT"), SCR, S5, fam, extra=u3)
        g(rec, W, fd, (f"{i}_C5", "FullFT"), (i, "FullFT"), S5, fam, extra=u3)
        g(rec, W, fd, (i, "FullFT"), ("random_C5", "FullFT"), S5, fam, extra=u3)
        g(rec, W, fd, (i, "FullFT"), SCR, S5, fam, extra=u3)
    conds = ["random|FullFT", "MAE|FullFT", "PIDM|FullFT", "random_C5|FullFT", "MAE_C5|FullFT", "PIDM_C5|FullFT"]
    runs = fd[fd.K == 600]
    t3 = t3_scopes(T6)
    reach(rec, W, runs, conds, t3, S5, D["reach"])
    for a_, b_ in (("MAE_C5|FullFT", "random_C5|FullFT"), ("PIDM_C5|FullFT", "random_C5|FullFT"),
                   ("random_C5|FullFT", "random|FullFT")):
        reach_diff(rec, W, runs, a_, b_, t3, S5, D["reach"])
    reach(rec, W, runs, conds, t3, S5, D["reach_train"], "reach_train", "liftoff_train")

def w6a(rec, D):
    """AMBIGUITY: 'recovered share of the frozen-FullFT gap' = V8 formula (study2_v8_features.py) with the plain Frozen
    run of the same backbone and seed (stage 1 for seeds 7, 42, 99; stage 33 for MAE seeds 13, 21) and FullFT of the
    same backbone (stage 2 with the reused stage-1 cells). Headline scope T1T2 (as V8's 83%), MAE, five seeds; the three
    screening seeds and all scopes are also reported. Whitening: stage 31 (seeds 7, 42, 99) + stage 48 (13, 21)."""
    W = "W6a"
    b = D["b"]
    fa = combine(
        take(b, 1, ["random", "MAE", "PIDM"], modes=("EncFrozen",), tasks=T6, seeds=S3),
        take(b, 33, ["MAE"], modes=("EncFrozen",), tasks=T6, seeds=[13, 21]),
        take(b, 31, ["random_whiten", "MAE_whiten", "PIDM_whiten"], modes=("EncFrozen",), tasks=T6, seeds=S3),
        take(b, 48, ["random_stdz", "MAE_stdz", "PIDM_stdz", "MAE_whiten"], modes=("EncFrozen",), tasks=T6, seeds=S5),
        take(b, 2, ["random", "MAE", "PIDM"], tasks=T6, seeds=S5))
    sc = scopes_std(T6, [], per_task=False)
    rec.meta[W] = {}
    for tag, seeds, inits in (("3 seeds", S3, ("random", "MAE", "PIDM")), ("5 seeds", S5, ("MAE",))):
        for init in inits:
            res = {v: recovered(rec, W, fa, init, v, sc, seeds, tag) for v in ("stdz", "whiten")}
            for scope in sc:  # paired difference stdz - whiten per seed
                if scope in res["stdz"] and scope in res["whiten"]:
                    m, lo, hi, tl, th, p = seed_summary(res["stdz"][scope] - res["whiten"][scope])
                    rec.add(W, measure="recovered_diff", cond=f"{init}_stdz|EncFrozen", ref=f"{init}_whiten|EncFrozen",
                            scope=scope, est=m, lo=lo, hi=hi, t_lo=tl, t_hi=th, p_t=p, n_seeds=len(seeds), extra=tag)
    scg = scopes_std(T6, [])
    for init in ("random", "MAE", "PIDM"):
        for c in ((f"{init}_stdz", "EncFrozen"), (f"{init}_whiten", "EncFrozen"), (init, "EncFrozen")):
            g(rec, W, fa, c, SCR, S3, scg, Ks=(100, 600), extra="3 seeds")
        for v in ("stdz", "whiten"):
            g(rec, W, fa, (f"{init}_{v}", "EncFrozen"), (init, "EncFrozen"), S3, scg, Ks=(600,), extra="3 seeds")
    for c in (("MAE_stdz", "EncFrozen"), ("MAE_whiten", "EncFrozen"), ("MAE", "EncFrozen")):
        g(rec, W, fa, c, SCR, S5, {k: v for k, v in scg.items() if not k.startswith("task:")}, Ks=(100, 600),
          extra="5 seeds")
    conds = [f"{i}{v}|EncFrozen" for i in ("random", "MAE", "PIDM") for v in ("", "_stdz", "_whiten")] + \
        [f"{i}|FullFT" for i in ("random", "MAE", "PIDM")]
    runs = fa[fa.K == 600]
    t3 = t3_scopes(T6)
    reach(rec, W, runs, conds, t3, S5, D["reach"])
    reach(rec, W, runs, conds, t3, S5, D["reach_train"], "reach_train", "liftoff_train")

def w6b(rec, D):
    """
    on T1 and T2 of R2 and R3, seeds 7, 42, 99 (the 2.1 is the ten-seed confirmation figure; the original MAE on the
    same cells is reported next to it)."""
    W = "W6b"
    b, s = D["b"], D["s"]
    fb = combine(take(b, 1, ["random", "MAE", "PIDM"], tasks=T6, seeds=S3),
                 take(b, 49, ["MAE_outmatch", "PIDM_outmatch"], tasks=T6, seeds=S3))
    conds = ["random|FullFT", "MAE|FullFT", "PIDM|FullFT", "MAE_outmatch|FullFT", "PIDM_outmatch|FullFT"]
    fl = floor_tasks(fb, conds)
    rec.meta[W] = {"floor_settings": fl}
    sc = scopes_std(T6, fl)
    for i in ("MAE", "PIDM"):
        g(rec, W, fb, (f"{i}_outmatch", "FullFT"), SCR, S3, sc)
        g(rec, W, fb, (i, "FullFT"), SCR, S3, sc)
        g(rec, W, fb, (f"{i}_outmatch", "FullFT"), (i, "FullFT"), S3, sc)
    runs = fb[fb.K == 600]
    t3 = t3_scopes(T6)
    reach(rec, W, runs, conds, t3, S3, D["reach"])
    for i in ("MAE", "PIDM"):
        reach_diff(rec, W, runs, f"{i}_outmatch|FullFT", f"{i}|FullFT", t3, S3, D["reach"])
    reach(rec, W, runs, conds, t3, S3, D["reach_train"], "reach_train", "liftoff_train")
    fs = combine(take(s, 1, ["random", "MAE", "PIDM"], tasks=T12_6, seeds=S3),
                 take(s, 49, ["MAE_outmatch", "PIDM_outmatch"], tasks=T12_6, seeds=S3), key="iter")
    tab = accel(rec, W, fs, [(i, "FullFT") for i in ("MAE", "PIDM", "MAE_outmatch", "PIDM_outmatch")], T12_6, "T1T2")
    for i in ("MAE", "PIDM"):
        share(rec, W, tab, i, f"{i}_outmatch", "T1T2")

def w6c(rec, D):
    """Share of the extra speed that the shuffled MAE keeps at the constant learning rate C1 (stage 50, T1 and T2 of
    R2 and R3, seeds 7, 42, 99), V4 formula; the same cells at C3 (stage 1 + stage 5) are reported alongside.
    AMBIGUITY: the prediction's C3 figure 0.52 is the ten-seed R1-R3 value of V4; the C3 row here uses the same
    twelve cells as stage 50."""
    W = "W6c"
    b, s = D["b"], D["s"]
    names = ["random_C1", "MAE_C1", "MAEshuf_C1"]
    p = take(s, 50, names, tasks=T12_6, seeds=S3)
    fs = combine(p.assign(init=p.init.map(strip(names, "_C1"))), key="iter")
    tab = accel(rec, W, fs, [("MAE", "FullFT"), ("MAEshuf", "FullFT")], T12_6, "T1T2|C1")
    share(rec, W, tab, "MAE", "MAEshuf", "T1T2|C1")
    f3 = combine(take(s, 1, ["random", "MAE"], tasks=T12_6, seeds=S3), take(s, 5, ["MAEshuf"], tasks=T12_6, seeds=S3),
                 key="iter")
    tab3 = accel(rec, W, f3, [("MAE", "FullFT"), ("MAEshuf", "FullFT")], T12_6, "T1T2|C3")
    share(rec, W, tab3, "MAE", "MAEshuf", "T1T2|C3")
    pb = take(b, 50, names, tasks=T12_6, seeds=S3)
    fb = combine(pb.assign(init=pb.init.map(strip(names, "_C1"))))
    sc = scopes_std(T12_6, [])
    lab = {f"{i}|FullFT": f"{i}_C1|FullFT" for i in ("random", "MAE", "MAEshuf")}
    for i in ("MAE", "MAEshuf"):
        g(rec, W, fb, (i, "FullFT"), SCR, S3, sc, lab=lab, extra="within C1")
    for K in (100, 600):
        g_ratio(rec, W, fb, ("MAEshuf", "FullFT"), ("MAE", "FullFT"), K, S3, {"T1T2": T12_6}, measure="position_P",
                lab=lab, extra="within C1")

def w7_recompute(braw):
    """The selection of w7_select.py recomputed from budgets.csv with its cell list (consistency check only)."""
    bb = braw[braw.K == 600].drop_duplicates("run_id").set_index("run_id").ret
    base_ids = {t: [f"s2__st1__{t}__random__FullFT__seed{s}__it600" for s in W7S.SEEDS] for t in W7S.TASKS}
    if any(i not in bb.index for ids in base_ids.values() for i in ids):
        return None, {}
    base = {t: bb[ids].mean() for t, ids in base_ids.items()}
    sel, scores = {}, {}
    for arm in ("random", "MAE"):
        sc = {}
        for cand, pipe in list(W7S.COMBOS) + [("C3", "runnorm")]:
            ids = W7S.cells(arm, cand, pipe)
            if any(i not in bb.index for i in ids):
                return None, scores
            sc[f"{cand}|{pipe}"] = float(np.mean([bb[i] / base[i.split("__")[2]] for i in ids]))
        best = max(sc.values())
        cands = [k for k, v in sc.items() if v >= best - 0.01]
        cands.sort(key=lambda k: (k.split("|")[0] != "C3") + len([p for p in k.split("|")[1].split("+") if p]))
        cand, pipe = cands[0].split("|")
        sel[arm], scores[arm] = {"cand": cand, "pipe": pipe}, sc
    return sel, scores

def w7(rec, D):
    """Selection (stage 51 + stages 1, 28, 46, 47 cells, seeds 7, 42, 99, six settings) as written by w7_select.py
    (analysis/w7_selection.json; that script defines which earlier cells the selection combines), recomputed here as
    a check. Confirmation: stage 52, seven unscreened seeds x nine settings, each arm with its own pipeline; G of the
    MAE arm in units of the scratch arm with its own pipeline. AMBIGUITY: the T3 reach prediction (12% vs 25%) names
    no airframes; T3 (three settings), T3_R2R3 and T3_R1 are all reported."""
    W = "W7"
    b, braw, sel = D["b"], D["b_raw"], D["w7sel"]
    re_sel, scores = w7_recompute(braw)
    rec.meta[W] = {"selection": {k: sel[k] for k in ("random", "MAE")},
                   "selection_recomputed_equal": (re_sel == {k: sel[k] for k in ("random", "MAE")}) if re_sel else None}
    for arm in ("random", "MAE"):
        rec.add(W, measure="selection", cond=arm, extra=f"{sel[arm]['cand']}|{sel[arm]['pipe']}",
                note="recomputed: incomplete cells" if not re_sel else
                ("recomputed: same" if re_sel[arm] == sel[arm] else f"recomputed: DIFFERS ({re_sel[arm]['cand']}|{re_sel[arm]['pipe']})"))
        for combo, v in scores.get(arm, {}).items():
            rec.add(W, measure="selection_score", cond=arm, ref=combo, est=v, n=18,
                    extra="mean normalized terminal return, stage-1 scratch units")

    def arm_rows(arm):
        cand, pipe = sel[arm]["cand"], sel[arm]["pipe"]
        if cand == "C3" and not pipe:  # the study pipeline: stage-2 confirmation runs serve (run_study2.cells(52))
            return take(b, 2, [arm], tasks=T9, seeds=NEW7)
        name = arm + f"_{cand}_{(pipe or 'base').replace('+', '_')}"
        return take(b, 52, [name], tasks=T9, seeds=NEW7, rename={name: arm})
    rS, rM = arm_rows("random"), arm_rows("MAE")
    dflt = take(b, 2, ["random", "MAE"], tasks=T9, seeds=NEW7)
    ft = combine(rS, rM, dflt.assign(init=dflt.init + "_default"))
    fl = floor_tasks(ft, ["random|FullFT", "MAE|FullFT"])
    rec.meta[W]["floor_settings"] = fl
    sc = scopes_std(T9, fl)
    ut, ud = "units: tuned scratch", "units: study-pipeline scratch"
    # labels: random / MAE = each arm with its selected pipeline; *_default = the study pipeline (stage 2)
    g(rec, W, ft, ("MAE", "FullFT"), SCR, NEW7, sc, extra=ut)            # primary: tuned MAE vs tuned scratch
    fam = {k: sc[k] for k in ("all", "all_nofloor", "T1", "T2", "T3", "R2R3") if k in sc}
    g(rec, W, ft, ("MAE_default", "FullFT"), SCR, NEW7, fam, extra=ut)   # study-pipeline MAE vs tuned scratch
    g(rec, W, ft, ("MAE", "FullFT"), ("MAE_default", "FullFT"), NEW7, fam, extra=ut)
    g(rec, W, ft, ("MAE", "FullFT"), SCR, NEW7, fam, Ks=(600,), col="eterm", measure="G_fixed", extra=ut)
    fd = combine(dflt, rS.assign(init="random_tuned"), rM.assign(init="MAE_tuned"))
    lab = {"random|FullFT": "random_default|FullFT", "MAE|FullFT": "MAE_default|FullFT",
           "random_tuned|FullFT": "random|FullFT", "MAE_tuned|FullFT": "MAE|FullFT"}
    for c in (("random_tuned", "FullFT"), ("MAE_tuned", "FullFT"), ("MAE", "FullFT")):  # study-pipeline units
        g(rec, W, fd, c, SCR, NEW7, fam, lab=lab, extra=ud)
    runs = ft[ft.K == 600]
    t3 = t3_scopes(T9)
    conds = ["random|FullFT", "MAE|FullFT", "random_default|FullFT", "MAE_default|FullFT"]
    reach(rec, W, runs, conds, t3, NEW7, D["reach"])
    for a_, b_ in (("MAE|FullFT", "random|FullFT"), ("random|FullFT", "random_default|FullFT"),
                   ("MAE|FullFT", "MAE_default|FullFT")):
        reach_diff(rec, W, runs, a_, b_, t3, NEW7, D["reach"])
    reach(rec, W, runs, conds, t3, NEW7, D["reach_train"], "reach_train", "liftoff_train")

def w8(rec, D):
    """Quadruped, ten seeds = stages 40/41 (7, 13, 21, 42, 99) + stage 53 (123, 256, 512, 777, 2024), training logs.
    ACP FullFT return over (540, 600], same flat settings and seeds 7, 13, 21, 42, 99, mean over the two flat settings
    of the ratio of seed means; per setting also reported. 'flat' = both flat settings (with and without base
    velocity)."""
    W = "W8"
    st = D["status"]["W8"]
    if not st["complete"]:
        rec.add(W, measure="status", note=f"incomplete: stage 53 {st['found']}/{st['expected']} runs; not analysed")
        rec.meta[W] = {"complete": False}
        return
    b, s = D["b"], D["s"]
    allf = ["random", "MAE", "PIDM", "MAEshuf", "PIDMshuf"]
    mf = ("FullFT", "EncFrozen", "BackboneLoRA")
    ff = combine(take(b, 40, allf, mf, FLAT, D2_OLD), take(b, 53, allf, mf, FLAT, D2_NEW))
    fr = combine(take(b, 41, ["random", "MAE", "PIDM"], ("FullFT", "EncFrozen"), ROUGH, D2_OLD),
                 take(b, 53, ["random", "MAE", "PIDM"], ("FullFT", "EncFrozen"), ROUGH, D2_NEW))
    K3 = (100, 300, 600)
    scf = {"flat": FLAT, **{"task:" + t: [t] for t in FLAT}}
    scr = {"rough": ROUGH, **{"task:" + t: [t] for t in ROUGH}}
    for o in ("MAE", "PIDM"):
        for m in mf:
            g(rec, W, ff, (o, m), SCR, S10, scf, K3, K3)
        for m in ("FullFT", "EncFrozen"):
            g(rec, W, fr, (o, m), SCR, S10, scr, K3, K3)
        g(rec, W, ff, (o + "shuf", "FullFT"), SCR, S10, scf, K3, K3)
        for K in (100, 600):
            g_ratio(rec, W, ff, (o + "shuf", "FullFT"), (o, "FullFT"), K, S10, scf, measure="position_P")
    for m in ("EncFrozen", "BackboneLoRA"):
        g(rec, W, ff, ("random", m), SCR, S10, scf, K3, K3)
    g(rec, W, fr, ("random", "EncFrozen"), SCR, S10, scr, K3, K3)
    for fx, tasks in ((ff, FLAT), (fr, ROUGH)):  # section 29 floor rule
        sc6 = fx[(fx.K == 600) & (fx.init == "random") & (fx["mode"] == "FullFT")].groupby("task").ret.mean()
        for t in tasks:
            rec.add(W, measure="floor_rule_d2", scope="task:" + t, est=float(sc6.get(t, np.nan) <= 0)
                    if t in sc6 else None, extra="1 = scratch return at 600 <= 0")
    # 1,800-iteration scratch on flat ground against ACP FullFT at 600 (seeds 7, 13, 21, 42, 99)
    s18 = s[(s.stage == 53) & (s.iters == 1800) & (s.init == "random") & (s["mode"] == "FullFT") & s.task.isin(FLAT)]
    R18 = SU.window_return(s18, 1800) if len(s18) else pd.Series(dtype=float)
    f6 = ff[(ff.K == 600) & ff.seed.isin(D2_OLD)]
    ACP6 = f6[(f6.init == "PIDM") & (f6["mode"] == "FullFT")].set_index(["task", "seed"]).ret
    SC6 = f6[(f6.init == "random") & (f6["mode"] == "FullFT")].set_index(["task", "seed"]).ret
    for scope, tasks in scf.items():
        full = pd.MultiIndex.from_product([tasks, D2_OLD])
        X = [x.reindex(full).values.reshape(len(tasks), len(D2_OLD)) if len(x) else np.full((len(tasks), 5), np.nan)
             for x in (R18, ACP6, SC6)]
        if any(np.isnan(x).any() for x in X):
            rec.add(W, measure="scratch1800_over_AP600", scope=scope, note="incomplete")
            continue
        r18, ap, s6 = X
        for lab, fn in (("scratch1800_over_AP600", lambda i: np.mean(r18[:, i].mean(1) / ap[:, i].mean(1))),
                        ("scratch1800_vs_scratch600_G", lambda i: np.mean((r18[:, i].mean(1) - s6[:, i].mean(1)) / s6[:, i].mean(1))),
                        ("ACP600_vs_scratch1800_G", lambda i: np.mean((ap[:, i].mean(1) - r18[:, i].mean(1)) / s6[:, i].mean(1)))):
            S = len(D2_OLD)
            bs = [fn(rng.integers(0, S, S)) for _ in range(B)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rec.add(W, measure=lab, cond="random|FullFT|it1800", ref="PIDM|FullFT|it600", scope=scope,
                    est=fn(np.arange(S)), lo=lo, hi=hi, n_seeds=S, n=len(tasks),
                    extra="G-type measures in units of scratch at 600" if lab != "scratch1800_over_AP600" else None)
    fs = combine(take(s, 40, allf, ("FullFT",), FLAT, D2_OLD), take(s, 53, allf, ("FullFT",), FLAT, D2_NEW), key="iter")
    accel(rec, W, fs, [(i, "FullFT") for i in ("MAE", "PIDM", "MAEshuf", "PIDMshuf")], FLAT, "flat")
    rec.meta[W] = {"complete": True}

def w9(rec, D):
    W = "W9"
    b, s = D["b"], D["s"]
    fb = combine(take(b, 54, ["random", "MAE", "PIDM"], ("FullFT", "EncFrozen"), ROB, S10))
    conds = ["random|FullFT", "MAE|FullFT", "PIDM|FullFT", "MAE|EncFrozen"]
    fl = floor_tasks(fb, conds)
    rec.meta[W] = {"floor_settings": fl}
    sc = scopes_std(ROB, fl)
    for c in (("MAE", "FullFT"), ("PIDM", "FullFT"), ("MAE", "EncFrozen")):
        g(rec, W, fb, c, SCR, S10, sc)
    g(rec, W, fb, ("MAE", "FullFT"), ("MAE", "EncFrozen"), S10, sc)
    g(rec, W, fb, ("MAE", "FullFT"), ("PIDM", "FullFT"), S10, sc)
    fam = {k: sc[k] for k in ("all", "T1", "T2", "T3") if k in sc}
    for c in (("MAE", "FullFT"), ("PIDM", "FullFT"), ("MAE", "EncFrozen")):
        g(rec, W, fb, c, SCR, S10, fam, Ks=(600,), col="eterm", measure="G_fixed")
    runs = fb[fb.K == 600]
    t3 = t3_scopes(ROB)
    reach(rec, W, runs, conds, t3, S10, D["reach"])
    for a_, b_ in (("MAE|FullFT", "random|FullFT"), ("PIDM|FullFT", "random|FullFT"), ("MAE|FullFT", "MAE|EncFrozen")):
        reach_diff(rec, W, runs, a_, b_, t3, S10, D["reach"])
    reach(rec, W, runs, conds, t3, S10, D["reach_train"], "reach_train", "liftoff_train")
    fs = combine(take(s, 54, ["random", "MAE", "PIDM"], tasks=[t for t in ROB if family(t) != "T3"], seeds=S10), key="iter")
    accel(rec, W, fs, [("MAE", "FullFT"), ("PIDM", "FullFT")], [t for t in ROB if family(t) != "T3"], "T1T2")

def w10(rec, D):
    """Training-log measures (G, speed-up); the fixed-state evaluation is auxiliary, with its measurement resolution
    ."""
    W = "W10"
    b, s = D["b"], D["s"]
    fb = combine(take(b, 55, ["random", "MAE", "PIDM"], ("FullFT", "EncFrozen"), TRACK, S10))
    conds = ["random|FullFT", "MAE|FullFT", "PIDM|FullFT", "MAE|EncFrozen"]
    sc = {"all": TRACK, **{"task:" + t: [t] for t in TRACK}}
    K3 = (100, 300, 600)
    for c in (("MAE", "FullFT"), ("PIDM", "FullFT"), ("MAE", "EncFrozen")):
        g(rec, W, fb, c, SCR, S10, sc, K3, K3)
    g(rec, W, fb, ("MAE", "FullFT"), ("MAE", "EncFrozen"), S10, sc, K3, K3)
    for c in (("MAE", "FullFT"), ("PIDM", "FullFT"), ("MAE", "EncFrozen")):
        g(rec, W, fb, c, SCR, S10, sc, Ks=(600,), task_Ks=(600,), col="eterm", measure="G_fixed")
    runs = fb[fb.K == 600]
    reach(rec, W, runs, conds, sc, S10, D["reach"], "reach_fixed_aux", "liftoff_fixed_aux")
    for t, r in W10_RESOLUTION.items():
        rec.add(W, measure="fixed_eval_resolution", scope="task:" + t, est=r,
                extra="block-to-block return difference of the 16-block check (random FullFT seed 7, 600 iterations)")
    fs = combine(take(s, 55, ["random", "MAE", "PIDM"], tasks=TRACK, seeds=S10), key="iter")
    accel(rec, W, fs, [("MAE", "FullFT"), ("PIDM", "FullFT")], TRACK, "all")
    rec.meta[W] = {}

W_FUN = {"W1": w1, "W2": w2, "W3": w3, "W4": w4, "W5": w5, "W6a": w6a, "W6b": w6b, "W6c": w6c, "W7": w7, "W8": w8,
         "W9": w9, "W10": w10}

# ---------------------------------------------------------------------------------------------------------- coverage
def rid(stage, task, init, mode, seed, iters=600):
    return f"s2__st{stage}__{task}__{init}__{mode}__seed{seed}__it{iters}"

def parse_rid(r):
    p = r.split("__")
    return dict(run_id=r, stage=int(p[1][2:]), task=p[2], init=p[3], mode=p[4], seed=int(p[5][4:]), iters=int(p[6][2:]))

def own_expected(stage):
    return [parse_rid(RUN.run_id(c)) for c in RUN.cells(stage)]

def ref_expected(stage, tasks, inits, modes, seeds, iters=600, label=None):
    rows = []
    for t in tasks:
        for i in inits:
            for m in modes:
                for s_ in seeds:
                    st = 1 if (stage == 2 and s_ in S3 and t in T6 and (i, m) in REUSE_KEEP) else stage
                    r = parse_rid(rid(st, t, i, m, s_, iters))
                    r["group"] = label or f"stage {stage} {i}|{m}"
                    rows.append(r)
    return rows

def refs_of(W):
    R = []
    if W == "W1":
        R += ref_expected(2, T9, ["random", "MAE"], ["FullFT"], S10)
        sh = [r for r in ref_expected(5, T12_6, ["MAEshuf"], ["FullFT"], S3)]
        sh += [r for r in ref_expected(27, T12_9, ["MAEshuf"], ["FullFT"], S10) if not (r["seed"] in S3 and r["task"] in T6)]
        for r in sh:
            r["group"] = "stages 5+27 MAEshuf|FullFT (speed-up)"
        R += sh
    elif W == "W2":
        R += ref_expected(2, T9, ["random", "MAE", "PIDM"], ["FullFT"], S10)
        R += ref_expected(34, T9, ["random"], ["AuxSSLap"], S10)
    elif W == "W3":
        R += ref_expected(3, T3_6, ["random"], ["FullFT"], S3, iters=3000)
    elif W == "W4":
        R += ref_expected(2, T6, ["random", "MAE"], ["FullFT"], S5)
        R += ref_expected(28, T6, ["random_bptt32", "MAE_bptt32", "random_runnorm"], ["FullFT"], S3)
    elif W == "W5":
        R += ref_expected(2, T6, ["random", "MAE", "PIDM"], ["FullFT"], S5)
    elif W == "W6a":
        R += ref_expected(1, T6, ["random", "MAE", "PIDM"], ["EncFrozen"], S3)
        R += ref_expected(33, T6, ["MAE"], ["EncFrozen"], [13, 21])
        R += ref_expected(31, T6, ["random_whiten", "MAE_whiten", "PIDM_whiten"], ["EncFrozen"], S3)
        R += ref_expected(2, T6, ["random", "MAE"], ["FullFT"], S5)
        R += ref_expected(2, T6, ["PIDM"], ["FullFT"], S3)
    elif W == "W6b":
        R += ref_expected(1, T6, ["random", "MAE", "PIDM"], ["FullFT"], S3)
    elif W == "W6c":
        R += ref_expected(1, T12_6, ["random", "MAE"], ["FullFT"], S3, label="stage 1 (C3 comparison)")
        R += ref_expected(5, T12_6, ["MAEshuf"], ["FullFT"], S3, label="stage 5 MAEshuf (C3 comparison)")
    elif W == "W7":
        ids = sorted({i for arm in ("random", "MAE") for cp_ in list(W7S.COMBOS) + [("C3", "runnorm")]
                      for i in W7S.cells(arm, *cp_)})
        ids += [f"s2__st1__{t}__random__FullFT__seed{s_}__it600" for t in W7S.TASKS for s_ in W7S.SEEDS]
        for i in sorted(set(ids)):
            r = parse_rid(i)
            if r["stage"] != 51:
                r["group"] = f"selection cells stage {r['stage']}"
                R.append(r)
        R += ref_expected(2, T9, ["random", "MAE"], ["FullFT"], NEW7, label="stage 2 study pipeline, 7 new seeds")
    elif W == "W8":
        R += own_expected(40) + own_expected(41)
        for r in R:
            r["group"] = f"stage {r['stage']}"
    return R

def coverage_data(led, bud_ids, ev):
    """Counts only: finished (ledger exit 0), parsed (in budgets.csv), fixed-state evaluated."""
    done = set(led.run_id)
    ev_ok = {}
    for its in (EV_ITERS, EV_ITERS_W3):
        e = ev[ev.iter.isin(list(its))].groupby("run_id").iter.nunique()
        ev_ok[its] = set(e[e == len(its)].index)
    cov = {}
    for W, stages in W_STAGES.items():
        own = [r for st in stages for r in own_expected(st)]
        its = EV_ITERS_W3 if W == "W3" else EV_ITERS
        cov[W] = dict(stages=stages, own=own, refs=refs_of(W), done=done, parsed=bud_ids, ev=ev_ok[its],
                      evaluated=W != "W8", found=sum(r["run_id"] in done for r in own), expected=len(own))
        cov[W]["complete"] = cov[W]["found"] == cov[W]["expected"]
    return cov

def coverage_text(cov):
    lines = []
    for W, c in cov.items():
        own, done, parsed, ev = c["own"], c["done"], c["parsed"], c["ev"]
        nd = sum(r["run_id"] in done for r in own)
        npar = sum(r["run_id"] in parsed for r in own)
        nev = sum(r["run_id"] in ev for r in own)
        st = "/".join(str(x) for x in c["stages"])
        evs = f", fixed-state evaluated {nev}/{len(own)}" if c["evaluated"] else ", no fixed-state evaluation (training logs)"
        lines.append(f"== {W} (stage {st}): finished {nd}/{len(own)}{' COMPLETE' if nd == len(own) else ' INCOMPLETE'}, "
                     f"parsed now {npar}/{len(own)}{evs}")
        df = pd.DataFrame(own)
        df["ok"] = df.run_id.isin(done)
        for (stg, i, m, it), h in df.groupby(["stage", "init", "mode", "iters"]):
            cells = h.groupby("task")
            per = cells.ok.sum()
            exp_ = cells.size()
            ok_cells = int((per == exp_).sum())
            lines.append(f"   stage {stg} {i}|{m} it{it}: {len(exp_)} settings, seeds per cell expected "
                         f"{int(exp_.min())}-{int(exp_.max())}; complete cells {ok_cells}/{len(exp_)}; runs {int(h.ok.sum())}/{len(h)}")
            for t in exp_.index:
                if per[t] < exp_[t]:
                    miss = sorted(h[(h.task == t) & ~h.ok].seed.tolist())
                    lines.append(f"      missing {t}|{i}|{m}: {int(per[t])}/{int(exp_[t])} seeds, missing seeds {miss}")
        if c["refs"]:
            rf = pd.DataFrame(c["refs"])
            for grp, h in rf.groupby("group", sort=False):
                a_ = int(h.run_id.isin(done).sum())
                p_ = int(h.run_id.isin(parsed).sum())
                e_ = int(h.run_id.isin(ev).sum())
                e3 = h[h.task.map(family) == "T3"]
                e3s = f", T3 evaluated {int(e3.run_id.isin(ev).sum())}/{len(e3)}" if len(e3) else ""
                lines.append(f"   ref {grp}: finished {a_}/{len(h)}, parsed {p_}/{len(h)}, evaluated {e_}/{len(h)}{e3s}")
                if a_ < len(h):
                    miss = h[~h.run_id.isin(done)]
                    lines.append(f"      missing {len(miss)}: " + ", ".join(miss.run_id.head(8)) + (" ..." if len(miss) > 8 else ""))
    return "\n".join(lines)

# ---------------------------------------------------------------------------------------------------------- main
def load_inputs():
    led = pd.read_csv(L / "ledger.csv")
    led = led[led.exit == 0].drop_duplicates("run_id", keep="last")
    bud_ids = set(pd.read_csv(A / "budgets.csv", usecols=["run_id"]).run_id) if (A / "budgets.csv").exists() else set()
    ev = pd.read_csv(A / "eval_fixed.csv", usecols=["run_id", "stage", "task", "iter", "disturb", "ret", "reached_05"])
    ev = ev[ev.disturb == 0]
    return led, bud_ids, ev

def main():
    global L, A, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true", help="print counts only")
    ap.add_argument("--no-parse", action="store_true", help="do not run study2_parse.py first")
    ap.add_argument("--logs", default=None, help="alternative logs/study2 directory (synthetic tests only)")
    ap.add_argument("--only", nargs="+", choices=list(W_FUN), default=None, help="recompute only these Ws")
    a = ap.parse_args()
    if a.logs:
        L = Path(a.logs)
        A = L / "analysis"
        OUT = A / "sec32"
    AN.A = A  # study2_analyze.add_early_eval / with_reused read from here
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if a.coverage:
        led, bud_ids, ev = load_inputs()
        print(coverage_text(coverage_data(led, bud_ids, ev)))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    if not a.no_parse and not a.logs:
        p = subprocess.run([sys.executable, str(HERE / "study2_parse.py")], capture_output=True, text=True)
        (OUT / "parse.out").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            raise SystemExit(f"study2_parse.py failed (exit {p.returncode}); see {OUT / 'parse.out'}")
    led, bud_ids, ev = load_inputs()
    cov = coverage_data(led, bud_ids, ev)
    (OUT / "coverage.txt").write_text(coverage_text(cov) + "\n")
    b_raw = pd.read_csv(A / "budgets.csv")
    b_raw["iters"] = b_raw.run_id.str.extract(r"__it(\d+)$")[0].astype(int)
    b = AN.with_reused(AN.add_early_eval(b_raw))
    stages = {1, 2, 5, 27, 40, 43, 49, 50, 53, 54, 55}
    cols = ["run_id", "stage", "task", "init", "mode", "seed", "iters", "iter", "ret"]
    s = pd.concat([ch[ch.stage.isin(stages) & (ch["mode"] == "FullFT")]
                   for ch in pd.read_csv(A / "series.csv", usecols=cols, chunksize=2_000_000)], ignore_index=True)
    s = AN.with_reused(s)
    bk = b_raw[b_raw.K == 600].drop_duplicates("run_id").set_index("run_id")
    D = dict(b=b, b_raw=b_raw, s=s, led=led, ev=ev, reach=run_reach(ev, EV_ITERS),
             reach_train=bk.reached_05.dropna().to_dict() if "reached_05" in bk else {},
             w7sel=json.loads((A / "w7_selection.json").read_text()), status=cov)
    rec, errors = Rec(), {}
    todo = a.only or list(W_FUN)
    old_meta = json.loads((OUT / "meta.json").read_text()) if a.only and (OUT / "meta.json").exists() else {}
    for W in W_FUN:
        if W in todo or not (OUT / f"{W}.csv").exists():
            continue
        old = pd.read_csv(OUT / f"{W}.csv").astype(object)
        rec.rows[W] = [{k: (None if (isinstance(v, float) and np.isnan(v)) else
                            (int(v) if k in ("K", "k", "n", "n_seeds") and isinstance(v, float) else v))
                        for k, v in r.items()} for r in old.to_dict("records")]
        rec.meta[W] = old_meta.get("per_W", {}).get(W, {})
        if W in old_meta.get("errors", {}):
            errors[W] = old_meta["errors"][W]
    for W, fn in W_FUN.items():
        if W not in todo:
            continue
        try:
            fn(rec, D)
        except Exception as e:  # keep going; the traceback goes to errors.txt
            errors[W] = type(e).__name__
            with open(OUT / "errors.txt", "a") as f:
                f.write(f"== {W}\n{traceback.format_exc()}\n")
    written = []
    for W in todo:
        p = OUT / f"{W}.csv"
        pd.DataFrame(rec.rows.get(W, []), columns=COLS).to_csv(p, index=False)
        written.append(p.name)
    meta = dict(written=time.strftime("%Y-%m-%dT%H:%M:%S"), status={W: dict(found=c["found"], expected=c["expected"],
                complete=c["complete"]) for W, c in cov.items()}, per_W=rec.meta, errors=errors,
                inputs={n: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((A / n).stat().st_mtime))
                        for n in ("budgets.csv", "series.csv", "eval_fixed.csv", "w7_selection.json")})
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    # printout: file names and status only (no result values)
    print("written:", ", ".join(written + ["meta.json", "coverage.txt"]), "in", OUT)
    print("status:", {W: ("complete" if c["complete"] else f"incomplete {c['found']}/{c['expected']}") for W, c in cov.items()})
    if errors:
        print("errors in:", sorted(errors), "(see errors.txt)")

if __name__ == "__main__":
    main()
