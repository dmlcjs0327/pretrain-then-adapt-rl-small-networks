"""Section 33 of the pre-registration, W11 (stage 56): both arms with the jointly tuned pipeline of W7 on the W9 and W10
settings, paired with the study-pipeline runs of stages 54 and 55 (same seeds and backbones).

Measures, with the code of section 32 (sec32_analyze.py) wherever it exists:
  (a) G of tuned MAE against tuned scratch, in units of the tuned scratch return (section 6 G, study2_analyze.delta,
      joint seed bootstrap 4,000, with the seed t interval of study2_review_stats.contrast).
  (b) G of study-pipeline MAE (stages 54, 55) against tuned scratch, same units.
  (c) the lift that tuning gives each arm, in units of the same arm with the study pipeline:
      scratch (R(scratch tuned) - R(scratch study)) / R(scratch study), MAE (R(MAE tuned) - R(MAE study)) / R(MAE study).
  Per setting (K = 600) and per family (W9 T1, T2, T3, the six W9 settings, the two W10 settings, all eight; K = 100,
  300, 600). T3: fixed-state reach (mean of 550/575/600, no wind) and run lift-off (reach > 5%) with Clopper-Pearson
  95% intervals, the paired reach differences, and the training-log reach as auxiliary. Also auxiliary: G with the
  fixed-state evaluation return, and the probability that one arm beats the other in a matched (setting, seed) cell
  (study2_review_stats.contrast, seed bootstrap of the cell win share).
AMBIGUITY (literal readings fixed before the results):
  - The predictions of (a) and (b) name W9 and W10 separately: W9 = mean over the six `*_rob_*` settings, W10 = mean
    over the two `traj_circle_*` settings, K = 600. The eight-setting mean is reported as auxiliary.
  - The prediction of (c) names no setting group: read as the mean over all eight settings at K = 600; the W9 and W10
    values are reported next to it.
  - The reach rate of T3 is the fixed-state reach rate of the two tuned arms on agg_rob_x500 and agg_rob_lmf2 (mean over
    the two settings of the seed means).
  - Floor rule of section 6 as in section 32: W9 settings where every compared condition has a training reach below 5%
    are dropped in the scope W9_all_nofloor (auxiliary); the main W9 value keeps all six settings, as in section 32.
Outputs: logs/study2/analysis/sec33/W11.csv (long format, the columns of sec32_analyze.COLS) and W11_meta.json.
Usage: python sec33_w11.py [--no-parse] [--coverage] [--selftest]
  --coverage  counts only (runs per cell found vs expected), no result values
  --selftest  runs every code path on a synthetic stage 56 made from stages 54/55 (values already judged in section 32)
              and prints only row counts and missing values; writes nothing into analysis/sec33
"""
import argparse
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sec32_analyze as S  # noqa: E402
from sec32_analyze import AN, RS, SCR, S10, ROB, TRACK, SYN  # noqa: E402

A = S.A
OUT = A / "sec33"
W = "W11"
ALL8 = ROB + TRACK
STAGE = 56
UT, US = "units: tuned scratch", "units: study-pipeline scratch"

def tuned_names():
    sel = json.loads((A / "w7_selection.json").read_text())
    return {arm: f"{arm}_{sel[arm]['cand']}_{(sel[arm]['pipe'] or 'base').replace('+', '_')}" for arm in ("random", "MAE")}

def frames(b):
    nm = tuned_names()
    tuned = S.take(b, STAGE, list(nm.values()), tasks=ALL8, seeds=S10, rename={v: k for k, v in nm.items()})
    dflt = pd.concat([S.take(b, 54, ["random", "MAE"], tasks=ROB, seeds=S10),
                      S.take(b, 55, ["random", "MAE"], tasks=TRACK, seeds=S10)], ignore_index=True)
    return tuned, dflt

def scopes(fl9, per_task=True):
    sc = {"W9_" + k: v for k, v in S.scopes_std(ROB, fl9, per_task=False).items()}
    sc["W10_all"] = list(TRACK)
    sc["all8"] = list(ALL8)
    if per_task:
        sc.update({"task:" + t: [t] for t in ALL8})
    return sc

def p_win(rec, fr, A_, B_, scs, extra):
    for scope, tasks in scs.items():
        c = RS.contrast(fr[fr.task.isin(tasks)], SYN, 600, S10, list(tasks), A_, B_, "ret")
        rec.add(W, measure="P_win", cond=S.jn(A_), ref=S.jn(B_), scope=scope, K=600,
                est=c["prob_improvement"] if c else None, lo=c["pi95"][0] if c else None,
                hi=c["pi95"][1] if c else None, n_seeds=len(S10), n=len(tasks),
                extra=f"share of matched (setting, seed) cells where cond > ref; {extra}",
                note=None if c else "incomplete")

def analyse(rec, b, reach_fixed, reach_train):
    tuned, dflt = frames(b)
    ft = S.combine(tuned, dflt.assign(init=dflt.init + "_default"))
    conds = ["random|FullFT", "MAE|FullFT", "random_default|FullFT", "MAE_default|FullFT"]
    fl9 = S.floor_tasks(ft[ft.task.isin(ROB)], conds)
    rec.meta[W] = {"tuned_names": tuned_names(), "floor_settings_W9": fl9}
    sc = scopes(fl9)
    fam = {k: v for k, v in sc.items() if not k.startswith("task:")}
    # (a) tuned MAE vs tuned scratch; (b) study MAE vs tuned scratch; and tuned MAE vs study MAE, all in tuned-scratch units
    S.g(rec, W, ft, ("MAE", "FullFT"), SCR, S10, sc, extra=UT)
    S.g(rec, W, ft, ("MAE_default", "FullFT"), SCR, S10, sc, extra=UT)
    S.g(rec, W, ft, ("MAE", "FullFT"), ("MAE_default", "FullFT"), S10, fam, extra=UT)
    for c in (("MAE", "FullFT"), ("MAE_default", "FullFT")):
        S.g(rec, W, ft, c, SCR, S10, fam, Ks=(600,), col="eterm", measure="G_fixed", extra=UT)
    p_win(rec, ft, ("MAE", "FullFT"), SCR, fam, UT)
    p_win(rec, ft, ("MAE_default", "FullFT"), SCR, fam, UT)
    # (c) tuning lift of each arm in units of the same arm with the study pipeline
    fd = S.combine(dflt, tuned.assign(init=tuned.init + "_tuned"))
    lab = {"random|FullFT": "random_default|FullFT", "MAE|FullFT": "MAE_default|FullFT",
           "random_tuned|FullFT": "random|FullFT", "MAE_tuned|FullFT": "MAE|FullFT"}
    S.g(rec, W, fd, ("random_tuned", "FullFT"), SCR, S10, sc, measure="lift_G", lab=lab, extra=US)
    fm = S.combine(dflt[dflt.init == "MAE"].assign(init="random"), tuned[tuned.init == "MAE"].assign(init="MAE_tuned"))
    S.g(rec, W, fm, ("MAE_tuned", "FullFT"), SCR, S10, sc, measure="lift_G",
        lab={"random|FullFT": "MAE_default|FullFT", "MAE_tuned|FullFT": "MAE|FullFT"},
        extra="units: study-pipeline MAE")
    # study-pipeline values in study-scratch units (section 32 W9/W10, for reference) and tuned MAE in the same units
    for c in (("MAE", "FullFT"), ("MAE_tuned", "FullFT")):
        S.g(rec, W, fd, c, SCR, S10, fam, Ks=(600,), lab=lab, extra=US)
    # T3 reach and lift-off; W10 fixed-state reach as auxiliary with the measurement resolution of section 32
    runs = ft[ft.K == 600]
    t3 = S.t3_scopes(ROB)
    S.reach(rec, W, runs, conds, t3, S10, reach_fixed)
    for a_, b_ in (("MAE|FullFT", "random|FullFT"), ("MAE_default|FullFT", "random|FullFT"),
                   ("random|FullFT", "random_default|FullFT"), ("MAE|FullFT", "MAE_default|FullFT")):
        S.reach_diff(rec, W, runs, a_, b_, t3, S10, reach_fixed)
    S.reach(rec, W, runs, conds, t3, S10, reach_train, "reach_train", "liftoff_train")
    S.reach(rec, W, runs, conds, {"W10_all": TRACK, **{"task:" + t: [t] for t in TRACK}}, S10, reach_fixed,
            "reach_fixed_aux", "liftoff_fixed_aux")
    for t, r in S.W10_RESOLUTION.items():
        rec.add(W, measure="fixed_eval_resolution", scope="task:" + t, est=r,
                extra="block-to-block return difference of the 16-block check (section 32)")
    return ft

# ---------------------------------------------------------------------------------------------------------- summary
def coverage(led, bud_ids, ev):
    nm = tuned_names()
    ids = [S.rid(STAGE, t, nm[a], "FullFT", s) for s in S10 for t in ALL8 for a in ("random", "MAE")]
    ref = [S.rid(st, t, a, "FullFT", s) for s in S10 for st, ts in ((54, ROB), (55, TRACK)) for t in ts
           for a in ("random", "MAE")]
    e = ev[ev.run_id.isin(ids) & ev.iter.isin(list(S.EV_ITERS))]
    er = ev[ev.run_id.isin(ref) & ev.iter.isin(list(S.EV_ITERS))]
    return dict(ledger=int(led.run_id.isin(ids).sum()), budgets=sum(i in bud_ids for i in ids), eval_rows=len(e),
                ref_ledger=int(led.run_id.isin(ref).sum()), ref_budgets=sum(i in bud_ids for i in ref),
                ref_eval_rows=len(er), expected=len(ids), ref_expected=len(ref))

def load(selftest=False):
    led, bud_ids, ev = S.load_inputs()
    b_raw = pd.read_csv(A / "budgets.csv")
    b_raw["iters"] = b_raw.run_id.str.extract(r"__it(\d+)$")[0].astype(int)
    if selftest:  # synthetic stage 56: stages 54/55 rows renamed, values perturbed
        nm = tuned_names()
        src = b_raw[b_raw.stage.isin([54, 55]) & b_raw.init.isin(["random", "MAE"]) & (b_raw["mode"] == "FullFT")].copy()
        rs = np.random.default_rng(0)
        src["ret"] = src.ret * rs.uniform(0.7, 1.4, len(src))
        src["run_id"] = src.apply(lambda r: S.rid(STAGE, r.task, nm[r.init], "FullFT", r.seed), axis=1)
        src["init"], src["stage"] = src.init.map(nm), STAGE
        b_raw = pd.concat([b_raw, src], ignore_index=True)
        e = ev[ev.stage.isin([54, 55])].copy()
        e = e[e.run_id.str.contains("__(random|MAE)__FullFT__")]
        for a, n in nm.items():
            e["run_id"] = e.run_id.str.replace(f"__{a}__FullFT__", f"__{n}__FullFT__", regex=False)
        e["run_id"] = e.run_id.str.replace(r"__st5[45]__", f"__st{STAGE}__", regex=True)
        e["reached_05"] = (e.reached_05 * rs.uniform(0.5, 1.5, len(e))).clip(0, 1)
        ev = pd.concat([ev, e], ignore_index=True)
    AN.A = A
    b = AN.with_reused(AN.add_early_eval(b_raw))
    if selftest:  # add_early_eval reads eval_fixed.csv from disk; give the synthetic runs an eterm too
        m = b.stage == STAGE
        b.loc[m, "eterm"] = b.loc[m, "ret"] * 0.9
    bk = b_raw[b_raw.K == 600].drop_duplicates("run_id").set_index("run_id")
    rt = bk.reached_05.dropna().to_dict() if "reached_05" in bk else {}
    return led, bud_ids, ev, b, S.run_reach(ev, S.EV_ITERS), rt

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", action="store_true")
    ap.add_argument("--no-parse", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    if a.coverage:
        led, bud_ids, ev = S.load_inputs()
        print(json.dumps(coverage(led, bud_ids, ev)))
        return
    if not a.no_parse and not a.selftest:
        p = subprocess.run([sys.executable, str(HERE / "study2_parse.py")], capture_output=True, text=True)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "parse_w11.out").write_text(p.stdout + p.stderr)
        if p.returncode != 0:
            raise SystemExit(f"study2_parse.py failed (exit {p.returncode}); see {OUT / 'parse_w11.out'}")
    led, bud_ids, ev, b, rf, rt = load(a.selftest)
    rec = S.Rec()
    analyse(rec, b, rf, rt)
    rows = pd.DataFrame(rec.rows.get(W, []), columns=S.COLS)
    if a.selftest:  # counts only
        miss = rows[rows.est.isna()]
        print(f"selftest: {len(rows)} rows, {len(miss)} without a value; measures {rows.measure.value_counts().to_dict()}")
        if len(miss):
            print(miss[["measure", "cond", "ref", "scope", "K", "note"]].head(20).to_string())
        return
    OUT.mkdir(parents=True, exist_ok=True)
    cov = coverage(led, bud_ids, ev)
    rows.to_csv(OUT / "W11.csv", index=False)
    (OUT / "W11_meta.json").write_text(json.dumps(dict(written=time.strftime("%Y-%m-%dT%H:%M:%S"), coverage=cov,
                                                       meta=rec.meta), indent=1, default=str))
    print("written: W11.csv, W11_meta.json in", OUT, "| coverage", cov)

if __name__ == "__main__":
    main()
