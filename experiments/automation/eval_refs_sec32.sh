#!/bin/bash
: "${AERIAL_GYM_ROOT:?set AERIAL_GYM_ROOT}"
: "${PACE_EXPERIMENTS:?set PACE_EXPERIMENTS}"
# Section 32 analysis prep: fixed-state evaluation of the reference
# runs that section 32 compares against but that were never fixed-state evaluated:
#   stage 28 random_bptt32 / MAE_bptt32 / random_runnorm (W4 references, 6 settings x seeds 7, 42, 99; 54 runs)
#   stage 33 MAE EncFrozen seeds 13, 21 on the 6 x500/lmf2 settings (W6a; 12 runs)
#   stage 34 random + ACP auxiliary loss (W2 second baseline, 9 settings x 10 seeds; 90 runs)
# Same evaluator and iterations (550 575 600) as the section 32 stages, low priority, outside MPS.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate aerialgym
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps-x
E="${PACE_EXPERIMENTS}"
S="$E/scripts"; RL=${AERIAL_GYM_ROOT}/aerial_gym/rl_training/rl_games
LIST="$E/logs/study2/eval_refs_sec32.list"
python - "$E/logs/study2/ledger.csv" > "$LIST" <<'PY'
import sys, pandas as pd
L = pd.read_csv(sys.argv[1]); L = L[L.exit == 0].drop_duplicates("run_id", keep="last")
six = L.task.str.contains("x500|lmf2")
sel = pd.concat([
    L[(L.stage == 28) & L.init.isin(["random_bptt32", "MAE_bptt32", "random_runnorm"])],
    L[(L.stage == 33) & (L.init == "MAE") & (L["mode"] == "EncFrozen") & L.seed.isin([13, 21]) & six],
    L[(L.stage == 34) & (L.init == "random") & (L["mode"] == "AuxSSLap")]])
for (s, t), g in sel.groupby(["stage", "task"]):
    print(s, t, " ".join(g.run_id))
PY
echo "$(date '+%F %T') $(wc -l < "$LIST") stage-task groups, $(awk '{n+=NF-2} END{print n}' "$LIST") runs"
while read -r st t ids; do
  (cd $RL && nice -n 19 python "$S/study2_eval_batch.py" --task $t --stage $st --iters 550 575 600 --runs $ids 2>&1 | command grep -E "Error|Traceback|nothing" | tail -3)
  echo "$(date '+%F %T') stage $st $t done"
done < "$LIST"
echo "$(date '+%F %T') reference evaluation done"
