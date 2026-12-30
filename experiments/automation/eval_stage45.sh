#!/bin/bash
: "${AERIAL_GYM_ROOT:?set AERIAL_GYM_ROOT}"
: "${PACE_EXPERIMENTS:?set PACE_EXPERIMENTS}"
# Section 32 W3 (stage 45): fixed-state evaluation of the 14 runs of 3,000 iterations, at 600-3,000 every 150 iterations
# plus 2,950 and 2,975, as for the stage-3 long runs. No wind. Low priority; waits for the GPU launch lock.
source ~/miniconda3/etc/profile.d/conda.sh && conda activate aerialgym
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
S="${PACE_EXPERIMENTS}/scripts"
RL=${AERIAL_GYM_ROOT}/aerial_gym/rl_training/rl_games
IT="600 750 900 1050 1200 1350 1500 1650 1800 1950 2100 2250 2400 2550 2700 2850 2950 2975 3000"
for t in agg_x500 agg_lmf2; do
  (cd $RL && nice -n 19 python "$S/study2_eval_batch.py" --task $t --stage 45 --iters $IT 2>&1 | grep -E "Error|Traceback|nothing|written|rows" | tail -3)
  echo "$(date '+%F %T') $t done"
done
echo "$(date '+%F %T') stage 45 evaluation done"
