#!/bin/bash
: "${AERIAL_GYM_ROOT:?set AERIAL_GYM_ROOT}"
: "${PACE_EXPERIMENTS:?set PACE_EXPERIMENTS}"
# W8: terrain backbones for the five new seeds of the second domain, with
# the settings that the probe of section 29 selected for the five existing seeds (MAE e30 = entry masking 0.3, ACP h4 =
# four future actions), then the shuffled copies. Two lanes, one per objective. Usage: bash side_jobs_w8_backbones.sh
EXP="${PACE_EXPERIMENTS}"
D2="$EXP/domain2"
CK=${AERIAL_GYM_ROOT}/aerial_gym/ssl_pretrain/ckpt_time_ordered_v3
LOG="$EXP/logs/study2/side_jobs_w8.log"
source ~/miniconda3/etc/profile.d/conda.sh && conda activate aerialgym
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
pre() {  # objective seed args...
  local obj=$1 seed=$2; shift 2
  [ -f "$CK/P_${obj}__seed${seed}__d2terrain__backbone.pt" ] && return
  (cd "$D2" && python pretrain_d2.py --objective "$obj" --seed "$seed" --data terrain "$@" > "$EXP/logs/study2/w8_pre_${obj}_${seed}.log" 2>&1)
  echo "$obj seed $seed exit $? $(date +%H:%M)" >> "$LOG"
}
echo "w8 backbones start $(date +%H:%M)" >> "$LOG"
( for s in 123 256 512 777 2024; do pre MAE $s --mask-unit entry --mask-ratio 0.3; done ) &
( for s in 123 256 512 777 2024; do pre PIDM $s --ap-steps 4; done ) &
wait
(cd "$EXP/scripts" && python make_shuffled_backbones.py --objectives MAE PIDM --seeds 123 256 512 777 2024 --src d2terrain >> "$LOG" 2>&1)
echo "w8 backbones done $(date +%H:%M)" >> "$LOG"
