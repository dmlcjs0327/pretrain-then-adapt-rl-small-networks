# Does pretrain-then-adapt work for reinforcement learning in small neural networks?

Code, pre-registration, and analysis tables of the manuscript of the same title by U. Lee and S. Lee, submitted to
*Neural Networks* (2026). The paper calls its evaluation procedure PACE (Pretrain-Adapt Controlled Evaluation), and
the environment variables below carry that name.

The study pretrains the backbone of a small recurrent policy network (145,801 weights in all) on reward-free flight
data and adapts it with PPO to three quadrotor tasks (hold, recovery, far target) on three airframes. It combines
eight pretraining methods (BC, ACP, PIDM, FDM, CPC, SPR, MAE, MAE-T) with eight adaptation methods (FullFT, Aux-SSL,
LP-FT, Small-LR, L2-SP, PartialFT, LoRA, Frozen) and runs every adaptation method on an untrained backbone as well.
One-factor tests (target-swapped, time-shuffled, target-masked, and task-agnostic data, shuffled weights, a scaled
initialization, whitened frozen features, separate actor and critic backbones) look for the causes, and a cost account
adds up the GPU time. Further runs add a behavior-cloning baseline, a hyperparameter search over eight setups,
disturbances, a tracking task, other network widths, and a second robot, the quadruped ANYmal C on flat ground and
rough terrain. `experiments/logs/study2/ledger.csv` lists every RL run
with its stage: 6,261 finished runs and 13 that stopped with an error. Of the finished runs, 148 belong to stages
that were stopped or discarded (see below).

The large artifacts (flight data, pretrained backbones, run logs, per-iteration tables) are in the companion dataset
on Hugging Face: <https://huggingface.co/datasets/LUC0327/pretrain-then-adapt-rl-small-networks>.

## Layout

| Path | Content |
|---|---|
| `aerial_gym_overlay/` | Our additions and modifications to [Aerial Gym Simulator](https://github.com/ntnu-arl/aerial_gym_simulator) v2.0.0: the pretraining package (`aerial_gym/ssl_pretrain`), the policy with the adaptation methods (`aerial_gym/nn`, `aerial_gym/rl_training/rl_games`), the tasks T1-T3, their variants, and circle tracking, the airframes R2 (X500) and R3 (LMF2), and the X500 model (`resources/robots/x500`). `setup/apply_overlay.sh` copies it onto an upstream clone. |
| `experiments/scripts/` | Flight-data collection, pretraining, evaluation, and every analysis script (`study2_*.py`). |
| `experiments/automation/` | The run dispatcher `run_study2.py` (one stage per experiment, see the table below), the GPU worker loop, and the pretraining chains (`side_jobs_*.sh`). |
| `experiments/domain2/` | The quadruped: data collection on AnymalTerrain, pretraining, the reward-free probe that chose its settings, and the environment wrapper. |
| `experiments/configs/study2_prereg_v2_ko.md` | The pre-registration, in Korean, the working language of the authors. Every section is time-stamped and was written before the runs it governs, and dated result notes record each outcome. |
| `experiments/logs/study2/` | The run ledger and the analysis tables that the paper's numbers come from (`analysis/*.csv`, `*.json`; stages 43-56 in `analysis/sec32` and `analysis/sec33`). In `mech_compat.csv`, the rows of iteration 0 of the untrained backbone (`random`) copy those of iteration 25, its first saved policy, and are not measurements of an untrained network. The two large tables (`series.csv`, per-iteration returns, and `mech_logs.csv`) are on Hugging Face. Stage 57 uses only the fixed-state evaluation, so its runs are in `eval_fixed.csv` but not in `budgets.csv` and `series.csv`. |
| `data/v3/` | Normalization statistics of the flight data. The data files themselves are on Hugging Face. |

## Names

The run and file names were fixed before the paper took its final names. **The run name `PIDM` is the paper's ACP, and
the run name `IDM` is the paper's PIDM.**

| Run or file name | Name in the paper |
|---|---|
| `random` | untrained backbone; with `FullFT`, training from scratch |
| `PIDM` | ACP, action-chunk prediction: predicts the next four commands at once, as in action chunking (Zhao et al., RSS 2023) |
| `IDM` | PIDM, proprioceptive inverse dynamics model (Fan et al., RA-L 2026) |
| `MAEs` | MAE-T |
| `MAEtswap`, `MAEtshuf`, `MAEtmask`, `MAEag` | MAE backbone pretrained on target-swapped, time-shuffled, target-masked, or task-agnostic data |
| `MAEshuf` | MAE backbone with shuffled weights |
| `AuxSSL`, `BCreg` | Aux-SSL, and its form for the BC backbone, which keeps the behavior-cloning objective |
| `LPFT`, `DiscLR`, `L2SP` | LP-FT, Small-LR, L2-SP |
| `LateFT`, `BackboneLoRA`, `EncFrozen` | PartialFT, LoRA, Frozen |
| `T1`, `T2`, `T3` | hold, recovery, far target |
| `R1`, `R2`, `R3` | generic quadrotor (the unseen airframe), X500, LMF2 (the seen airframes) |

The same endings mark the variants of the ACP backbone (`PIDMtswap`, `PIDMshuf`).
The pre-registration is a time-stamped record and keeps its original wording, in which ACP is called AP.

## Setup

The experiments ran on Ubuntu 22.04 with one RTX 3090, Python 3.8, PyTorch 2.4.1 (CUDA 11.8), Isaac Gym Preview 4,
Aerial Gym 2.0.0, rl-games 1.6.5, and warp-lang 1.0.0 (`setup/requirements.txt`).

1. Install [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym) (NVIDIA license, not redistributable) into
   the Python environment. In `isaacgym/gymutil.py`, change `parse_args` to `parse_known_args` in `parse_arguments`,
   as Aerial Gym requires.
2. Clone Aerial Gym v2.0.0 and apply the overlay:
   ```bash
   bash setup/apply_overlay.sh /opt/aerial_gym_simulator   # clones upstream, copies aerial_gym_overlay/, pip install -e
   export AERIAL_GYM_ROOT=/opt/aerial_gym_simulator
   ```
3. For the quadruped, install [IsaacGymEnvs](https://github.com/isaac-sim/IsaacGymEnvs) and set
   `ISAACGYMENVS_ROOT` to its path.
4. Download the companion dataset and place its folders as its card describes (flight data into `data/`, backbones
   into `$AERIAL_GYM_ROOT/aerial_gym/ssl_pretrain/ckpt_time_ordered_v3/`, run logs and the large tables into
   `experiments/logs/`).

Every script reads its roots from `AERIAL_GYM_ROOT`, `PACE_EXPERIMENTS` (default `experiments/` of this repository),
`PACE_DATA` (default `data/`), and `ISAACGYMENVS_ROOT`.

## Reproducing the study

```bash
cd experiments/scripts
# 1. Reward-free flight data of R2 and R3 (4,096 vehicles, scripted collector, no reward)
python collect_offline_trajectory_v3.py --robot x500 --episodes 5 --seed 1 --out ../../data/v3/x500_normal.h5
python collect_offline_trajectory_v3.py --robot x500 --episodes 4 --seed 2 --upset --out ../../data/v3/x500_upset.h5
#    (the same for lmf2_proprio_clean), then
python make_v3_data.py
# 2. Pretrained backbones, one per objective and seed (eight objectives, 25 epochs)
bash run_pretrain_v3.sh                      # or: python pretrain_time_ordered_v3.py --objective MAE --seed 7
# 3. RL runs, stage by stage (the dispatcher writes one rl-games configuration per run and a ledger line per run)
cd ../automation
python run_study2.py --stage C               # calibration of the learning rate on training from scratch
python run_study2.py --stage 1               # broad comparison
python run_study2.py --stage 2               # selected combinations with 10 seeds
#    worker_loop2.sh keeps one GPU worker busy with the stages listed in ../logs/stage_order.txt
# 4. Fixed-state evaluation of the saved policies
bash ../scripts/run_eval_progress.sh 1
# 5. Tables (budgets.csv, series.csv) and the analyses of the paper
cd ../scripts
python study2_parse.py && python study2_analyze.py && python study2_review_stats.py
python sec32_analyze.py && python sec33_w11.py && python sec33_expected.py   # stages 43-56
python sec34_w12.py                          # stage 57, with stages 1, 2, 5, 8, and 17
```

Stages of `run_study2.py` and the experiment of the paper that each one is:

| Stage | Experiment | Stage | Experiment |
|---|---|---|---|
| C | Learning-rate calibration (scratch only) | 24 | Weight-limiting methods under a constant rate |
| 1 | Broad comparison, 72 combinations, 3 seeds | 25 | Frozen and LoRA under a higher learning-rate ceiling |
| 2 | Selected combinations, 10 seeds | 26 | Task-agnostic pretraining data |
| 3 | Training from scratch for 3,000 iterations; dynamics varied per episode | 27 | Shuffled backbones, 10 seeds |
| 4 | Selected combinations under a constant rate | 28 | Single changes of the training setup, scratch |
| 5 | Shuffled backbones | 29 | Progress reward in the far-target task |
| 6 | Far-target task with closer targets | 30 | Weaker limits (Small-LR, L2-SP) |
| 7 | BC with smaller initial noise | 31 | Whitened frozen features; observation fed to the heads |
| 8 | Target-swapped data | 32 | Separate actor and critic backbones |
| 9 | Aux-SSL with smaller weights | 33 | Test of the loss of Frozen adaptation, 7 new seeds |
| 10 | Far-target task for 1,800 iterations | 34 | Random backbone with the ACP auxiliary loss |
| 11, 12 | Fixed distance curriculum; relative termination | 35 | Pretraining for 1 or 5 epochs |
| 13 | LoRA and LP-FT for 1,800 iterations in the far-target task | 36 | Success-gated distance curriculum |
| 14, 19, 21 | Network width (x0.5, x2, x4) and the calibration at x4 | 37 | Target-masked data |
| 16 | Expanded input (128 dimensions) | 38 | Random backbone with the CPC auxiliary loss |
| 17 | Time-shuffled data | 40, 41 | Quadruped, flat ground and rough terrain |
| 18 | Curricula on the unseen airframe and in the recovery task | 42 | Diverse initial states in the far-target task |
| 43 | Scaled initialization (untrained backbone with the weight scale of MAE); orthogonal GRU | 50 | Shuffled backbones under a constant rate |
| 44 | Behavior-cloning baseline (untrained backbone with the BC loss) | 51 | Hyperparameter search over eight setups, scratch and MAE (four of them from stages 1, 28, 46, 47) |
| 45 | Training from scratch for 3,000 iterations, seven more seeds | 52 | The tuned setup, 7 new seeds |
| 46 | Backpropagation length and input normalization, five seeds | 53 | Quadruped, five more seeds; scratch for 1,800 iterations |
| 47 | Learning-rate ceiling of 3e-3 | 54 | Disturbances (wind, varied dynamics, sensor noise, command latency) together |
| 48 | Standardized or whitened frozen features, more seeds | 55 | Tracking task: the target moves on a circle, which the flight data do not cover |
| 49 | Backbone output rescaled to that of an untrained backbone | 56 | Stages 54 and 55 with the tuned setup |
| 57 | Target-swapped data, time-shuffled data, and shuffled weights for MAE-FullFT in the far-target task, 7 new seeds | | |

Stage 45 is evaluated with `eval_stage45.sh`, the backbones of stage 53 come from `side_jobs_w8_backbones.sh`, and
`w1_init_scale.py` and `w7_select.py` write the inputs of stages 43 and 52. The tables `W1` to `W11` in
`analysis/sec32` and `analysis/sec33` follow the items of sections 32 and 33 of the pre-registration, which are stages
43 to 56. The backbones of stage 57 come from `pretrain_time_ordered_v3.py --objective MAE --seed <seed>` with
`--tag tswap --target-swap` or `--tag tshuf --time-shuffle`.

Stages 15, 20, 22, 23, and 39 were stopped or discarded before analysis and are not reported, as the pre-registration
records. [`UNREPORTED_ANALYSES.md`](UNREPORTED_ANALYSES.md) lists analyses that the paper leaves out, with the outcome
and the reason. The supervised students, the teacher data, the representation probes, and the cost measurement are
separate scripts (`study2_s19_*.py`, `study2_probes.py`, `measure_cost.py`).

## Cause of the far-target gain

Stage 57 repeats the one-factor tests of MAE-FullFT in the far-target task with 7 more seeds. The table gives the share
of flights that reach the target on the two seen airframes. `sec34_w12.py` computes these values, with `--seeds3` for
the first three seeds, the only ones before stage 57. Square brackets give seed-bootstrap 95% intervals.

| Backbone before FullFT adaptation | 3 seeds | 10 seeds | Fall from the original, 10 seeds (points) |
|---|---|---|---|
| MAE, original data | 41.6% | 26.8% | |
| MAE, target-swapped data (no goal) | 16.6% | 13.0% | 13.8 [3.3, 25.4] |
| MAE, time-shuffled data (no time order) | 12.3% | 18.7% | 8.1 [-3.4, 20.8] |
| MAE, shuffled weights (only the scale) | 7.6% | 9.1% | 17.8 [8.5, 28.2] |
| Untrained (training from scratch) | 0.8% | 1.0% | |

The gain thus comes mainly from what the backbone learned, in particular the goal, not from the scale of its weights.
Time-shuffled data show no clear fall with 10 seeds, so the time order cannot be named as a cause. All three changed
backbones still end clearly above training from scratch. The same tests of ACP-FullFT have 3 seeds (stages 5 and 8):
27.0% with the original data, 7.3% with target-swapped data, and 4.3% with shuffled weights.

## License

Our code is released under the BSD 3-Clause License (`LICENSE`). Files under `aerial_gym_overlay/` that modify
Aerial Gym Simulator keep the BSD 3-Clause license of the Autonomous Robots Lab, NTNU. The companion dataset is
released under CC BY 4.0.
