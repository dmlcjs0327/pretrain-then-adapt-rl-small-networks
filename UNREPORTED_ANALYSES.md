# Analyses that the paper leaves out

This file lists analyses that we ran but that the paper omits or gives only in a short statement, with the outcome and
the reason. The stage table in `README.md` lists every stage. Table names refer to
`experiments/logs/study2/analysis/`, script names to `experiments/scripts/`.

Unless stated otherwise, the results are from the two seen airframes (X500 and LMF2), seeds 7, 42, and 99, and 600
iterations. A gain is the final return minus that of training from scratch, in units of the final return of training
from scratch. The reach rate is the share of episodes of the fixed-state evaluation that come within 0.5 m of the
target, as the mean over iterations 550, 575, and 600. Square brackets give 95% intervals. Combinations are named
pretraining-adaptation, as in the paper.

For comparison, the far-target reach rate with the original data is 0.8% for training from scratch, 42% for MAE-FullFT,
and 27% for ACP-FullFT. With 10 seeds (stage 2), these rates are 1.0%, 27%, and 22%. The tests with target-swapped data,
time-shuffled data, and shuffled weights are in the paper. For MAE-FullFT, they have 10 seeds since stage 57, and
`README.md` gives their results.

## 1. Tests that could not separate the hypotheses

1. **Target-masked data (stage 37).** The three goal entries of the state were set to zero during pretraining.
   - Outcome: the far-target reach rate is 17% for MAE-FullFT and 6% for ACP-FullFT.
   - Reason: the input weights of the masked entries kept their initial values, so the test changed the scale of these
     weights together with the goal. Target-swapped data (stages 8 and 57) avoid this.
   - Files: `v14_v15.json`, `eval_fixed.csv`, `study2_v14_v15.py`
2. **Task-agnostic data (stage 26).** Flights with a random desired velocity replaced the flights toward a waypoint.
   - Outcome: the far-target reach rate is 14% for MAE-FullFT and 0.6% for ACP-FullFT.
   - Reason: these data change the flight behavior together with the goal. Target-swapped data remove the goal alone.
   - Files: `eval_fixed.csv`, `budgets.csv`, `collect_offline_trajectory_v3ag.py`
3. **Output-matched backbones (stage 49).** Each output unit of a pretrained backbone was rescaled to the spread of an
   untrained backbone.
   - Outcome: the far-target reach rate falls to 10% for MAE-FullFT and to 3% for ACP-FullFT.
   - Reason: the rescaling broke the learned mapping, so the test could not isolate the scale.
   - Files: `sec32/W6b.csv`, `sec32_analyze.py`
4. **Input of 128 values (stage 16).** Half of the input is a fixed random map of the state and half is noise. The test
   asked whether a larger input reduces the loss of Frozen adaptation.
   - Outcome: the final gain of MAE-Frozen changes from -0.41 to -0.11, and that of MAE-FullFT from +0.78 to +0.16, each
     against training from scratch with the same input.
   - Reason: the larger input also shrank the gain of pretraining, so the test could not tell a smaller loss of Frozen
     adaptation from a smaller gain of pretraining.
   - Files: `budgets.csv`, `aerial_gym_overlay/aerial_gym/ssl_pretrain/expand.py` (path from the repository root)
5. **Curricula (stages 11, 18, 36, and 42).** The target distance grew during training, on a fixed schedule (stages 11
   and 18) or with the success rate (stages 36 and 42). In stage 42, the episodes also started from diverse states. A
   second part of stage 18 let the initial upset of the recovery task grow.
   - Outcome of the fixed schedule: the far-target reach rate is 14% for training from scratch, 15% for MAE-FullFT, and
     13% for ACP-FullFT.
   - Outcome of the success-gated schedule (10 seeds): the reach rate rises to 15-22% at 300 iterations and falls to
     8-9% at the end in all three conditions. Without a curriculum, the same seeds end at 1%, 27%, and 22%.
   - Outcome with diverse initial states: the reach rate from these states is 11% for training from scratch and 13% for
     MAE-FullFT with the success-gated schedule, against 2% and 6% without it.
   - Outcome on the generic airframe, which the pretraining data leave out: with the fixed schedule, the reach rate is
     18% for training from scratch, 8% for MAE-FullFT, and 17% for ACP-FullFT.
   - A distance curriculum thus helped training from scratch, and pretraining gave no clear further gain under it
     (MAE-FullFT +0.9 points [-1.8, 3.6] in stage 36).
   - Outcome of the upset curriculum: at 100 iterations, training from scratch with it is level with training from
     scratch without it, -0.08 [-0.27, 0.12].
   - Reason: under the distance curricula, no condition learned the far target well (8-18% at the end), so these runs
     cannot show how pretraining and a working curriculum combine. The upset curriculum was judged only by the early
     gain, which the paper does not use to compare combinations.
   - Files: `s14s15.json`, `v13_success.json`, `v19_curriculum.json`, `eval_fixed.csv`, `study2_s14s15.py`,
     `study2_v13_success.py`, `study2_v19_curriculum.py`
6. **Correlations across backbones (stage 1).** Over nine backbones (eight pretrained, one untrained), we compared the
   final gain of Frozen adaptation in the hold and recovery tasks with the two parts of Proposition 1.
   - Outcome: the rank correlation is -0.58 [-0.78, -0.15] with the share of the value that no linear map of the frozen
     features can explain, and -0.14 to -0.18 with the part along weak directions, with intervals that include zero.
   - Reason: the intervals of the two parts overlap widely, so the correlations could not separate them.
   - Files: `rep_review.json`, `rep_review.csv`, `study2_rep_review.py`

Three further analyses repeat results of the paper.

- **Single disturbance (stage 3).** With only the dynamics varied per episode, in the hold and recovery tasks, the final
  gain of MAE-FullFT is +0.17 [-0.13, 0.48], against +0.07 [-0.26, 0.40] with fixed dynamics. MAE-Frozen loses in both,
  -0.52 and -0.62. The paper tests the disturbances together (stage 54). Files: `s2_s4_stats.json`, `budgets.csv`
- **Separate backbones for the actor and the critic (stage 32).** In the hold and recovery tasks with 5 seeds, the final
  gain of MAE-FullFT is +0.28 [0.23, 0.34] with the MAE backbone in the actor only, +0.12 [0.04, 0.19] in the critic
  only, and +0.30 [0.27, 0.33] in both. Files: `v9_dual.json`, `study2_v9_dual.py`
- **Contrastive auxiliary loss (stage 38).** An untrained backbone that keeps the CPC loss during RL gains nothing over
  training from scratch, -0.15 [-0.42, 0.12]. Files: `v14_v15.json`, `study2_v14_v15.py`

## 2. Results left out for length

The paper omits these results or gives only a short statement of them.

- **Distance ladder (stages 1 and 6).** Training from scratch reaches 75-99% of the targets 1-2 m away, 79-83% of those
  2-4 m away, and 0-1% of the far targets. Over the six settings, the rank correlation of the gain in reach rate with
  the reach rate of training from scratch is -0.89 for MAE-FullFT and -0.60 for ACP-FullFT. Files: `eval_fixed.csv`
- **MAE-FullFT for 1,800 iterations (stage 10).** Of eight far-target runs, the six that had not learned the task by 600
  iterations did not learn it later. The other two fell from 90% and 74% at 600 iterations to 12% and 32% at 1,800.
  Files: `eval_fixed.csv`
- **LoRA and LP-FT for 1,800 iterations (stage 13).** The MAE backbone trained three times longer in the far-target
  task, six runs for each method. With LoRA, the reach rate rises from 4% at 600 iterations to 26% at 1,800, carried by
  three runs that end at 22%, 57%, and 72%. LoRA can thus learn this task with a longer budget, which its result at 600
  iterations does not show. With LP-FT, the reach rate falls from 14% to 1%. Each rate comes from the policy at that
  iteration alone. Files: `s16.json`, `eval_fixed.csv`, `study2_s16.py`
- **Termination relative to the start distance (stage 12).** During training in the far-target task, an episode ended at
  4 m beyond its start distance from the target instead of at a fixed 8 m. The evaluation kept the original task. The
  reach rate is 1.4% for training from scratch, 7% for MAE-FullFT, 9% for ACP-FullFT, and 0.04% for MAE-LoRA, against
  0.8%, 42%, 27%, and 4% with the fixed limit. The change thus did not help training from scratch, and it removed most
  of the gain of pretraining. The remaining gains are unclear, +5 points [-17, 28] for MAE-FullFT and +8 points [-29,
  44] for ACP-FullFT. Files: `s14s15.json`, `eval_fixed.csv`, `study2_s14s15.py`
- **Smaller initial noise for BC (stage 7).** The action noise of the BC backbone started at a quarter of the error of
  the cloned policy instead of the full error. The final gain falls from -0.32 [-0.41, -0.24] to -0.50 [-0.58, -0.41]
  for BC-FullFT and from -0.15 [-0.30, -0.01] to -0.43 [-0.63, -0.24] for BC-reg, the form of Aux-SSL that keeps the
  behavior-cloning loss. A smaller noise thus does not repair the loss of the BC backbone. Files: `budgets.csv`,
  `bc_sigma.py`
- **Cruise speed of the collector.** Without learning, the scripted collector reaches the far target in 68-99% of the
  episodes at cruise speeds of 5-8 m/s. The flight data cover 0.5-5 m/s. Files: `expert_eval.csv`, `study2_expert_t3.py`
- **Effective dimension across widths (stages 1 and 14).** MAE-Frozen loses less when its features spread over more
  effective dimensions, with a rank correlation of 0.92 over 12 points (four widths, three seeds). Files:
  `m4_width_points.csv`, `m_mech.json`, `study2_width_features.py`
- **Scale of each weight matrix.** The standard deviation of the pretrained MAE weights is 0.8 to 1.7 times that of the
  default initialization in the encoder and 2.3 and 3.7 times in the two GRU matrices. Files: `w1_init_scale.json`,
  `w1_init_scale.py`
- **Constant learning rate (stages 4 and 50).** Of the eight distinct confirmatory comparisons, seven keep their sign.
  ACP-Aux-SSL against ACP-FullFT changes from +0.22 to -0.53. In the hold and recovery tasks, the shuffled MAE backbone
  is 1.22 times as fast as training from scratch, against 2.60 for MAE-FullFT, and its share of the extra speed falls
  from 0.44 to 0.14. Files: `budgets.csv`, `sec32/W6c.csv`, `sec32_analyze.py`
- **Orthogonal initialization of the GRU (stage 43).** It is 1.08 [1.04, 1.14] times as fast as the default
  initialization in the hold and recovery tasks and ends level with it over all nine settings, 0.00 [-0.07, 0.06], with
  10 seeds. Files: `sec32/W1.csv`, `sec32_analyze.py`
- **Variants of the confirmation (stage 2).** Every comparison that differs from zero keeps its direction in the
  fixed-state evaluation and in the training return, with 10 seeds and with the 7 new seeds. On the 7 new seeds, only
  the interval of the MAE backbone against the untrained backbone under Aux-SSL reaches zero. Files: `budgets.csv`,
  `eval_fixed.csv`, `study2_review_stats.py`
- **Shuffled weights on the quadruped (stages 40 and 53).** On flat ground with 10 seeds, the final gain is +0.56 [0.23,
  0.88] for ACP-FullFT and +0.31 [0.08, 0.55] with shuffled weights, a difference of 0.24 [-0.01, 0.50]. It is +0.11
  [-0.22, 0.45] for MAE-FullFT and +0.25 [0.06, 0.44] with shuffled weights. The paper studies the causes of the gain on
  the quadrotor only, and this single test cannot show them for the quadruped. Files: `budgets.csv`
- **Early gain with altered pretraining (stages 5, 8, and 17).** The early gain is the gain in the return after 100
  iterations in the hold and recovery tasks. As a share of the early gain with the original data, ACP-FullFT keeps 0.26
  with target-swapped data and 0.67 with shuffled weights. MAE-FullFT keeps 1.06 with target-swapped data, 1.09 with
  time-shuffled data, and 0.53 with shuffled weights. Files: `s10.json`, `eval_fixed.csv`, `position_tables.py`

Stages 15, 20, 22, 23, and 39 were stopped or discarded before analysis, as the pre-registration records.
