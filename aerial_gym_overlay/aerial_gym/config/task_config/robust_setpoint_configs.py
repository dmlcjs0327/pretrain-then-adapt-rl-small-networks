"""Task configs of the robustness variants, used with RobustSetpointTask / RobustAggressiveSetpointTask
(task/robust_setpoint_task/robust_setpoint_task.py).

Each config is its base task config (T1 state_setpoint_x500_clean / ss_lmf2_clean, T2 recovery_x500 / recovery_lmf2,
T3 agg_x500 / agg_lmf2) with
  (a) the '<name>_dr' robot of dr_robot_configs.py (motor time constants x U(0.5, 1.5), same initial-state ranges as
      the base robot); the task class adds DRSetpointTask's hidden wind and thrust gain. T1 and T2 inherit from the
      `_dr_` task configs, so they are exactly ss_dr_* / recovery_dr_* plus (b) and (c).
  (b) observation noise std: position 0.02 m, quaternion 0.01 per component (then renormalized), linear velocity
      0.05 m/s, angular velocity 0.05 rad/s;
  (c) action latency of 2 control steps (20 ms at 100 Hz), buffer reset to the neutral action [0, 0, 0, 0]
      (hover thrust, level attitude, zero yaw rate) at every episode reset.
Observation layout, action meaning, reward, episode length, initial states, and success bookkeeping are those of the
base task.
"""
from aerial_gym.config.task_config.dr_setpoint_configs import (
    ss_dr_x500_config, ss_dr_lmf2_config, recovery_dr_x500_config, recovery_dr_lmf2_config)
from aerial_gym.config.task_config.state_setpoint_ssl_configs import agg_x500_config, agg_lmf2_config

class _RobustnessFields:
    obs_noise_std_pos = 0.02      # m, on obs[0:3] (target - position)
    obs_noise_std_quat = 0.01     # per quaternion component, obs[3:7], then renormalized
    obs_noise_std_linvel = 0.05   # m/s, obs[7:10] (body frame)
    obs_noise_std_angvel = 0.05   # rad/s, obs[10:13] (body frame)
    action_latency_steps = 2      # control steps (0.01 s each)
    latency_neutral_action = [0.0, 0.0, 0.0, 0.0]

# T1 regulation (base: state_setpoint_x500_clean / ss_lmf2_clean)
class ss_rob_x500_config(_RobustnessFields, ss_dr_x500_config):
    pass  # robot "x500_dr"

class ss_rob_lmf2_config(_RobustnessFields, ss_dr_lmf2_config):
    pass  # robot "lmf2_proprio_clean_dr"

# T2 recovery (base: recovery_x500 / recovery_lmf2)
class recovery_rob_x500_config(_RobustnessFields, recovery_dr_x500_config):
    pass  # robot "x500_recovery_dr"

class recovery_rob_lmf2_config(_RobustnessFields, recovery_dr_lmf2_config):
    pass  # robot "lmf2_proprio_clean_recovery_dr"

# T3 aggressive setpoint (base: agg_x500 / agg_lmf2)
class agg_rob_x500_config(_RobustnessFields, agg_x500_config):
    robot_name = "x500_dr"

class agg_rob_lmf2_config(_RobustnessFields, agg_lmf2_config):
    robot_name = "lmf2_proprio_clean_dr"
