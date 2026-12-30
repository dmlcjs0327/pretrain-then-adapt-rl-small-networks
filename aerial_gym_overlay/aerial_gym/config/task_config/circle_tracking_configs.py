"""Task configs of the circle tracking tasks, used with CircleTrackingTask
(task/trajectory_tracking_task/circle_tracking_task.py).

Target: horizontal circle of radius 1.5 m centered on the vehicle's start position, 1.0 m/s counter-clockwise
(omega = 0.667 rad/s), random start phase, so the target starts 1.5 m from the vehicle. Episode 600 control steps
(0.01 s each). Robots and initial-state ranges are those of T1 (x500, lmf2_proprio_clean). Reward, observation layout
(13 values), termination, and success are those of PositionSetpointTask; the target velocity is not observed.
"""
from aerial_gym.config.task_config.state_setpoint_ssl_configs import _StateSetpointBaseCfg

class _CircleTrackingBaseCfg(_StateSetpointBaseCfg):
    episode_len_steps = 600
    circle_radius = 1.5      # m
    circle_speed = 1.0       # m/s along the circle
    control_dt = 0.01        # s per control step (sim dt 0.01 s, one physics step per control step)

class traj_circle_x500_config(_CircleTrackingBaseCfg):
    robot_name = "x500"

class traj_circle_lmf2_config(_CircleTrackingBaseCfg):
    robot_name = "lmf2_proprio_clean"
