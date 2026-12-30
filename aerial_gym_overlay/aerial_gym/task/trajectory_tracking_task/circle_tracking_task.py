"""CircleTrackingTask: trajectory tracking of a moving target.

The target moves on a horizontal circle centered on the vehicle's start position:
    target(t) = p0 + R [cos(phi + w t), sin(phi + w t), 0],   w = v / R,   t = k dt
with p0 the vehicle position at the episode reset, R = task_config.circle_radius (1.5 m), v = task_config.circle_speed
(1.0 m/s, counter-clockwise seen from above), phi ~ U(0, 2 pi) per episode, k the number of control steps since the
reset, and dt = task_config.control_dt (0.01 s, checked against the simulator). At the reset the target is therefore
p0 + R [cos phi, sin phi, 0], 1.5 m from the vehicle in a random horizontal direction.

Everything else is PositionSetpointTask: the 13 observation values (target - position, attitude quaternion, body-frame
linear and angular velocity), the reward of position_setpoint_task.compute_reward against the current target,
termination beyond 8 m, success within task_config.success_threshold, flight metrics, and the fixed episode length
task_config.episode_len_steps. The target velocity is not observed. The target is updated inside
compute_rewards_and_crashes, which PositionSetpointTask.step calls right after the simulator step, so the reward,
success, flight metrics, and the returned observation all use the target at the time of the new state; reset_idx sets
the new episode's target at k = 0 before the first observation is built.
"""
import math

import torch

from aerial_gym.task.position_setpoint_task.position_setpoint_task import PositionSetpointTask
from aerial_gym.utils.logging import CustomLogger

logger = CustomLogger("circle_tracking_task")

class CircleTrackingTask(PositionSetpointTask):
    def __init__(self, task_config, **kwargs):
        super().__init__(task_config, **kwargs)
        n, dev = self.sim_env.num_envs, self.device
        self.circle_radius = float(getattr(task_config, "circle_radius", 1.5))
        self.circle_speed = float(getattr(task_config, "circle_speed", 1.0))
        self.circle_omega = self.circle_speed / self.circle_radius
        self.control_dt = float(getattr(task_config, "control_dt", 0.01))
        try:  # control period of the simulator = physics dt x physics steps per control step
            sim_dt = float(self.sim_env.sim_config.sim.dt) * float(
                self.sim_env.cfg.env.num_physics_steps_per_env_step_mean)
        except AttributeError:
            sim_dt = None
        if sim_dt is not None and abs(sim_dt - self.control_dt) > 1e-9:
            logger.warning(f"control_dt {self.control_dt} differs from the simulator control period {sim_dt}")
        self.circle_center = torch.zeros(n, 3, device=dev)
        self.circle_phase = torch.zeros(n, device=dev)
        self._circle_resample(torch.arange(n, device=dev))
        logger.info(f"Circle tracking: radius {self.circle_radius} m, speed {self.circle_speed} m/s "
                    f"(omega {self.circle_omega:.4f} rad/s), dt {self.control_dt} s, "
                    f"episode {task_config.episode_len_steps} steps")

    def _circle_resample(self, env_ids):
        if len(env_ids) == 0:
            return
        self.circle_center[env_ids] = self.obs_dict["robot_position"][env_ids].clone()
        self.circle_phase[env_ids] = 2 * math.pi * torch.rand(len(env_ids), device=self.device)
        self._circle_update()

    def _circle_update(self):
        t = self.sim_env.sim_steps.float() * self.control_dt
        ang = self.circle_phase + self.circle_omega * t
        self.target_position[:, 0] = self.circle_center[:, 0] + self.circle_radius * torch.cos(ang)
        self.target_position[:, 1] = self.circle_center[:, 1] + self.circle_radius * torch.sin(ang)
        self.target_position[:, 2] = self.circle_center[:, 2]

    def reset(self):
        super().reset()
        self._circle_resample(torch.arange(self.sim_env.num_envs, device=self.device))
        return self.get_return_tuple()  # observations with the circle targets

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        if isinstance(env_ids, torch.Tensor) and len(env_ids) > 0:
            self._circle_resample(env_ids)

    def compute_rewards_and_crashes(self, obs_dict):
        self._circle_update()  # target at the time of the state just simulated
        return super().compute_rewards_and_crashes(obs_dict)
