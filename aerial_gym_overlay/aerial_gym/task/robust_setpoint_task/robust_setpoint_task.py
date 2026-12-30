"""Robustness variants of the setpoint tasks: T1 regulation, T2 recovery, and T3 aggressive setpoint with
three additions on top of the base task.

  (a) dynamics variation   the hidden wind, thrust gain, and motor response of DRSetpointTask (dr_setpoint_task.py),
                           reused unchanged through inheritance (the class is a base of both task classes below, and the
                           robot configs are the '<name>_dr' robots of dr_robot_configs.py)
  (b) observation noise    zero-mean Gaussian noise added to the 13 observation values that the policy receives:
                           obs[0:3]   position relative to the target  std task_config.obs_noise_std_pos    (m)
                           obs[3:7]   attitude quaternion (x, y, z, w) std task_config.obs_noise_std_quat   per component,
                                                                       then renormalized to unit length
                           obs[7:10]  body-frame linear velocity       std task_config.obs_noise_std_linvel  (m/s)
                           obs[10:13] body-frame angular velocity      std task_config.obs_noise_std_angvel  (rad/s)
                           Rewards, terminations, success, and the flight metrics keep using the true state; only
                           build_observation_tensor (the policy input and infos["terminal_observation"]) is noisy. The
                           noise has its own random generator (seeded from torch.initial_seed(), i.e. the run seed), so it
                           does not shift the random draws of initial states, targets, or dynamics variation.
  (c) action latency       the action applied to the vehicle at control step t is the policy action of step
                           t - task_config.action_latency_steps, through a per-environment FIFO buffer that is filled with
                           task_config.latency_neutral_action at every episode reset (full reset and reset_idx). The
                           default neutral action is zeros: with lee_attitude_control the thrust command is
                           (a0 + 1) m g, so a = 0 is hover thrust, level attitude (roll = pitch = 0), and zero yaw rate,
                           the same value the base task uses to initialize its action tensors. The base task stores the
                           applied (delayed) action in self.actions, so the flight metrics action_rate and action_sat
                           describe the command executed by the vehicle.

Noise and latency are off unless the task config sets these fields (defaults 0), so the mixin changes nothing by itself.
Control period 0.01 s (sim dt 0.01 s, one physics step per control step), so 2 steps of latency = 20 ms.
"""
import torch

from aerial_gym.task.aggressive_setpoint_task.aggressive_setpoint_task import AggressiveSetpointTask
from aerial_gym.task.dr_setpoint_task.dr_setpoint_task import DRSetpointTask
from aerial_gym.utils.logging import CustomLogger

logger = CustomLogger("robust_setpoint_task")

_NOISE_SEED_OFFSET = 1013  # noise generator seed = torch.initial_seed() + offset

class RobustnessMixin:
    """Observation noise and action latency for the PositionSetpointTask family (put it first among the bases)."""

    def __init__(self, task_config, **kwargs):
        super().__init__(task_config, **kwargs)
        cfg = self.task_config
        n, dev = self.sim_env.num_envs, self.device
        a_dim = int(cfg.action_space_dim)

        # (b) observation noise
        p = float(getattr(cfg, "obs_noise_std_pos", 0.0))
        q = float(getattr(cfg, "obs_noise_std_quat", 0.0))
        v = float(getattr(cfg, "obs_noise_std_linvel", 0.0))
        w = float(getattr(cfg, "obs_noise_std_angvel", 0.0))
        self._rob_noise_scale = torch.tensor([p] * 3 + [q] * 4 + [v] * 3 + [w] * 3, dtype=torch.float32, device=dev)
        self._rob_noise_on = bool(max(p, q, v, w) > 0.0)
        self._rob_gen = torch.Generator(device=dev)
        self._rob_gen.manual_seed(int(torch.initial_seed()) + _NOISE_SEED_OFFSET)

        # (c) action latency
        self._rob_latency = int(getattr(cfg, "action_latency_steps", 0))
        neutral = getattr(cfg, "latency_neutral_action", None)
        if neutral is None:
            neutral = [0.0] * a_dim
        self._rob_neutral = torch.as_tensor(neutral, dtype=torch.float32, device=dev).reshape(a_dim)
        if self._rob_latency > 0:
            self._rob_buf = self._rob_neutral.repeat(n, self._rob_latency, 1)  # (num_envs, latency, action_dim)
        else:
            self._rob_buf = None

        logger.info(
            "Robustness additions: observation noise std pos {} m, quat {} (renormalized), linvel {} m/s, angvel {} "
            "rad/s; action latency {} steps, neutral action {}".format(p, q, v, w, self._rob_latency, neutral)
        )

    # ---- (c) action latency ---------------------------------------------------------------------------------------
    def _rob_reset_latency(self, env_ids=None):
        if getattr(self, "_rob_buf", None) is None:
            return
        if env_ids is None:
            self._rob_buf[:] = self._rob_neutral
        elif len(env_ids) > 0:
            self._rob_buf[env_ids] = self._rob_neutral

    def reset(self):
        out = super().reset()
        self._rob_reset_latency()
        return out

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        self._rob_reset_latency(env_ids)

    def step(self, actions):
        if getattr(self, "_rob_buf", None) is not None:
            applied = self._rob_buf[:, 0].clone()
            if self._rob_latency > 1:
                self._rob_buf[:, :-1] = self._rob_buf[:, 1:].clone()
            self._rob_buf[:, -1] = actions
            actions = applied
        return super().step(actions)

    # ---- (b) observation noise ------------------------------------------------------------------------------------
    def build_observation_tensor(self):
        obs = super().build_observation_tensor()
        if getattr(self, "_rob_noise_on", False):
            eps = torch.randn((obs.shape[0], 13), generator=self._rob_gen, device=obs.device)
            obs[:, 0:13] += eps * self._rob_noise_scale
            quat = obs[:, 3:7]
            obs[:, 3:7] = quat / torch.clamp(torch.norm(quat, dim=1, keepdim=True), min=1e-6)
        return obs

class RobustSetpointTask(RobustnessMixin, DRSetpointTask):
    """T1 / T2 robustness variant: PositionSetpointTask + dynamics variation + noise + latency.
    MRO: RobustSetpointTask -> RobustnessMixin -> DRSetpointTask -> PositionSetpointTask -> BaseTask."""

class RobustAggressiveSetpointTask(RobustnessMixin, DRSetpointTask, AggressiveSetpointTask):
    """T3 robustness variant: AggressiveSetpointTask + dynamics variation + noise + latency.
    MRO: RobustAggressiveSetpointTask -> RobustnessMixin -> DRSetpointTask -> AggressiveSetpointTask
         -> PositionSetpointTask -> BaseTask, so DRSetpointTask's hooks wrap the aggressive task unchanged."""
