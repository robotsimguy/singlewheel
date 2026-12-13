# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Experiment F. Match the mast drift observation to the reward and stage follow-up changes."""

import torch

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .motion import MastOdometry
from .payload import PayloadCommand, PayloadEnvCfg, PayloadMotion
from .precision import DRIVE
from .station_keeping import StationKeepingEnv


class MastEnv(StationKeepingEnv):
    """Count only steps since the fork, preserving progress across later restarts."""

    _prior_steps = 0

    @property
    def experiment_steps(self):
        return self.common_step_counter + self._prior_steps

    def checkpoint(self):
        state = super().checkpoint()
        state["mast_steps"] = torch.tensor(self.experiment_steps)
        return state

    def restore(self, saved):
        super().restore(saved)
        self._prior_steps = (saved["mast_steps"].item() if "mast_steps" in saved else 0) - self.common_step_counter


def lift_excess(env):
    """Penalize redundant raw lift commands without changing the actuator or its limits."""
    cfg = env.cfg
    progress = (env.experiment_steps - cfg.lift_start) / cfg.lift_ramp
    excess = (env.action_manager.action[:, 2].abs() - 2.2).clamp_min(0.0)
    return max(0.0, min(progress, 1.0)) * excess


class MastMotion(PayloadMotion):
    """Shift 60/25/15 to 80/15/5 at episode boundaries, then widen with earned promotions."""

    def _pose_limit(self, ids, random):
        if self._env.experiment_steps >= self._env.cfg.mix_start:
            # Return one 5% block to challenges per five degrees of demonstrated progress.
            level = min(4, max(0, int((self.reach_deg - self._env.cfg.station_start_deg) / 5.0)))
            slot = self.slot[ids]
            self.tier[ids] = (slot >= 16 - level).long() + (slot >= 19 - level // 2).long()
            self.core[ids] = self.tier[ids] == 0
        return super()._pose_limit(ids, random)


class MastCommand(PayloadCommand):
    """Practice straight reversing and separate longitudinal tracking from lateral motion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reverse_totals = torch.zeros(5, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self._env.experiment_steps < self._env.cfg.reverse_start:
            return
        drive = self._env.action_manager.get_term("lift").group[env_ids] == DRIVE
        x = self.vel_command_b[env_ids, 0]
        practice = drive & (torch.rand_like(x) < 0.25)
        self.vel_command_b[env_ids, 0] = torch.where(practice, torch.empty_like(x).uniform_(-0.5, -0.1), x)
        self.vel_command_b[env_ids, 2] = torch.where(practice, 0.0, self.vel_command_b[env_ids, 2])

    def _record_motion(self, error, valid):
        super()._record_motion(error, valid)
        data = self.robot.data
        v = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch)
        x = self.command[:, 0]
        driving = self._env.action_manager.get_term("lift").group == DRIVE
        mask = self._promotion_samples(valid & driving & (x < 0))
        self.reverse_totals += torch.stack(
            (
                mask.sum(),
                (mask * x).sum(),
                (mask * v[:, 0]).sum(),
                (mask * (x - v[:, 0]).abs()).sum(),
                (mask * v[:, 1].abs()).sum(),
            )
        )

    def _evaluate_window(self):
        super()._evaluate_window()
        count, target, actual, error_x, error_y = self.reverse_totals.tolist()
        self.reverse_totals.zero_()
        n = max(1, count)
        self.last_window.update(
            reverse_target=target / n,
            reverse_actual=actual / n,
            reverse_mae_x=error_x / n,
            reverse_mae_y=error_y / n,
            reverse_samples=count,
            mast_steps=self._env.experiment_steps,
        )


@configclass
class MastEnvCfg(PayloadEnvCfg):
    """Stage changes in policy steps, with 32 steps per PPO iteration."""

    lift_start: int = 500 * 32
    lift_ramp: int = 500 * 32
    reverse_start: int = 1000 * 32
    mix_start: int = 1500 * 32

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.stop_displacement.func = MastOdometry
        self.actions.lift.class_type = MastMotion
        self.commands.velocity.class_type = MastCommand
        self.rewards.lift_excess = RewardTermCfg(func=lift_excess, weight=-0.004)
