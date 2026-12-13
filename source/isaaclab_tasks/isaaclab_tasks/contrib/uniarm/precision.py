# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Station keeping and braking with an independently commanded empty arm."""

import math

import torch

from .motion import BoundedLift
from .pose_curriculum import PoseMotion, posture_push
from .posture import PostureCommand
from .rewards import StopDrift
from .rough import terrain_levels

HOLD, BRAKE, REACH, DRIVE, RECOVER = range(5)
GROUP_NAMES = ("hold", "brake", "reach", "drive", "recover")


class PrecisionMotion(PoseMotion):
    """Hold a pose or move all joints together, retaining policy control of lift."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reach_deg = getattr(env.cfg, "station_start_deg", self.reach_deg)
        # Interleave 35/20/20/15/10 percent across the terrain columns.
        slots = torch.arange(env.num_envs, device=env.device) * 7 % 20
        self.group = torch.bucketize(slots, slots.new_tensor([7, 11, 15, 18]), right=True)
        self.cycling = (self.group >= DRIVE)[:, None]
        self.steady = (slots < 5)[:, None]
        self.neutral = ((slots < 2) | (slots == 7))[:, None]

    def reset(self, env_ids=None):
        BoundedLift.reset(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        group = self.group[ids, None]
        # With the timer disabled, the command curriculum owns the arm limit.
        if self._env.cfg.ramp_steps:
            progress = min(
                1.0, (self._env.common_step_counter + self._env.cfg.ramp_offset_steps) / self._env.cfg.ramp_steps
            )
            self.reach_deg = 66.0 + progress * (math.degrees(2.0) - 66.0)
        random = torch.rand_like(group, dtype=torch.float32)
        limit = self._pose_limit(ids, random)
        start = torch.empty_like(self.start[ids]).uniform_(-1, 1) * limit
        start = torch.where((group == BRAKE) | self.neutral[ids], 0.0, start)
        start = torch.where(self.steady[ids], start, start * 0.5)
        target = torch.empty_like(start).uniform_(-1, 1) * limit
        # Train mirrored shoulder/elbow folds as well as independent joint targets.
        fold = (group == REACH) & (random > 0.65)
        direction = torch.where(target[:, :1] >= 0, 1.0, -1.0)
        bend = torch.empty_like(start[:, :2]).uniform_(0.85, 1.0)
        bend[:, 1] *= 0.65
        target[:, :2] = torch.where(fold, direction * limit * bend, target[:, :2])
        target[:, 2:] = torch.where(fold, target[:, 2:] * 0.25, target[:, 2:])
        target = torch.where(self.steady[ids] | self.neutral[ids], start, target)

        # A half cosine has peak speed pi * travel / (2 * duration).
        travel = (target - start).abs().amax(dim=1, keepdim=True)
        duration = torch.empty_like(limit).uniform_(2.0, 5.0)
        duration = torch.maximum(duration, math.pi * travel / (2 * math.radians(55.0)))
        delay = torch.empty_like(limit).uniform_(0.5, 2.0)
        delay = torch.where(group == BRAKE, 4.0, delay)
        self.start[ids] = start
        self.delta[ids] = 0.5 * (target - start)
        self.phase[ids] = -math.pi * delay / duration
        self.rate[ids] = math.pi * self._env.physics_dt / duration
        self._reset_pose(ids, start, torch.where(group == RECOVER, 0.085, 0.04))

    def _pose_limit(self, ids, random):
        if hasattr(self._env.cfg, "station_start_deg"):
            return torch.full_like(random, math.radians(self.reach_deg))
        return torch.where(random < 0.45, 66.0, self.reach_deg).deg2rad()

    def apply_actions(self):
        BoundedLift.apply_actions(self)
        self.phase.add_(self.rate)
        phase = self.phase.clamp_min(0.0)
        phase = torch.where(self.cycling, phase, phase.clamp_max(math.pi))
        target = self.start + self.delta * (1.0 - phase.cos())
        self._asset.set_joint_position_target_index(target=target, joint_ids=self.arm_ids)


def precision_levels(env, env_ids):
    """Use flat starts for precision practice and the rough curriculum for locomotion."""
    group = env.action_manager.get_term("lift").group[env_ids]
    terrain = env.scene.terrain
    terrain.terrain_types[env_ids] = torch.where(group < DRIVE, 0, terrain.terrain_types[env_ids])
    return terrain_levels(env, env_ids)


def recovery_push(env, env_ids, velocity_range):
    """Apply the existing velocity disturbances only to the recovery cohort."""
    group = env.action_manager.get_term("lift").group
    posture_push(env, env_ids[group[env_ids] == RECOVER], velocity_range)


class PrecisionCommand(PostureCommand):
    """Give braking episodes one straight approach, then hold zero until reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.outcomes = torch.zeros((env.num_envs, 2), device=self.device)
        self.drift_totals = torch.zeros(3, device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        group = self._env.action_manager.get_term("lift").group[env_ids]
        approach = (group == BRAKE) & (self.command_counter[env_ids] == 0)
        stop = (group <= REACH) & ~approach
        velocity = self.vel_command_b[env_ids]
        approach_speed, duration = self._brake_approach(velocity[:, 0])
        velocity[:, 0] = torch.where(approach, approach_speed, velocity[:, 0])
        velocity[:, 2] = torch.where(approach, 0.0, velocity[:, 2])
        self.vel_command_b[env_ids] = torch.where(stop[:, None], 0.0, velocity)
        self.is_standing_env[env_ids] = stop
        self.time_left[env_ids] = torch.where(approach, duration, self.time_left[env_ids])

    def _brake_approach(self, speed: torch.Tensor):
        return 0.2 + 0.5 * speed, 3.0

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        done = self._env.termination_manager
        failed = done.terminated[ids]
        full = done.get_term("time_out")[ids] & ~failed & ~done.get_term("map_edge")[ids]
        survived = full & (self._step_count[ids] >= self._env.max_episode_length - 1)
        self._record_outcomes(ids, torch.stack((survived | failed, survived), dim=1))
        return super().reset(env_ids)

    def _record_outcomes(self, ids, outcomes):
        self.outcomes[ids] += outcomes

    def _promotion_samples(self, valid):
        return valid

    def _update_metrics(self):
        drift = self._env.reward_manager.get_term_cfg("drift").func
        valid = self._promotion_samples(drift.stopped & (self._env.episode_length_buf > 0))
        self.drift_totals += torch.stack(
            (valid.sum(), (drift.distance * valid).sum(), ((drift.distance <= 0.05) & valid).sum())
        )
        super()._update_metrics()

    def _evaluate_window(self):
        super()._evaluate_window()
        samples, distance, near = self.drift_totals.tolist()
        self.last_window.update(stop_drift_m=distance / max(1, samples), within_5cm=near / max(1, samples))
        self.drift_totals.zero_()
        group = self._env.action_manager.get_term("lift").group
        totals = self.outcomes.new_zeros((len(GROUP_NAMES), 2))
        totals.index_add_(0, group, self.outcomes)
        self.outcomes.zero_()
        for name, (episodes, survived) in zip(GROUP_NAMES, totals.tolist(), strict=True):
            self.last_window[f"{name}_survival"] = survived / max(1, episodes)
            self.last_window[f"{name}_episodes"] = episodes


class PrecisionDrift(StopDrift):
    """Bound position cost smoothly and credit reductions relative to the same stop anchor."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.previous_cost = torch.zeros(env.num_envs, device=env.device)
        self.distance = torch.zeros_like(self.previous_cost)

    def __call__(self, env, allowance: float, scale: float, progress_gain: float):
        xy = env.scene["robot"].data.root_pos_w.torch[:, :2]
        stop = (env.command_manager.get_command("velocity") == 0).all(dim=1)
        continuing = stop & self.stopped
        self.anchor.copy_(torch.where(continuing[:, None], self.anchor, xy))
        self.stopped.copy_(stop)
        self.distance = (xy - self.anchor).norm(dim=1)
        excess = (self.distance - allowance).clamp_min(0.0)
        cost = self._cost(excess, scale)
        # Only successive samples from the same stop can earn progress.
        progress = continuing * (self.previous_cost - cost) / env.step_dt
        self.previous_cost.copy_(cost)
        return cost - progress_gain * progress

    def _cost(self, excess: torch.Tensor, scale: float) -> torch.Tensor:
        return excess / (excess + scale)


def stationary_speed(env, std: float) -> torch.Tensor:
    """Reward low horizontal speed specifically during zero drive and yaw commands."""
    stop = (env.command_manager.get_command("velocity") == 0).all(dim=1)
    velocity = env.scene["robot"].data.root_lin_vel_w.torch[:, :2]
    return stop * torch.exp(-velocity.square().sum(dim=1) / std**2)


def reach_stability(env, std: float) -> torch.Tensor:
    """Reward quiet roll and pitch through a reach and its first second of settling."""
    arm = env.action_manager.get_term("lift")
    phase = arm.phase[:, 0]
    active = (phase > 0) & (phase < math.pi + arm.rate[:, 0] / env.physics_dt)
    moving = arm.delta.abs().amax(dim=1) > 0
    gyro = env.scene["robot"].data.root_ang_vel_b.torch[:, :2]
    return (active & moving) * torch.exp(-gyro.square().sum(dim=1) / std**2)
