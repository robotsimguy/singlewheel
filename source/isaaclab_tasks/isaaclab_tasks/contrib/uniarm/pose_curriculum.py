# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train UniArm balance across independently commanded arm poses."""

import math

import torch

from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

from .motion import BoundedLift
from .moving import ARM
from .posture import PostureCommand, PostureEnvCfg

GROUPS = ("original", "bent", "independent", "variable", "disturbed")
REACH_DEG = (66.0, 80.0, 100.0, math.degrees(2.0))


class PoseMotion(BoundedLift):
    """Keep the arm external to the policy and synchronize joint targets at reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.arm_ids = [self._asset.joint_names.index(name) for name in ARM]
        self.wide_probability = env.cfg.wide_arm_probability + env.cfg.extra_shoulder_probability
        if not (0 <= env.cfg.wide_arm_probability <= self.wide_probability <= 1):
            raise ValueError("Arm sampling probabilities must be nonnegative and sum to at most one.")
        # Interleave cohorts across terrain columns. Each block of 20 has 4/6/5/3/2 robots.
        slots = (torch.arange(env.num_envs, device=self.device) * 7) % 20
        self.group = torch.bucketize(slots, slots.new_tensor([4, 10, 15, 18]), right=True)
        self.stage = REACH_DEG.index(env.cfg.initial_reach_deg)
        self.reach_deg = REACH_DEG[self.stage]
        self.start = torch.zeros((env.num_envs, 3), device=self.device)
        self.delta = torch.zeros_like(self.start)
        self.rate = torch.zeros_like(self.start)
        self.phase = torch.zeros_like(self.start)
        self.modulation = torch.zeros_like(self.start)
        self.difficulty = torch.ones(5, device=self.device)
        self.wide = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        self.previous_wide = torch.zeros_like(self.wide)
        self.wide_shoulder = torch.zeros_like(self.wide)
        self.previous_wide_shoulder = torch.zeros_like(self.wide)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        group = self.group[ids, None]
        original, bent, variable, disturbed = group == 0, group == 1, group == 3, group == 4
        level = self.difficulty[group]
        limit = torch.where(original, math.radians(66), math.radians(self.reach_deg))
        sample = torch.empty_like(self.start[ids]).uniform_(-1, 1)
        # Sample actual bent joint states. Keep some full-range examples even when starts get easier.
        scale = torch.where(torch.rand_like(level) < 0.2, 1.0, level)
        start = torch.where(bent, sample * limit * scale, 0.0)
        target = torch.empty_like(start).uniform_(-1, 1)
        # Bias challenging motions toward the outer part of the range, in either direction.
        target = torch.where(variable, target.sign() * (0.55 + 0.45 * target.abs()), target) * limit
        cfg = self._env.cfg
        if self.wide_probability > 0.0:
            draw = torch.rand_like(level)
            # Separate interval for extra shoulder targets preserves elbow and wrist sampling.
            wide = (~original) & (draw < self.wide_probability)
            joint = torch.randint(len(ARM), (target.shape[0], 1), device=self.device)
            shoulder = ARM.index("shoulder")
            if cfg.extra_shoulder_probability > 0.0:
                joint = torch.where(draw >= cfg.wide_arm_probability, shoulder, joint)
            wide_angle = torch.empty_like(level).uniform_(math.radians(80), math.radians(100))
            sign = torch.where(torch.rand_like(level) < 0.5, -1.0, 1.0)
            # Limit the two other joints when exploring a deep bend to reduce ground contact.
            wide_target = target.clamp(-math.radians(25), math.radians(25)).scatter_(1, joint, sign * wide_angle)
            target = torch.where(wide, wide_target, target)
            self.previous_wide[ids] = self.wide[ids]
            self.wide[ids] = wide.squeeze(1)
            self.previous_wide_shoulder[ids] = self.wide_shoulder[ids]
            self.wide_shoulder[ids] = (wide & (joint == shoulder)).squeeze(1)
        self.start[ids] = start
        self.delta[ids] = 0.5 * (target - start)
        period = torch.empty_like(start).uniform_(6, 12)
        period = torch.where(original, period[:, :1], period)
        period = torch.where(variable, period * (1.0 - 0.3 * level), period)
        self.rate[ids] = (2 * math.pi * self._env.physics_dt) / period
        self.phase[ids] = 0.0
        self.modulation[ids] = torch.where(variable, torch.rand_like(start) * 0.65 * level, 0.0)
        self._reset_pose(ids, start, torch.where(disturbed, 0.04 + 0.045 * level, 0.04))

    def _reset_pose(self, ids, start, jitter_scale):
        """Initialize the arm and counterlean the mast about the wheel axle."""
        self._asset.write_joint_position_to_sim_index(position=start, joint_ids=self.arm_ids, env_ids=ids)
        self._asset.set_joint_position_target_index(target=start, joint_ids=self.arm_ids, env_ids=ids)

        # Approximate sagittal first moments about the axle from single.urdf at the default lift.
        # Counterlean only at reset so bent poses can begin close to static balance.
        angles = start.cumsum(dim=1)
        moments = start.new_tensor([0.1902, 0.1254, 0.0159])
        pitch = -torch.atan2((angles.sin() * moments).sum(1), 0.561 + (angles.cos() * moments).sum(1))
        jitter = torch.empty_like(start[:, :2]).uniform_(-1, 1) * jitter_scale
        roll = jitter[:, 0]
        pitch += jitter[:, 1]
        data = self._asset.data
        pose = data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self._env.scene.env_origins[ids]
        # The axle is 100 mm below the root. Preserve wheel clearance when starting tilted.
        pose[:, 2] -= 0.1 * (1.0 - roll.cos() * pitch.cos())
        pose[:, 3:] = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
        self._asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self._asset.write_root_velocity_to_sim_index(root_velocity=data.default_root_vel.torch[ids], env_ids=ids)

    def apply_actions(self):
        super().apply_actions()
        self.phase.add_(self.rate)
        phase = self.phase + self.modulation * self.phase.sin()
        target = self.start + self.delta * (1.0 - phase.cos())
        self._asset.set_joint_position_target_index(target=target, joint_ids=self.arm_ids)


def posture_push(env, env_ids, velocity_range):
    """Retain the usual perturbations and apply stronger pushes to the recovery group."""
    robot = env.scene["robot"]
    motion = env.action_manager.get_term("lift")
    velocity = robot.data.root_vel_w.torch[env_ids].clone()
    extra = (motion.group[env_ids] == 4) * motion.difficulty[4] * 0.5
    for axis, key in enumerate(("x", "y")):
        velocity[:, axis] += torch.empty_like(extra).uniform_(*velocity_range[key]) * (1.0 + extra)
    robot.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


class PoseCommand(PostureCommand):
    """Gate progression on full-episode survival and tracking in each posture group."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.outcomes = torch.zeros((env.num_envs, 4), device=self.device)
        self.wide_outcomes = torch.zeros_like(self.outcomes)
        self.shoulder_outcomes = torch.zeros_like(self.outcomes)
        self.passes = 0
        self.warmup = True

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        done = self._env.termination_manager
        failed = done.terminated[ids]
        steps = self._step_count[ids]
        full = done.get_term("time_out")[ids] & ~done.get_term("map_edge")[ids]
        survived = full & ~failed & (steps >= self._env.max_episode_length - 1)
        valid = survived | failed
        outcome = torch.stack((valid, survived, self._error_xy_sum[ids] * valid, steps * valid), dim=1)
        motion = self._env.action_manager.get_term("lift")
        if motion.wide_probability > 0.0:
            # The action manager has already assigned the next episode's target.
            wide = motion.previous_wide[ids, None]
            self.wide_outcomes[ids] += outcome * wide
            self.shoulder_outcomes[ids] += outcome * motion.previous_wide_shoulder[ids, None]
            outcome *= ~wide
        self.outcomes[ids] += outcome
        return super().reset(env_ids)

    def _evaluate_window(self):
        super()._evaluate_window()
        motion = self._env.action_manager.get_term("lift")
        totals = self.outcomes.new_zeros((len(GROUPS), 4))
        totals.index_add_(0, motion.group, self.outcomes)
        self.outcomes.zero_()
        if motion.wide_probability > 0.0:
            for name, outcomes in (("wide", self.wide_outcomes), ("wide_shoulder", self.shoulder_outcomes)):
                episodes, survivors, error, steps = outcomes.sum(0).tolist()
                self.last_window[f"{name}_episodes"] = episodes
                self.last_window[f"{name}_survival"] = survivors / max(1, episodes)
                self.last_window[f"{name}_error"] = error / max(1, steps)
                outcomes.zero_()
        passed = not self.warmup
        self.warmup = False
        for i, (episodes, survivors, error, steps) in enumerate(totals.tolist()):
            survival = survivors / max(1, episodes)
            tracking = error / max(1, steps)
            self.last_window[f"{GROUPS[i]}_survival"] = survival
            self.last_window[f"{GROUPS[i]}_error"] = tracking
            if episodes < 100 or steps == 0:
                passed = False
                continue
            if i in (1, 3, 4):
                # Adjust start offsets, motion speeds and pushes near the learnable range.
                change = -0.1 if survival < 0.55 else 0.1 if survival >= 0.75 else 0.0
                motion.difficulty[i].add_(change).clamp_(0.4, 1.0)
            passed &= survival >= (0.90 if motion.stage == 3 else 0.85) and tracking <= 0.30
        self.passes = self.passes + 1 if passed else 0
        if self.passes >= 2 and motion.stage < len(REACH_DEG) - 1:
            motion.stage += 1
            motion.reach_deg = REACH_DEG[motion.stage]
            self.passes = 0
            self.warmup = True
        self.last_window["stage"] = motion.stage + 1
        self.last_window["goal_met"] = float(motion.stage == 3 and self.passes >= 2)


@configclass
class PoseCurriculumEnvCfg(PostureEnvCfg):
    """Five posture groups with a shared wheel, steering and lift policy."""

    wide_arm_probability: float = 0.0
    """Chance of a single 80–100 degree arm target in the four varied motion groups."""

    extra_shoulder_probability: float = 0.0
    """Additional probability of an 80–100 degree shoulder target in those groups."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.lift.class_type = PoseMotion
        self.events.pose = None
        self.events.push.func = posture_push
        self.commands.velocity.class_type = PoseCommand
        # Keep the same rough features and heights with fewer triangles per contact pair.
        self.scene.terrain.terrain_generator.horizontal_scale = 0.05
