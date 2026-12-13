# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Balance under smooth, independently controlled arm motion."""

import math
from pathlib import Path

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

from .config import Observations
from .motion import BoundedLift
from .rough import Curriculum, SpeedCommand, UniArmRoughEnvCfg, terrain_levels

ARM = ["shoulder", "elbow", "wrist"]


class ReachCommand(SpeedCommand):
    """Adjust the next reach targets using the same 30-second windows as speed tracking."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ramp_windows = 0
        self.motion_totals = torch.zeros(4, device=self.device)
        if env.cfg.ramp_rough_starts:
            self.original_types = env.scene.terrain.terrain_types.clone()
            self.cohort = torch.arange(env.num_envs, device=self.device) % 5

    @property
    def rough_stage(self):
        # Restore one fifth of each non-flat column every two windows.
        return min(5, 1 + self.ramp_windows // 2)

    def reset(self, env_ids=None):
        """Count success only for full episodes that tracked both velocity commands."""
        ids = slice(None) if env_ids is None else env_ids
        done = self._env.termination_manager
        steps = self._step_count[ids]
        # The initial reset precedes the first measurement. Randomized initial
        # episode lengths can also yield a timeout without a full rollout.
        complete = done.get_term("time_out")[ids] & ~done.terminated[ids] & ~done.get_term("map_edge")[ids]
        success = (
            complete
            & (steps >= self._env.max_episode_length - 1)
            & (self._error_xy_sum[ids] < steps * self.cfg.vel_xy_success_threshold)
            & (self._error_yaw_sum[ids] < steps * self.cfg.vel_yaw_success_threshold)
        )
        extras = super().reset(env_ids)
        log = self._env.extras["log"]
        extras["tracking_only"] = log["Metrics/success_rate"]
        log["Metrics/success_rate"] = success.float().mean()
        return extras

    def _update_metrics(self):
        # Measure horizontal motion in the reward's yaw frame. Command metrics
        # run after environment resets, so omit the newly spawned robots.
        data = self.robot.data
        velocity = quat_apply_inverse(yaw_quat(data.root_quat_w.torch), data.root_lin_vel_w.torch)
        error = (self.command[:, :2] - velocity[:, :2]).norm(dim=1)
        valid = self._env.episode_length_buf > 0
        self._record_motion(error, valid)
        super()._update_metrics()

    def _record_motion(self, error: torch.Tensor, valid: torch.Tensor):
        """Accumulate yaw-frame tracking metrics before the speed window closes."""
        stop = (self.command == 0).all(dim=1)
        resting, moving = valid & stop, valid & ~stop
        self.motion_totals += torch.stack(
            (resting.sum(), (resting * error).sum(), moving.sum(), (moving * error).sum())
        )

    def _evaluate_window(self):
        _, episodes, _, fast_samples, _ = self.totals.tolist()
        enough_fast = fast_samples >= 0.05 * self.steps * self.num_envs
        super()._evaluate_window()
        stops, stop_speed, moves, move_error = self.motion_totals.tolist()
        self.last_window.update(stop_speed=stop_speed / max(1, stops), moving_error=move_error / max(1, moves))
        self.motion_totals.zero_()
        if not self._env.cfg.adaptive_reach:
            return
        if self._env.cfg.ramp_rough_starts and self.ramp_windows < 9:
            # The ninth window lets all active episodes reset onto the original mix.
            # Only subsequent full windows may change the arm range.
            self.ramp_windows += 1
            return
        lift = self._env.action_manager.get_term("lift")
        failure = self.last_window["failure_rate"]
        error = self.last_window["tracking_error"]
        fast = self.last_window["fast_error"]
        # Require a full cohort of outcomes. Boundary exits do not count as successes.
        if episodes < self.num_envs:
            return
        if failure <= 0.25 and error <= 0.30 and enough_fast and fast <= 0.40:
            lift.reach_deg = min(math.degrees(1.65), lift.reach_deg + 2.0)
        elif failure >= 0.40 or error >= 0.40 or (enough_fast and fast >= 0.55):
            lift.reach_deg = max(1.0, lift.reach_deg - 1.0)


def reach_limit(env, env_ids):
    return env.action_manager.get_term("lift").reach_deg


def moving_terrain_levels(env, env_ids):
    """Change spawn columns only at reset, preserving the normal per-robot level curriculum."""
    command = env.command_manager.get_term("velocity")
    if not env.cfg.ramp_rough_starts or command.ramp_windows >= 9:
        return terrain_levels(env, env_ids)
    terrain = env.scene.terrain
    # Column zero is the flat tile in RoughScene. A flat episode must not
    # promote a robot to harder steps on its first rough start.
    types = torch.where(command.cohort[env_ids] < command.rough_stage, command.original_types[env_ids], 0)
    changed = terrain.terrain_types[env_ids] != types
    terrain.terrain_types[env_ids] = types
    terrain_levels(env, env_ids)
    levels = torch.where(changed, 0, terrain.terrain_levels[env_ids])
    terrain.terrain_levels[env_ids] = levels
    terrain.env_origins[env_ids] = terrain.terrain_origins[levels, types]
    return terrain.terrain_levels.float().mean()


def rough_start_fraction(env, env_ids):
    return (env.scene.terrain.terrain_types != 0).float().mean()


@configclass
class MovingCurriculum(Curriculum):
    levels = CurriculumTermCfg(func=moving_terrain_levels)
    arm_limit_deg = CurriculumTermCfg(func=reach_limit)
    rough_start_fraction = CurriculumTermCfg(func=rough_start_fraction)


class LiftAndReach(BoundedLift):
    """Move from neutral toward a random pose and back over 6 to 12 seconds."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.arm_ids = [self._asset.joint_names.index(name) for name in ARM]
        self.reach_deg = env.cfg.initial_reach_deg
        self.pose = torch.zeros((env.num_envs, 3), device=env.device)
        self.rate = torch.zeros_like(self.pose[:, :1])
        self.phase = torch.zeros_like(self.rate)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        limit = math.radians(self.reach_deg)
        self.pose[ids] = torch.empty_like(self.pose[ids]).uniform_(-limit, limit)
        self.rate[ids] = 2 * torch.pi * self._env.physics_dt / torch.empty_like(self.rate[ids]).uniform_(6, 12)
        self.phase[ids] = 0

    def apply_actions(self):
        super().apply_actions()
        self.phase.add_(self.rate)
        target = self.pose * (0.5 - 0.5 * self.phase.cos())
        self._asset.set_joint_position_target_index(target=target, joint_ids=self.arm_ids)


@configclass
class MovingPolicy(Observations.Policy):
    arm_angles = ObservationTermCfg(
        func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM, preserve_order=True)}
    )
    arm_rates = ObservationTermCfg(
        func=mdp.joint_vel_rel,
        scale=0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ARM, preserve_order=True)},
    )


@configclass
class MovingArmEnvCfg(UniArmRoughEnvCfg):
    initial_reach_deg: float = 2.0
    adaptive_reach: bool = True
    ramp_rough_starts: bool = False
    curriculum: MovingCurriculum = MovingCurriculum()

    def __post_init__(self):
        super().__post_init__()
        robot = self.scene.robot
        robot.spawn.usd_path = str(Path(robot.spawn.usd_path).with_name("uniarm_moving.usdc"))
        robot.init_state.joint_pos.update(dict.fromkeys(ARM, 0.0))
        robot.actuators["arm"] = ImplicitActuatorCfg(
            joint_names_expr=ARM, stiffness=250.0, damping=10.0, joint_effort_limit=5.5, joint_velocity_limit=50.0
        )
        self.actions.lift.class_type = LiftAndReach
        self.commands.velocity.class_type = ReachCommand
        self.observations.policy = MovingPolicy()
        self.observations.policy.velocity.params = {
            "asset_cfg": SceneEntityCfg("robot", joint_names=["lift", "steer", "roll"], preserve_order=True)
        }
        self.commands.velocity.ranges.lin_vel_x = (0.0, 1.0)
