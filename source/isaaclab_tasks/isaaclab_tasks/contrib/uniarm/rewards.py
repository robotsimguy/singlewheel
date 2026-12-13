# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Balance, motion tracking and wheel contact rewards for UniArm."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import quat_apply

from isaaclab_tasks.core.velocity.mdp.rewards import track_ang_vel_z_world_exp, track_lin_vel_xy_yaw_frame_exp

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def fall_event(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Cancel the reward manager's timestep multiplier for a one-time fall cost."""
    return mdp.is_terminated(env) / env.step_dt


def recovery_priority(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Smoothly shift priority from tracking to recovery between 3 and 25 degrees of combined tilt."""
    vertical = -env.scene["robot"].data.projected_gravity_b.torch[:, 2]
    start, end = math.cos(math.radians(3)), math.cos(math.radians(25))
    x = ((start - vertical) / (start - end)).clamp(0.0, 1.0)
    return x.square() * (3 - 2 * x)


def adaptive_tilt(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Allow the small inward lean associated with a commanded steady turn."""
    command = env.command_manager.get_command("velocity")
    lateral_accel = command[:, 0] * command[:, 2]
    lean = lateral_accel / torch.sqrt(9.81**2 + lateral_accel.square())
    gravity = env.scene["robot"].data.projected_gravity_b.torch
    error = gravity[:, 0].square() + (gravity[:, 1] - lean).square()
    return error * (1.0 + recovery_priority(env))


def adaptive_drive(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    return (1.0 - recovery_priority(env)) * track_lin_vel_xy_yaw_frame_exp(env, std, "velocity")


def adaptive_turn(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    return (1.0 - recovery_priority(env)) * track_ang_vel_z_world_exp(env, "velocity", std)


def adaptive_smoothness(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (1.0 - 0.8 * recovery_priority(env)) * mdp.action_rate_l2(env)


class StopDrift(ManagerTermBase):
    """Anchor each stop to its own location and allow 5 cm of corrective motion."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.anchor = torch.zeros((env.num_envs, 2), device=env.device)
        self.stopped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.stopped[env_ids] = False

    def __call__(self, env: ManagerBasedRLEnv, relax_on_tilt: bool = True) -> torch.Tensor:
        xy = env.scene["robot"].data.root_pos_w.torch[:, :2]
        stop = (env.command_manager.get_command("velocity") == 0).all(dim=1)
        self.anchor.copy_(torch.where((stop & ~self.stopped)[:, None], xy, self.anchor))
        self.stopped.copy_(stop)
        distance = torch.linalg.vector_norm(xy - self.anchor, dim=1)
        cost = stop * ((distance - 0.05) / 0.25).clamp(0.0, 1.0).square()
        return cost * (1.0 - recovery_priority(env)) if relax_on_tilt else cost


def limit_margin(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize the last 5% at either end of steering and lift travel, independent of units."""
    data = env.scene[asset_cfg.name].data
    lower, upper = data.joint_pos_limits.torch[:, asset_cfg.joint_ids].unbind(-1)
    fraction = (data.joint_pos.torch[:, asset_cfg.joint_ids] - lower) / (upper - lower)
    return ((fraction - 0.5).abs() - 0.45).clamp(0.0, 0.05).square().sum(dim=1) / 0.05**2


def motor_effort(env: ManagerBasedRLEnv, ramp_steps: int, relax_on_tilt: bool = True) -> torch.Tensor:
    """Ramp in normalized effort over training steps, relaxing it during recovery."""
    robot = env.scene["robot"]
    effort = robot.actuators.applied_effort.torch / robot.data.joint_effort_limits.torch.clamp_min(1e-6)
    scale = min(env.common_step_counter / ramp_steps, 1.0)
    cost = scale * effort.square().mean(dim=1)
    return cost * (1.0 - recovery_priority(env)) if relax_on_tilt else cost


class TiltRecovery(ManagerTermBase):
    """Reward decreases in squared tilt and charge equally for worsening it, including before falls."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.previous = torch.full((env.num_envs,), -1.0, device=env.device)

    def reset(self, env_ids=None):
        self.previous[env_ids] = -1.0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        tilt = mdp.flat_orientation_l2(env)
        change = torch.where(self.previous >= 0, self.previous - tilt, 0.0)
        self.previous.copy_(tilt)
        return change / env.step_dt


def wheel_slip_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, radius: float, half_width: float, follow_surface: bool = False
) -> torch.Tensor:
    """Squared tangential speed at the estimated tire contact point.

    Gate the rolling calculation on measured normal force. Use link-origin velocity
    because the URDF wheel center of mass is offset from the axle midpoint.
    """
    data = env.scene[asset_cfg.name].data
    wheel = asset_cfg.body_ids[0]
    linear = data.body_link_lin_vel_w.torch[:, wheel]
    angular = data.body_link_ang_vel_w.torch[:, wheel]
    # The local Y axis stays aligned with the axle as the wheel spins.
    local_axis = torch.zeros_like(linear)
    local_axis[:, 1] = 1.0
    axle = quat_apply(data.body_link_quat_w.torch[:, wheel], local_axis)
    normal = env.scene.sensors["wheel_contact"].data.net_normal_forces_w.torch[:, 0]
    if follow_surface:
        # The resultant normal approximates the surface when the tire spans two steps.
        down = -torch.nn.functional.normalize(normal, dim=1)
    else:
        down = torch.zeros_like(linear)
        down[:, 2] = -1.0
    axial = (axle * down).sum(dim=1, keepdim=True)
    radial = torch.nn.functional.normalize(down - axial * axle, dim=1)
    # Blend across the middle of the tread within about half a degree of upright.
    offset = radius * radial + half_width * (axial / 0.01).clamp(-1.0, 1.0) * axle
    velocity = linear + torch.linalg.cross(angular, offset)
    tangent = velocity - (velocity * down).sum(dim=1, keepdim=True) * down
    return tangent.square().sum(dim=1) * (normal.norm(dim=1) > 0.5)
