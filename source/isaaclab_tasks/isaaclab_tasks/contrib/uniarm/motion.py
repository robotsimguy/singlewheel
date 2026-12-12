# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UniArm lift drive and proprioceptive feedback."""

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ManagerTermBase, ObservationTermCfg


class BoundedLift(JointPositionAction):
    """Limit the target lead at each physics step since MJWarp ignores joint velocity limits."""

    is_graphable = False

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.overspeed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.overspeed[env_ids] = False

    def check_speed(self):
        data = self._asset.data
        joint = self._joint_ids[0]
        self.overspeed.logical_or_(data.joint_vel.torch[:, joint].abs() > data.joint_vel_limits.torch[:, joint])
        return self.overspeed

    def apply_actions(self):
        self.check_speed()
        position = self._asset.data.joint_pos.torch[:, self._joint_ids]
        # Leave headroom for gravity and ground impacts at 2500 N/m and 350 Ns/m.
        target = position + (self.processed_actions - position).clamp(-0.018, 0.018)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)


def lift_overspeed(env) -> torch.Tensor:
    """Include the final substep as well as overspeeds latched between policy decisions."""
    return env.action_manager.get_term("lift").check_speed().clone()


class StopOdometry(ManagerTermBase):
    """Estimate planar drift in the mast frame during stop commands from encoders and gyro."""

    def __init__(self, cfg: ObservationTermCfg, env):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        self.roll = robot.joint_names.index("roll")
        self.steer = robot.joint_names.index("steer")
        self.xy = torch.zeros((env.num_envs, 2), device=env.device)
        self.stopped = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self.last_step = -1

    def reset(self, env_ids=None):
        self.xy[env_ids] = 0.0
        self.stopped[env_ids] = False

    def __call__(self, env) -> torch.Tensor:
        if self.last_step == env.common_step_counter:
            return self.xy
        self.last_step = env.common_step_counter
        data = env.scene["robot"].data
        stop = (env.command_manager.get_command("velocity") == 0).all(dim=1)
        steer = data.joint_pos.torch[:, self.steer]
        gyro = data.root_ang_vel_b.torch
        c, s = steer.cos(), steer.sin()
        # Include mast pitching about the axle in the absolute wheel spin rate.
        spin = data.joint_vel.torch[:, self.roll] + c * gyro[:, 1] - s * gyro[:, 0]
        distance = 0.055 * spin * env.step_dt
        yaw = gyro[:, 2] * env.step_dt
        x, y = self.xy.unbind(1)
        dx = yaw.cos() * x + yaw.sin() * y + distance * c
        dy = yaw.cos() * y - yaw.sin() * x + distance * s
        self.xy.copy_(torch.where((stop & self.stopped)[:, None], torch.stack((dx, dy), dim=1), 0.0))
        self.stopped.copy_(stop)
        return self.xy
