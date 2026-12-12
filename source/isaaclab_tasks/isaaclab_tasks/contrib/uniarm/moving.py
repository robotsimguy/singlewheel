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

from .config import Observations
from .motion import BoundedLift
from .rough import Curriculum, SpeedCommand, UniArmRoughEnvCfg

ARM = ["shoulder", "elbow", "wrist"]


class ReachCommand(SpeedCommand):
    """Adjust the next reach targets using the same 30-second windows as speed tracking."""

    def _evaluate_window(self):
        _, episodes, _, fast_samples, _ = self.totals.tolist()
        enough_fast = fast_samples >= 0.05 * self.steps * self.num_envs
        super()._evaluate_window()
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


@configclass
class MovingCurriculum(Curriculum):
    arm_limit_deg = CurriculumTermCfg(func=reach_limit)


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
