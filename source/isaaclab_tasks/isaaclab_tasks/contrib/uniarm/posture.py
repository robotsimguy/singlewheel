# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Wheel-only balance with policy-controlled lift and independent arm motion."""

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from .config import BaselineRewards
from .moving import MovingArmEnvCfg, ReachCommand
from .rough import RoughScene


@configclass
class PostureScene(RoughScene):
    # The fingers are part of the palm rigid body. Terrain is the only external
    # collider in this task, and the robot has self-collisions disabled.
    body_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(mast|fork|carriage|upper|lower|palm)", update_period=0.002, history_length=5
    )


class PostureCommand(ReachCommand):
    """Report lift position across the full cohort without controlling its height."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.lift_index = self.robot.joint_names.index("lift")
        self.lift_totals = torch.zeros(2, device=self.device)

    def _update_metrics(self):
        height = self.robot.data.joint_pos.torch[:, self.lift_index]
        live = self._env.episode_length_buf > 0
        self.lift_totals += torch.stack(((height * live).sum(), live.sum()))
        super()._update_metrics()

    def _evaluate_window(self):
        super()._evaluate_window()
        height, count = self.lift_totals.tolist()
        self.last_window["lift_m"] = height / max(1, count)
        self.lift_totals.zero_()


@configclass
class PostureEnvCfg(MovingArmEnvCfg):
    """Train balance without a preferred mast orientation or height."""

    scene: PostureScene = PostureScene(num_envs=4096, env_spacing=4.0)
    initial_reach_deg: float = 66.0
    adaptive_reach: bool = False

    def __post_init__(self):
        super().__post_init__()
        # Inherit the full joint travel from MovingArmEnvCfg. Only steering
        # incurs a soft penalty near its end stops.
        self.rewards.limits.params["asset_cfg"] = SceneEntityCfg("robot", joint_names=["steer"])
        self.commands.velocity.class_type = PostureCommand
        self.scene.body_contact.history_length = self.decimation
        self.scene.body_contact.update_period = self.sim.dt
        # No static tilt target, tilt recovery bonus or lean-dependent tracking gates.
        baseline = BaselineRewards()
        self.rewards.tilt = None
        self.rewards.recovery = None
        self.rewards.drive = baseline.drive
        self.rewards.turn = baseline.turn
        self.rewards.smooth = baseline.smooth
        self.rewards.drift.params["relax_on_tilt"] = False
        self.rewards.effort.params["relax_on_tilt"] = False
        # Terminations incur the existing one-time fall cost, including the first
        # non-wheel contact. A tilted mast alone no longer ends an episode.
        self.terminations.fall = None
        self.terminations.body_contact = TerminationTermCfg(
            func=mdp.illegal_contact, params={"sensor_cfg": SceneEntityCfg("body_contact"), "threshold": 0.1}
        )
