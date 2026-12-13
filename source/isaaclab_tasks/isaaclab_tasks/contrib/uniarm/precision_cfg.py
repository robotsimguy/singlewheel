# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Precision and station-keeping tasks for empty-arm balance."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from . import precision, station_keeping
from .config import Rewards
from .pose_curriculum import PoseCurriculumEnvCfg

# The wheel target tops out at 50 rad/s * 0.055 m. Reverse starts in a narrower range.
STATION_SPEED_RANGE = (-0.5, 2.75)


@configclass
class PrecisionRewards(Rewards):
    """Add precision near zero speed while retaining broad velocity tracking."""

    stationary = RewardTermCfg(func=precision.stationary_speed, weight=2.0, params={"std": 0.08})
    reach_stability = RewardTermCfg(func=precision.reach_stability, weight=0.5, params={"std": 0.5})


@configclass
class PrecisionEnvCfg(PoseCurriculumEnvCfg):
    """Preserve the original 25 policy observations and wheel, steer, lift actions."""

    rewards: PrecisionRewards = PrecisionRewards()
    ramp_steps: int = 48000
    """Expand the arm envelope over 1,500 updates of 32 policy steps each."""
    ramp_offset_steps: int = 0
    """Completed policy steps when resuming an Experiment B checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.lift.class_type = precision.PrecisionMotion
        self.commands.velocity.class_type = precision.PrecisionCommand
        self.commands.velocity.rel_standing_envs = 0.0
        self.curriculum.levels.func = precision.precision_levels
        self.events.push.func = precision.recovery_push
        self.rewards.fall.weight = -4.0
        self.rewards.drive.weight = 2.0
        self.rewards.drift = RewardTermCfg(
            func=precision.PrecisionDrift,
            weight=-2.0,
            params={"allowance": 0.025, "scale": 0.20, "progress_gain": 0.25},
        )


@configclass
class StationKeepingEnvCfg(PrecisionEnvCfg):
    """Experiment C. Return to the original stop point through arm changes."""

    ramp_steps: int = 0
    station_start_deg: float = 71.0
    minimum_reach_survival: float = 0.77
    minimum_survival: float = 0.80
    minimum_near_fraction: float = 0.20
    brake_duration_s: tuple[float, float] = (1.5, 3.5)
    minimum_drive_survival: float = 0.80
    drive_error_limit: float = 0.25
    fast_drive_error_limit: float = 0.30

    def __post_init__(self):
        super().__post_init__()
        self.commands.velocity.class_type = station_keeping.StationCommand
        self.commands.velocity.ranges.lin_vel_x = STATION_SPEED_RANGE
        # Simultaneous body contacts exhausted 64 MJWarp constraint rows on rough terrain.
        self.sim.physics.default.solver_cfg.njmax = 128
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 128
        self.rewards.drift.func = station_keeping.LogDrift
        self.rewards.drift.weight = -1.0
        self.rewards.drive = RewardTermCfg(
            func=station_keeping.track_return,
            weight=2.0,
            params={"std": 0.35, "gain": 1.0, "max_speed": 0.30},
        )
        self.rewards.stationary = RewardTermCfg(
            func=station_keeping.settle_near_anchor, weight=2.0, params={"std": 0.08, "radius": 0.10}
        )
