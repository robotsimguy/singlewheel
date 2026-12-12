# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Flat-ground velocity tracking with IMU and joint feedback."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.velocity.mdp.rewards import track_ang_vel_z_world_exp, track_lin_vel_xy_yaw_frame_exp
from isaaclab_tasks.utils import PresetCfg

from . import rewards
from .motion import BoundedLift, StopOdometry, lift_overspeed
from .robot import UNIARM_CFG


@configclass
class Scene(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim.GroundPlaneCfg())
    robot: ArticulationCfg = replace(UNIARM_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    wheel_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/wheel", update_period=0.002)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim.DomeLightCfg(intensity=2000.0))


@configclass
class Actions:
    drive = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=["roll"], scale=12.0, clip={".*": (-40.0, 40.0)})
    steer = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=["steer"], scale=2.0, clip={".*": (-8.0, 8.0)})
    lift = mdp.JointPositionActionCfg(
        class_type=BoundedLift,
        asset_name="robot",
        joint_names=["lift"],
        scale=0.025,
        use_default_offset=True,
        clip={".*": (-0.01, 0.1)},
    )


@configclass
class Commands:
    velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(3.0, 5.0),
        rel_standing_envs=0.4,
        heading_command=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.5, 0.5), lin_vel_y=(0.0, 0.0), ang_vel_z=(-0.7, 0.7)),
    )


@configclass
class Observations:
    @configclass
    class Policy(ObservationGroupCfg):
        gravity = ObservationTermCfg(func=mdp.projected_gravity)
        gyro = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
        position = ObservationTermCfg(
            func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["steer", "lift"])}
        )
        velocity = ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.1)
        command = ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "velocity"})
        previous = ObservationTermCfg(func=mdp.last_action)
        stop_displacement = ObservationTermCfg(func=StopOdometry, scale=4.0)

    policy: Policy = Policy()


@configclass
class Events:
    pose = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"roll": (-0.04, 0.04), "pitch": (-0.04, 0.04)}, "velocity_range": {}},
    )
    joints = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
    )
    push = EventTermCfg(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 7.0),
        params={"velocity_range": {"x": (-0.12, 0.12), "y": (-0.08, 0.08)}},
    )


@configclass
class BaselineRewards:
    # Cartpole-style survival and fall terms. The floating mast can tip about both horizontal axes.
    alive = RewardTermCfg(func=mdp.is_alive, weight=2.0)
    fall = RewardTermCfg(func=rewards.fall_event, weight=-2.0)
    tilt = RewardTermCfg(func=mdp.flat_orientation_l2, weight=-6.0)
    wobble = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)
    # Track commands in the horizontal plane even when the mast leans.
    drive = RewardTermCfg(
        func=track_lin_vel_xy_yaw_frame_exp, weight=1.5, params={"command_name": "velocity", "std": 0.35}
    )
    turn = RewardTermCfg(func=track_ang_vel_z_world_exp, weight=0.75, params={"command_name": "velocity", "std": 0.45})
    slip = RewardTermCfg(
        func=rewards.wheel_slip_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["wheel"]), "radius": 0.055, "half_width": 0.015},
    )
    smooth = RewardTermCfg(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class AdaptiveRewards(BaselineRewards):
    """Keep survival, fall, wobble and wheel slip from the baseline."""

    tilt = RewardTermCfg(func=rewards.adaptive_tilt, weight=-6.0)
    drive = RewardTermCfg(func=rewards.adaptive_drive, weight=1.5, params={"std": 0.35})
    turn = RewardTermCfg(func=rewards.adaptive_turn, weight=0.75, params={"std": 0.45})
    smooth = RewardTermCfg(func=rewards.adaptive_smoothness, weight=-0.01)


@configclass
class Rewards(AdaptiveRewards):
    """Full locomotion objective with additional recovery and mechanical constraints."""

    drift = RewardTermCfg(func=rewards.StopDrift, weight=-0.5)
    limits = RewardTermCfg(
        func=rewards.limit_margin,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["steer", "lift"])},
    )
    effort = RewardTermCfg(func=rewards.motor_effort, weight=-0.1, params={"ramp_steps": 6400})
    recovery = RewardTermCfg(func=rewards.TiltRecovery, weight=0.25)


@configclass
class Terminations:
    time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)
    fall = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 0.6})
    lift_speed = TerminationTermCfg(func=lift_overspeed)


@configclass
class Physics(PresetCfg):
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=64, nconmax=16, integrator="implicitfast"), use_cuda_graph=True
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class UniArmEnvCfg(ManagerBasedRLEnvCfg):
    scene: Scene = Scene(num_envs=1024, env_spacing=4.0)
    actions: Actions = Actions()
    commands: Commands = Commands()
    observations: Observations = Observations()
    events: Events = Events()
    rewards: Rewards = Rewards()
    terminations: Terminations = Terminations()

    def __post_init__(self):
        self.decimation = 5
        self.episode_length_s = 15.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics = Physics()


@configclass
class UniArmBaselineEnvCfg(UniArmEnvCfg):
    rewards: BaselineRewards = BaselineRewards()


@configclass
class UniArmAdaptiveEnvCfg(UniArmEnvCfg):
    rewards: AdaptiveRewards = AdaptiveRewards()
