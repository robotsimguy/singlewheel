# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Proprioceptive velocity tracking on terrain scaled for a 55 mm wheel radius."""

import torch

import isaaclab.terrains as terrain
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.managers import CurriculumTermCfg, TerminationTermCfg
from isaaclab.utils import configclass

from isaaclab_tasks.core.velocity.mdp.terminations import terrain_out_of_bounds

from .config import Scene, UniArmEnvCfg

# Inherit millimeter vertical resolution instead of rounding small steps to 5 mm.
_SCALES = {"horizontal_scale": None, "vertical_scale": None}


class SpeedCommand(UniformVelocityCommand):
    """Expand the forward speed range only after sustained balance and tracking."""

    use_global_speed_gate = True

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.ceiling = cfg.ranges.lin_vel_x[1]
        self.max_speed = 1.0
        self.window = 2 * env.max_episode_length
        self.steps = 0
        self.totals = torch.zeros(5, device=self.device)
        self.last_window = {}

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # Only forward speeds follow the curriculum. Keep the configured reverse range.
        speed = self.vel_command_b[env_ids, 0]
        self.vel_command_b[env_ids, 0] = torch.where(speed < 0, speed, speed * (self.max_speed / self.ceiling))

    def tracked_episode(self, env_ids):
        """Check the completed episode before the command manager resets its counters."""
        steps = self._step_count[env_ids]
        return (steps > 0) & (self._error_xy_sum[env_ids] <= 0.2 * steps)

    def _update_metrics(self):
        super()._update_metrics()
        # Evaluate the upper fifth separately so standing still cannot unlock higher speeds.
        error = (self.command[:, :2] - self.robot.data.root_lin_vel_b.torch[:, :2]).norm(dim=1)
        fast = self.command[:, 0] >= 0.8 * self.max_speed
        done = self._env.termination_manager
        self.totals += torch.stack(
            (
                done.terminated.sum(),
                # A map exit truncates the sample without demonstrating sustained balance.
                (done.terminated | (done.get_term("time_out") & ~done.get_term("map_edge"))).sum(),
                error.sum(),
                fast.sum(),
                (error * fast).sum(),
            )
        )
        self.steps += 1
        if self.steps == self.window:
            self._evaluate_window()

    def _evaluate_window(self):
        failures, episodes, error, samples, fast_error = self.totals.tolist()
        count = self.steps * self.num_envs
        failure_rate = failures / max(episodes, 1)
        self.last_window = {
            "failure_rate": failure_rate,
            "tracking_error": error / count,
            "fast_error": fast_error / max(samples, 1),
        }
        if (
            self.use_global_speed_gate
            and episodes >= self.num_envs
            and failure_rate <= 0.05
            and error <= 0.2 * count
            and samples >= 0.05 * count
            and fast_error <= 0.25 * samples
        ):
            self.max_speed = min(self.max_speed + 0.25, self.ceiling)
        self.steps = 0
        self.totals.zero_()


def speed_progress(env, env_ids):
    command = env.command_manager.get_term("velocity")
    return {"max_mps": command.max_speed, **command.last_window}


def terrain_levels(env, env_ids):
    """Advance after a full episode with travel beyond the central platform."""
    ground = env.scene.terrain
    offset = env.scene["robot"].data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    done = env.termination_manager
    failed = done.terminated[env_ids]
    completed = done.get_term("time_out")[env_ids] & ~done.get_term("map_edge")[env_ids]
    tracked = env.command_manager.get_term("velocity").tracked_episode(env_ids)
    passed = completed & ~failed & tracked & (offset.norm(dim=1) > 0.8)
    ground.update_env_origins(env_ids, passed, failed)
    return ground.terrain_levels.float().mean()


@configclass
class Curriculum:
    levels = CurriculumTermCfg(func=terrain_levels)
    speed = CurriculumTermCfg(func=speed_progress)


@configclass
class RoughScene(Scene):
    ground = None
    terrain = terrain.TerrainImporterCfg(
        prim_path="/World/ground",
        max_init_terrain_level=0,
        terrain_generator=terrain.TerrainGeneratorCfg(
            curriculum=True,
            size=(4.0, 4.0),
            num_rows=4,
            num_cols=6,
            # Leave room for 15 s at 1 m/s from every spawn, plus recovery motion.
            border_width=18.0,
            horizontal_scale=0.025,
            vertical_scale=0.001,
            sub_terrains={
                "flat": terrain.HfPyramidSlopedTerrainCfg(slope_range=(0.0, 0.0), **_SCALES),
                "ripples": terrain.HfWaveTerrainCfg(amplitude_range=(0.002, 0.008), num_waves=6, **_SCALES),
                "uphill": terrain.HfInvertedPyramidSlopedTerrainCfg(slope_range=(0.01, 0.08), **_SCALES),
                "downhill": terrain.HfPyramidSlopedTerrainCfg(slope_range=(0.01, 0.08), **_SCALES),
                "steps_up": terrain.HfInvertedPyramidStairsTerrainCfg(
                    step_height_range=(0.003, 0.015), step_width=0.25, **_SCALES
                ),
                "steps_down": terrain.HfPyramidStairsTerrainCfg(
                    step_height_range=(0.003, 0.015), step_width=0.25, **_SCALES
                ),
            },
        ),
    )


@configclass
class UniArmRoughEnvCfg(UniArmEnvCfg):
    scene: RoughScene = RoughScene(num_envs=4096, env_spacing=4.0)
    curriculum: Curriculum = Curriculum()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.slip.params["follow_surface"] = True
        self.rewards.drift.weight = -1.0
        self.commands.velocity.class_type = SpeedCommand
        self.commands.velocity.ranges.lin_vel_x = (0.0, 2.75)
        self.actions.drive.clip = {".*": (-50.0, 50.0)}
        self.terminations.map_edge = TerminationTermCfg(
            func=terrain_out_of_bounds, time_out=True, params={"distance_buffer": 0.5}
        )
