# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate one checkpoint on matched flat-ground stops and coordinated reaches."""

import argparse
import json
import math
from pathlib import Path

import torch
import warp as wp

from isaaclab.utils.math import quat_from_euler_xyz

from isaaclab_rl.entrypoints import run_play_cli
from isaaclab_rl.entrypoints.backends import play_rsl_rl

from isaaclab_tasks.contrib.uniarm.motion import BoundedLift, MastOdometry
from isaaclab_tasks.contrib.uniarm.pose_curriculum import PoseCommand, PoseMotion

CASES = {
    # Initial speed in m/s and target shoulder, elbow and wrist in degrees.
    "hold_neutral": (0.0, 0, 0, 0),
    "hold_45_30": (0.0, 45, 30, 0),
    "hold_106_67": (0.0, 106, 67, 2),
    "brake_neutral": (0.5, 0, 0, 0),
    "brake_45_30": (0.5, 45, 30, 0),
    "hold_80_20": (0.0, 80, 20, 0),
    "brake_106_67": (0.5, 106, 67, 2),
}
REPEATS = 100
mast_checkpoint = False


class BenchmarkArm(PoseMotion):
    """Repeat each initial tilt across all conditions, then reach over 3.5 seconds."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        goals = self.start.new_tensor(list(CASES.values()))[:, 1:]
        self.goal = goals.repeat(REPEATS, 1).deg2rad()
        rng = torch.Generator().manual_seed(2412)
        jitter = torch.rand((REPEATS, 2), generator=rng) * 0.08 - 0.04
        self.initial = jitter.repeat_interleave(len(CASES), dim=0).to(env.device)

    def reset(self, env_ids=None):
        BoundedLift.reset(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        zero = self.start[ids]
        self._asset.write_joint_position_to_sim_index(position=zero, joint_ids=self.arm_ids, env_ids=ids)
        self._asset.set_joint_position_target_index(target=zero, joint_ids=self.arm_ids, env_ids=ids)
        robot = self._asset.data
        pose = robot.default_root_pose.torch[ids].clone()
        pose[:, :3] += self._env.scene.env_origins[ids]
        roll, pitch = self.initial[ids].unbind(1)
        pose[:, 2] -= 0.1 * (1.0 - roll.cos() * pitch.cos())
        pose[:, 3:] = quat_from_euler_xyz(roll, pitch, torch.zeros_like(roll))
        self._asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        self._asset.write_root_velocity_to_sim_index(root_velocity=robot.default_root_vel.torch[ids], env_ids=ids)

    def apply_actions(self):
        BoundedLift.apply_actions(self)
        seconds = self._env.common_step_counter * self._env.step_dt
        fraction = min(1.0, max(0.0, (seconds - 3.0) / 3.5))
        target = self.goal * (0.5 - 0.5 * math.cos(math.pi * fraction))
        self._asset.set_joint_position_target_index(target=target, joint_ids=self.arm_ids)


class BenchmarkCommand(PoseCommand):
    """Set zero yaw throughout and switch moving trials to zero speed after two seconds."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.initial_speed = self.command.new_tensor(list(CASES.values()))[:, 0].repeat(REPEATS)

    def _resample_command(self, env_ids):
        self._update_command()

    def _update_command(self):
        self.vel_command_b.zero_()
        if self._env.common_step_counter < 200:
            self.vel_command_b[:, 0] = self.initial_speed


def configure(cfg, args):
    """Evaluate the original training asset with no pushes or terrain changes."""
    if mast_checkpoint:
        cfg.observations.policy.stop_displacement.func = MastOdometry
        cfg.sim.physics.solver_cfg.njmax = 128
    cfg.commands.velocity.class_type = BenchmarkCommand
    cfg.actions.lift.class_type = BenchmarkArm
    cfg.commands.velocity.heading_command = False
    cfg.events.push = None
    terrain = cfg.scene.terrain.terrain_generator
    terrain.sub_terrains = {"flat": terrain.sub_terrains["flat"]}
    cfg.decimation = 5
    return launch(cfg, args)


@torch.inference_mode()
def measure(env, policy):
    """Stop scoring each robot at its first termination and exclude auto-reset states."""
    base = env.unwrapped
    obs, _ = env.reset()
    cmd = base.command_manager.get_term("velocity")
    data = base.scene["robot"].data
    assert base.step_dt == 0.01
    live = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    speed_sum = torch.zeros_like(cmd.initial_speed)
    count = torch.zeros_like(speed_sum)
    max_distance = torch.zeros_like(speed_sum)
    peak = torch.zeros_like(speed_sum)
    last_outside = torch.full_like(speed_sum, 199)
    late_max = torch.zeros_like(speed_sum)
    invalid = torch.zeros_like(live)
    initial = data.root_pos_w.torch[:, :2].clone()
    reward_sum = torch.zeros_like(speed_sum)
    steps = torch.zeros_like(speed_sum)
    for step in range(1, 801):
        expected = cmd.initial_speed if step <= 200 else 0.0
        invalid |= obs["policy"][:, 11] != expected
        invalid |= (obs["policy"][:, 12:14] != 0).any(dim=1)
        obs, reward, done, _ = env.step(policy(obs))
        policy.reset(done)
        reward_sum += live * reward
        steps += live
        live &= ~done.bool()
        pos = data.root_pos_w.torch[:, :2]
        if step == 200:
            anchor = torch.where((cmd.initial_speed == 0)[:, None], initial, pos)
        if step >= 200:
            distance = (pos - anchor).norm(dim=1)
            peak = torch.maximum(peak, distance * live)
            last_outside = torch.where(distance > 0.10, float(step), last_outside)
            if step >= 600:
                late_max = torch.maximum(late_max, distance * live)
        if step >= 300:
            count += live
            speed_sum += live * data.root_lin_vel_w.torch[:, :2].norm(dim=1)
            max_distance = torch.maximum(max_distance, live * distance)

    if invalid.any():
        raise RuntimeError("A policy observation failed to match its assigned command.")
    rows = {}
    for i, name in enumerate(CASES):
        group = slice(i, None, len(CASES))
        survivors = live[group]
        distances = distance[group][survivors]
        rows[name] = {
            "runs": REPEATS,
            "survive": int(survivors.sum()),
            "pos_med": float(distances.median()) if distances.numel() else None,
            "within_5cm": int((survivors & (max_distance[group] <= 0.05)).sum()),
            "kept_10cm": int((survivors & (max_distance[group] <= 0.10)).sum()),
            "mean_speed": float(speed_sum[group].sum() / count[group].sum()) if count[group].sum() else None,
        }
        if CASES[name][0] != 0:
            # Enter the 10 cm circle and stay there through the end for at least one second.
            entry = last_outside[group] + 1
            settled = survivors & (entry <= 700)
            times = (entry[settled] - 200) * base.step_dt
            rows[name].update(
                peak_error_med_m=float(peak[group][survivors].median()) if distances.numel() else None,
                settled_10cm=int(settled.sum()),
                settle_10cm_med_s=float(times.median()) if times.numel() else None,
                final_2s_peak_med_m=float(late_max[group][survivors].median()) if distances.numel() else None,
                final_2s_within_5cm=int((survivors & (late_max[group] <= 0.05)).sum()),
                final_2s_within_10cm=int((survivors & (late_max[group] <= 0.10)).sum()),
            )
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(output)
    return (
        base.num_envs,
        reward_sum.mean().item(),
        steps.mean().item() * base.step_dt,
        {"survived_8s": live.float().mean().item()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument(
        "--output", type=Path, help="Save a separate reference score without replacing a prior benchmark."
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    mast_checkpoint = "mast_steps" in ((state.get("infos") or {}).get("env_state") or {})
    output = args.output or args.checkpoint.with_suffix(".precision.json")
    wp.config.enable_backward = False
    launch = play_rsl_rl.launch_simulation
    play_rsl_rl.launch_simulation = configure
    play_rsl_rl.score_policy = measure
    raise SystemExit(
        run_play_cli(
            [
                "--task",
                "Isaac-UniArm-PoseCurriculum-Rough-v0",
                "--checkpoint",
                str(args.checkpoint),
                "--num_envs",
                str(REPEATS * len(CASES)),
                "--seed",
                "77",
                "--viz",
                "none",
                "--evaluate",
                "agent.actor.class_name=isaaclab_tasks.contrib.uniarm.fixed_actor.FixedNormalizationActor",
            ]
        )
    )
