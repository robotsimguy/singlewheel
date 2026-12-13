# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compare deterministic policies on a common batch of 15-second payload episodes."""

import argparse
import json
from pathlib import Path

import torch
import warp as wp

from isaaclab_rl.entrypoints import run_play_cli
from isaaclab_rl.entrypoints.backends import play_rsl_rl

from isaaclab_tasks.contrib.uniarm.motion import MastOdometry


def configure_mast(cfg, args):
    """Match the trained observation while keeping the original evaluation distribution."""
    cfg.observations.policy.stop_displacement.func = MastOdometry
    return launch(cfg, args)


@torch.inference_mode()
def measure(env, policy):
    base = env.unwrapped
    arm = base.action_manager.get_term("lift")
    arm.reach_deg = 71.0
    cmd = base.command_manager.get_term("velocity")
    cmd.max_speed = 1.0
    obs, _ = env.reset()
    mode, tier = arm.mode.clone(), arm.tier.clone()
    data = base.scene["robot"].data
    lift = base.scene["robot"].joint_names.index("lift")
    live = torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    totals = torch.zeros((base.num_envs, 9), device=base.device)
    score = totals[:, 0].clone()
    survived = live.clone()
    for _ in range(base.max_episode_length):
        action = policy(obs)
        raw = action[:, 2]
        target = raw * 0.025 + 0.045
        stop = (cmd.command == 0).all(dim=1)
        step = torch.stack(
            (
                live,
                raw,
                target > 0.10,
                target < -0.01,
                stop,
                stop & (target > 0.10),
                data.joint_pos.torch[:, lift],
                arm.carried_kg > 0,
                action[:, 1].abs() > 4,
            ),
            dim=1,
        )
        totals += step * live[:, None]
        obs, reward, done, _ = env.step(action)
        policy.reset(done)
        score += live * reward
        terms = base.termination_manager
        survived &= ~(live & (terms.terminated | terms.get_term("map_edge")))
        live &= ~done.bool()

    results = {}
    for name, mask in (
        ("all", torch.ones_like(live)),
        ("empty", mode == 0),
        ("carried", mode == 1),
        ("pickup_release", mode == 2),
        ("core", tier == 0),
        ("extended", tier == 1),
        ("full", tier == 2),
    ):
        n, raw, high, low, stops, high_stop, height, loaded, steer = totals[mask].sum(0).tolist()
        results[name] = dict(
            runs=int(mask.sum()),
            survived=int(survived[mask].sum()),
            samples=int(n),
            lift_mean_action=raw / n,
            lift_upper=high / n,
            lift_lower=low / n,
            lift_upper_stopped=high_stop / max(1, stops),
            height_m=height / n,
            loaded_fraction=loaded / n,
            steer_clipped=steer / n,
        )
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(output)
    print("Payload results", results["all"], flush=True)
    return (
        base.num_envs,
        score.mean().item(),
        totals[:, 0].mean().item() * base.step_dt,
        {"survived": survived.float().mean().item()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "mast_steps" in ((state.get("infos") or {}).get("env_state") or {}):
        launch = play_rsl_rl.launch_simulation
        play_rsl_rl.launch_simulation = configure_mast
    output = args.checkpoint.with_suffix(".payload.json")
    wp.config.enable_backward = False
    play_rsl_rl.score_policy = measure
    raise SystemExit(
        run_play_cli(
            [
                "--task",
                "Isaac-UniArm-Payload-Rough-v0",
                "--checkpoint",
                str(args.checkpoint),
                "--num_envs",
                "2048",
                "--seed",
                "77",
                "--viz",
                "none",
                "--evaluate",
            ]
        )
    )
