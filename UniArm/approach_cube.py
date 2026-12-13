# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observe checkpoint balance while reaching and closing the gripper beside a cube."""

import math
import os
import runpy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from isaaclab.envs import ManagerBasedRLEnv


def reach_for_cube(arm, cube, shoulder_pos, orientation):
    local = orientation.inv().apply(cube - shoulder_pos)
    # The two equal arm links rotate about Y. Aim the palms down at the cube.
    wrist_z = local[2] + 0.1175
    length = 0.2582842712
    elbow = math.acos(float(np.clip((local[0] ** 2 + wrist_z**2) / (2 * length**2) - 1, -1, 1)))
    shoulder = math.atan2(local[0], wrist_z) - elbow / 2
    angles = np.rad2deg((shoulder, elbow, math.pi - shoulder - elbow))
    arm.set_arm_degrees(np.clip(angles, -110, 110))


def attempt_step(env, base_step, action):
    result = base_step(env, action)
    n = env.common_step_counter
    arm = env.action_manager.get_term("lift")
    drive = env.command_manager.get_term("velocity")
    if n == 1:
        send_command("drive 0 0", drive, arm)
        env.cube_trial = {"phase": "settle", "drift_max": 0.0, "hand_min": math.inf, "travel_max": 0.0, "rise_max": 0.0}
        print("TRIAL drive 0 0 commanded beside the cube; pre-bent arm", flush=True)
    trial = env.cube_trial
    if trial["phase"] == "done":
        return result
    if result[2][0].item() or result[3][0].item():
        reason = env.termination_manager.get_active_iterable_terms(0)
        print("TRIAL episode ended", n * env.step_dt, reason, trial, flush=True)
        drive.trial_status = f"Episode ended during {trial['phase']}. Zero drive active."
        trial["phase"] = "done"
        return result
    if n % 5:
        return result

    robot = env.scene["robot"]
    cube = env.scene["cube"].data.root_pos_w.torch[0].cpu().numpy().copy()
    pose = robot.data.body_link_pos_w.torch[0].cpu().numpy()
    quat = robot.data.body_link_quat_w.torch[0].cpu().numpy()
    mast, upper, palm = [robot.body_names.index(name) for name in ("mast", "upper", "palm")]
    hand = pose[palm] + Rotation.from_quat(quat[palm]).apply((0, 0, 0.1175))
    base = pose[mast, :2].copy()
    distance = float(np.linalg.norm(base - cube[:2]))
    pads = float(np.linalg.norm(hand - cube))
    speed = float(np.linalg.norm(robot.data.root_lin_vel_w.torch[0, :2].cpu().numpy()))
    t = n * env.step_dt
    if drive.forward or drive.yaw or drive.hold_offset is not None:
        trial["phase"] = "done"
        return result
    if "offset" not in trial:
        trial["offset"] = base - cube[:2]
    position_error = float(np.linalg.norm(base - cube[:2] - trial["offset"]))
    if trial["phase"] == "settle":
        if t >= 0.25:
            trial.update(phase="reach", reach_start=t, reach_base=base, cube_z=float(cube[2]))
            drive.trial_status = "Drive 0 m/s, yaw 0 rad/s. Lowering arm."
            print(f"TRIAL reach at {distance:.3f} m, speed {speed:.3f} m/s", flush=True)
    if trial["phase"] in ("reach", "grip"):
        reach_for_cube(arm, cube, pose[upper], Rotation.from_quat(quat[mast]))
        drift = float(np.linalg.norm(base - trial["reach_base"]))
        fingers = robot.data.joint_pos.torch[0, arm.finger_ids].tolist()
        trial["drift_max"] = max(trial["drift_max"], drift)
        trial["hand_min"] = min(trial["hand_min"], pads)
        trial["rise_max"] = max(trial["rise_max"], float(cube[2]) - trial["cube_z"])
        if trial["phase"] == "reach" and (pads < 0.065 or t - trial["reach_start"] >= 0.10):
            send_command("grip", drive, arm)
            trial.update(phase="grip", grip_start=t)
            drive.trial_status = "Drive 0 m/s, yaw 0 rad/s. Closing fingers."
            print(f"TRIAL grip command at base {distance:.3f} m, speed {speed:.3f} m/s, pads {pads:.3f} m", flush=True)
        if trial["phase"] == "grip":
            trial["travel_max"] = max(trial["travel_max"], min(fingers))
            if (
                not trial.get("captured")
                and t - trial["grip_start"] >= 0.60
                and os.environ.get("UNIARM_LIVE_COMMAND_DIR")
            ):
                from PIL import Image

                viewer = next(viz for viz in env.sim.visualizers if viz.has_tracking_view)
                Image.fromarray(viewer.render_rgb_array()).save(
                    Path(os.environ["UNIARM_LIVE_COMMAND_DIR"]) / "grip_attempt.png"
                )
                trial["captured"] = True
            if t - trial["grip_start"] >= 4.0:
                print("TRIAL completed", trial, flush=True)
                drive.trial_status = "Reach trial complete. Zero drive active."
                trial["phase"] = "done"
    if n % 50 == 0:
        fingers = robot.data.joint_pos.torch[0, arm.finger_ids].tolist()
        print(
            f"TRIAL {t:.1f}s {trial['phase']} base {distance:.3f} pads {pads:.3f} speed {speed:.3f} "
            f"hold error {position_error:.3f} fingers {fingers} cube z {cube[2]:.4f}",
            flush=True,
        )
    return result


if __name__ == "__main__":
    os.environ["UNIARM_STATIONARY_GRASP"] = "1"
    viewer_script = str(Path(__file__).with_name("live_rtx_cube.py"))
    send_command = runpy.run_path(viewer_script)["send_command"]
    base_step = ManagerBasedRLEnv.step

    def step_with_trial(env, action):
        return attempt_step(env, base_step, action)

    ManagerBasedRLEnv.step = step_with_trial
    runpy.run_path(viewer_script, run_name="__main__")
