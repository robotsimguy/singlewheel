# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run a 25-input UniArm checkpoint in Newton with a cube and live command entry."""

import argparse
import json
import math
import os
from pathlib import Path

import torch
import warp as wp
from imgui_bundle import imgui
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from newton._src.viewer.gui.viewer_gui import ViewerGui

from isaaclab import sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg, WindowCfg

from isaaclab_rl.entrypoints import run_play_cli
from isaaclab_rl.entrypoints.backends import play_rsl_rl

from isaaclab_tasks.contrib.uniarm.motion import BoundedLift, MastOdometry
from isaaclab_tasks.contrib.uniarm.pose_curriculum import PoseCommand, PoseMotion
from isaaclab_tasks.contrib.uniarm.precision_cfg import STATION_SPEED_RANGE

wp.config.enable_backward = False

CUBE_SIDE = 0.065
CUBE_START = (0.42, -0.24, 0.052)
CHECKPOINT = Path(__file__).resolve().parent / "checkpoints/experiments/mast_f/model_33350.pt"
command_directory = os.environ.get("UNIARM_LIVE_COMMAND_DIR")
command_directory = Path(command_directory) if command_directory else None
last_request = None

original_launch = play_rsl_rl.launch_simulation
original_step = ManagerBasedRLEnv.step
original_play = play_rsl_rl.play_policy


class ManualPoseMotion(PoseMotion):
    """Move the arm toward user targets while the policy controls lift."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.requested_pose = self.start.new_zeros((1, 3))
        self.applied_pose = self.start.clone()
        self.max_pose_step = math.radians(50.0) * env.physics_dt
        self.finger_ids = [self._asset.joint_names.index(name) for name in ("left_close", "right_close")]
        self.finger_target = 0.0
        self.finger_setpoint = self.start.new_zeros((1, 2))
        self.finger_step = 0.05 * env.physics_dt

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.applied_pose[ids] = self.start[ids]
        self.requested_pose.zero_()
        if os.environ.get("UNIARM_STATIONARY_GRASP"):
            from isaaclab.utils.math import quat_from_euler_xyz

            # Start the stationary manipulation trial with the arm already bent.
            # Use the same static-balance estimate used by the training pose resets.
            bent = self.start.new_tensor([[106.0, 67.0, 2.0]]).deg2rad()
            self.applied_pose[ids] = bent
            self.requested_pose[ids] = bent
            self._asset.write_joint_position_to_sim_index(position=bent, joint_ids=self.arm_ids, env_ids=ids)
            self._asset.set_joint_position_target_index(target=bent, joint_ids=self.arm_ids, env_ids=ids)
            a = bent.cumsum(1)
            moments = bent.new_tensor([0.1902, 0.1254, 0.0159])
            pitch = -((a.sin() * moments).sum(1)).atan2(0.561 + (a.cos() * moments).sum(1))
            root = self._asset.data.default_root_pose.torch[ids].clone()
            root[:, :3] += self._env.scene.env_origins[ids]
            root[:, 2] -= 0.1 * (1.0 - pitch.cos())
            root[:, 3:] = quat_from_euler_xyz(pitch * 0, pitch, pitch * 0)
            self._asset.write_root_pose_to_sim_index(root_pose=root, env_ids=ids)
            self.max_pose_step = math.radians(15.0) * self._env.physics_dt
        self.finger_target = 0.0
        self.finger_setpoint.zero_()

        cube = self._env.scene["cube"]
        pose = cube.data.default_root_pose.torch[ids].clone()
        pose[:, :3] += self._env.scene.env_origins[ids]
        cube.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        cube.write_root_velocity_to_sim_index(root_velocity=cube.data.default_root_vel.torch[ids], env_ids=ids)

    def set_arm_degrees(self, angles):
        self.requested_pose[0] = self.requested_pose.new_tensor(angles).deg2rad()

    def apply_actions(self):
        BoundedLift.apply_actions(self)
        change = (self.requested_pose - self.applied_pose).clamp(-self.max_pose_step, self.max_pose_step)
        self.applied_pose.add_(change)
        self._asset.set_joint_position_target_index(target=self.applied_pose, joint_ids=self.arm_ids)
        change = (self.finger_target - self.finger_setpoint).clamp(-self.finger_step, self.finger_step)
        self.finger_setpoint.add_(change)
        self._asset.set_joint_position_target_index(target=self.finger_setpoint, joint_ids=self.finger_ids)


class ManualDriveCommand(PoseCommand):
    """Use velocity setpoints entered in Newton as policy observations."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.forward = 0.0
        self.yaw = 0.0
        self.hold_offset = None
        self.held_keys = set()

    def _resample_command(self, env_ids):
        self.vel_command_b[env_ids, 0] = self.forward
        self.vel_command_b[env_ids, 1] = 0.0
        self.vel_command_b[env_ids, 2] = self.yaw

    def _update_command(self):
        held = self.held_keys
        if self.hold_offset is not None and self._env.common_step_counter % 5 == 0:
            root = self.robot.data.root_pos_w.torch[0, :2]
            cube = self._env.scene["cube"].data.root_pos_w.torch[0, :2]
            dx, dy = (cube + self.hold_offset - root).tolist()
            error = math.hypot(dx, dy)
            self.forward = self.yaw = 0.0
            if error > 0.10:
                x, y, z, w = self.robot.data.root_quat_w.torch[0].tolist()
                heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                bearing = math.remainder(math.atan2(dy, dx) - heading, 2 * math.pi)
                self.forward = min(0.24, 0.8 * error) * max(0, math.cos(bearing))
                self.yaw = max(-0.7, min(0.7, bearing))
        if "ArrowUp" in held or "ArrowDown" in held:
            self.vel_command_b[:, 0] = 0.30 * (("ArrowUp" in held) - ("ArrowDown" in held))
        else:
            self.vel_command_b[:, 0] = self.forward
        self.vel_command_b[:, 1] = 0.0
        turn = ("ArrowLeft" in held) - ("ArrowRight" in held)
        self.vel_command_b[:, 2] = 0.45 * turn if turn else self.yaw


def send_command(text, drive, arm):
    """Apply one command to the running environment."""
    words = text.lower().split()
    if words == ["hold"]:
        robot = drive.robot.data.root_pos_w.torch[0, :2]
        cube = drive._env.scene["cube"].data.root_pos_w.torch[0, :2]
        drive.hold_offset = (robot - cube).clone()
        drive.forward = drive.yaw = 0.0
        drive.held_keys.clear()
        return "Holding this position relative to the cube."
    if words == ["stop"]:
        drive.hold_offset = None
        drive.forward = drive.yaw = 0.0
        drive.held_keys.clear()
        return "Drive stopped."
    if words == ["neutral"]:
        arm.set_arm_degrees((0.0, 0.0, 0.0))
        return "Arm set to neutral."
    if words in (["grip"], ["open"]):
        arm.finger_target = 0.025 if words == ["grip"] else 0.0
        return "Closing both fingers." if arm.finger_target else "Opening both fingers."
    if len(words) == 3 and words[0] == "drive":
        forward, yaw = map(float, words[1:])
        lower, upper = STATION_SPEED_RANGE
        if lower <= forward <= upper and -0.7 <= yaw <= 0.7:
            drive.hold_offset = None
            drive.forward, drive.yaw = forward, yaw
            return f"Drive {forward:g} m/s, yaw {yaw:g} rad/s."
        raise ValueError(f"Drive range is {lower:g} to {upper:g} m/s and -0.7 to 0.7 rad/s.")
    if len(words) == 4 and words[0] == "arm":
        angles = tuple(map(float, words[1:]))
        if all(-110.0 <= angle <= 110.0 for angle in angles):
            arm.set_arm_degrees(angles)
            return f"Arm targets {angles[0]:g}, {angles[1]:g}, {angles[2]:g} degrees."
        raise ValueError("Arm targets must be between -110 and 110 degrees.")
    raise ValueError("Use drive SPEED YAW, arm SHOULDER ELBOW WRIST, grip, open, hold, stop, or neutral.")


def play_interactively(env, policy, args, env_cfg):
    """Read keyboard events only when the Newton window has focus."""
    base_env = env.unwrapped
    drive = base_env.command_manager.get_term("velocity")
    arm = base_env.action_manager.get_term("lift")
    viewer = next(viz for viz in base_env.sim.visualizers if viz.key_event_source is not None)
    # Borrow the tracking pose once, then let the free camera own its pose.
    tracking_index = next(index for index, view in enumerate(viewer._image_views) if viewer._is_tracking_view(view))
    free_index = next(
        index
        for index, view in enumerate(viewer._image_views)
        if view.camera is None and not viewer._is_tracking_view(view)
    )

    def frame_robot():
        viewer._choose_camera_source(tracking_index)
        viewer._select_camera(free_index, keep_pose=True)

    frame_robot()
    viewer.set_camera_keys_enabled(True)
    # Newton normally uses the arrow keys as a second set of WASD controls.
    # Keep them dedicated to drive commands in this session.
    from pyglet.window import key

    drive_keys = {key.UP, key.DOWN, key.LEFT, key.RIGHT}
    gui = viewer._viewer.gui
    update_camera_from_keys = gui.update_camera_from_keys

    def navigate_camera(dt, is_key_down):
        update_camera_from_keys(dt, lambda symbol: symbol not in drive_keys and is_key_down(symbol))

    gui.update_camera_from_keys = navigate_camera
    window = viewer._viewer.renderer.window
    window.set_caption(f"UniArm {CHECKPOINT.stem} - Newton")
    window.activate()

    command_text = ""
    status = "Ready for commands."

    def draw_commands(ui):
        nonlocal command_text, status
        ui.set_next_window_pos(ui.ImVec2(12, 36), ui.Cond_.first_use_ever)
        ui.set_next_window_size(ui.ImVec2(350, 205), ui.Cond_.first_use_ever)
        visible, _ = ui.begin("UniArm live commands")
        try:
            if not visible:
                return
            forward, _, yaw = drive.vel_command_b[0].tolist()
            ui.text(f"Drive command   {forward:.2f} m/s     {yaw:.2f} rad/s")
            ui.text("drive SPEED YAW     arm SHOULDER ELBOW WRIST")
            ui.text("hold     stop     neutral     grip     open")
            submitted, command_text = ui.input_text(
                "##uniarm_command", command_text, ui.InputTextFlags_.enter_returns_true
            )
            ui.same_line()
            if ui.button("Send") or submitted:
                try:
                    status = send_command(command_text, drive, arm)
                    command_text = ""
                except ValueError as error:
                    status = str(error)
            ui.text_wrapped(status)
            if getattr(drive, "trial_status", ""):
                ui.text_wrapped(drive.trial_status)
            if ui.button("Frame robot"):
                frame_robot()
        finally:
            ui.end()

    viewer.register_ui_callback(draw_commands, position="free")

    def on_key(code, pressed):
        if pressed:
            drive.held_keys.add(code)
        else:
            drive.held_keys.discard(code)

    print("Checkpoint loaded. Free camera active. Enter commands in the UniArm live commands panel.", flush=True)
    with viewer.key_event_source.add_key_listener(on_key, drive.held_keys.clear):
        return original_play(env, policy, args, env_cfg)


def illegal_cube_scene_contact(env, threshold, sensor_cfg):
    """Allow hand contact with the cube while retaining ground strikes and other body impacts."""
    sensor = env.scene.sensors[sensor_cfg.name]
    data = sensor.data
    forces = data.net_normal_forces_w_history.torch.clone()
    cube = data.normal_force_matrix_w_history.torch
    for index, name in enumerate(sensor.sensor_names):
        if name in ("left", "right", "palm"):
            forces[:, :, index] -= cube[:, :, index, 0]
    return (forces.norm(dim=-1) > threshold).any(dim=(1, 2))


def launch_with_cube(cfg, args):
    """Add the rigid cube and a close tracking view before creating the simulation."""
    from build_robot import build

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if "mast_steps" in ((state.get("infos") or {}).get("env_state") or {}):
        cfg.observations.policy.stop_displacement.func = MastOdometry
    cfg.scene.robot.spawn.usd_path = str(build(moving_arm=True, moving_gripper=True))
    cfg.scene.robot.actuators["fingers"] = ImplicitActuatorCfg(
        joint_names_expr=["left_close", "right_close"],
        stiffness=1600.0,
        damping=8.0,
        joint_effort_limit=15.0,
        joint_velocity_limit=0.05,
    )
    cfg.scene.body_contact.prim_path = "{ENV_REGEX_NS}/Robot/(mast|fork|carriage|upper|lower|palm|left|right)"
    cfg.scene.body_contact.filter_prim_paths_expr = ["{ENV_REGEX_NS}/Cube"]
    cfg.terminations.body_contact.func = illegal_cube_scene_contact
    cfg.sim.physics.solver_cfg.njmax = 128
    cfg.actions.lift.class_type = ManualPoseMotion
    cfg.commands.velocity.class_type = ManualDriveCommand
    cfg.commands.velocity.heading_command = False
    cfg.events.push = None
    cfg.episode_length_s = 3600.0
    cfg.scene.cube = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(CUBE_SIDE,) * 3,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.056),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.19, 0.025), roughness=0.35),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.30, 0.0, CUBE_SIDE / 2 + 0.0002) if os.environ.get("UNIARM_STATIONARY_GRASP") else CUBE_START
        ),
    )
    cfg.sim.visualizer_cfgs = [
        VisualizerCfg(
            backend=NewtonGLBackendCfg(),
            headless=False,
            window=WindowCfg(size=(1440, 900)),
            cameras=[
                TrackingCameraCfg(
                    track_path="robot",
                    env_index=0,
                    eye=(0.62, -1.42, 0.55),
                    lookat=(0.12, -0.06, 0.27),
                ),
            ],
        )
    ]
    return original_launch(cfg, args)


def verify_live_step(self, action):
    result = original_step(self, action)
    if command_directory is not None and self.common_step_counter == 1:
        ready = {"pid": os.getpid(), "checkpoint": str(CHECKPOINT.resolve()), "viewer": "newton_gl"}
        (command_directory / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    if self.common_step_counter in (1, 100, 300):
        robot_position = self.scene["robot"].data.root_pos_w.torch[0].tolist()
        cube_position = self.scene["cube"].data.root_pos_w.torch[0].tolist()
        print(f"Live step {self.common_step_counter}, robot {robot_position}, cube {cube_position}", flush=True)
    if command_directory is not None and self.common_step_counter % 10 == 0:
        service_live_commands(self)
    return result


def service_live_commands(env):
    """Accept command requests from the local session and capture frames on demand."""
    global last_request
    request_file = command_directory / "request.json"
    try:
        request = json.loads(request_file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return
    if request["id"] == last_request:
        return

    last_request = request["id"]
    command = request["command"]
    try:
        if command == "snapshot":
            from PIL import Image

            viewer = next(viz for viz in env.sim.visualizers if viz.has_tracking_view)
            Image.fromarray(viewer.render_rgb_array()).save(command_directory / "frame.png")
            status = "Captured the live Newton view."
        else:
            drive = env.command_manager.get_term("velocity")
            arm = env.action_manager.get_term("lift")
            status = send_command(command, drive, arm)
    except (ValueError, RuntimeError, OSError) as error:
        status = str(error)
    reply = {"id": last_request, "step": env.common_step_counter, "status": status}
    (command_directory / "reply.json").write_text(json.dumps(reply), encoding="utf-8")
    print(f"Live command at step {env.common_step_counter}: {status}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    CHECKPOINT = parser.parse_args().checkpoint
    # Compatibility with the installed Newton and imgui-bundle versions.
    if not hasattr(imgui.internal, "im_font_atlas_heuristic_should_use_default_vector_font"):
        imgui.internal.im_font_atlas_heuristic_should_use_default_vector_font = lambda atlas: False
    if not hasattr(ViewerGui, "is_keyboard_capturing"):
        ViewerGui.is_keyboard_capturing = lambda self: imgui.get_io().want_capture_keyboard

    play_rsl_rl.play_policy = play_interactively
    play_rsl_rl.launch_simulation = launch_with_cube
    ManagerBasedRLEnv.step = verify_live_step

    raise SystemExit(
        run_play_cli(
            [
                "--task",
                "Isaac-UniArm-PoseCurriculum-Rough-v0",
                "--checkpoint",
                str(CHECKPOINT),
                "--num_envs",
                "1",
                "--visualizer",
                "newton_gl",
                "--real-time",
            ]
        )
    )
