# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play a UniArm checkpoint in a single Newton viewer from the repository root."""

import sys
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from imgui_bundle import imgui
from newton._src.viewer.gui.viewer_gui import ViewerGui

from isaaclab_rl.entrypoints import run_play_cli

if not hasattr(imgui.internal, "im_font_atlas_heuristic_should_use_default_vector_font"):
    imgui.internal.im_font_atlas_heuristic_should_use_default_vector_font = lambda atlas: False
if not hasattr(ViewerGui, "is_keyboard_capturing"):
    ViewerGui.is_keyboard_capturing = lambda self: imgui.get_io().want_capture_keyboard

if __name__ == "__main__":
    default = Path(__file__).parent / "checkpoints/2026-12-11_21-22-16/model_999.pt"
    raise SystemExit(run_play_cli([
        "--task", "Isaac-UniArm-Velocity-Rough-v0", "--checkpoint", str(default),
        "--num_envs", "1", "--visualizer", "newton_gl", "--real-time",
        "env.viewer.origin_type=asset_root", "env.viewer.asset_name=robot",
        "env.viewer.eye=[0.9,-1.2,0.7]", "env.viewer.lookat=[0,0,0.15]",
        "env.scene.terrain.terrain_generator.sub_terrains.flat.proportion=0.0",
        *sys.argv[1:],
    ]))
