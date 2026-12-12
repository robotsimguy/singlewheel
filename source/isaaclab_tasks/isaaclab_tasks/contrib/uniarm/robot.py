# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UniArm with the upper links locked in their upright pose."""

from pathlib import Path

from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.paths import ISAACLAB_ROOT

UNIARM_CFG = ArticulationCfg(
    spawn=sim.UsdFileCfg(
        usd_path=str(Path(ISAACLAB_ROOT) / "UniArm/assets/uniarm_locked.usdc"),
        articulation_props=[NewtonArticulationCfg(self_collision_enabled=False)],
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.157), joint_pos={"lift": 0.045, "roll": 0.0, "steer": 0.0}
    ),
    actuators={
        "wheel": ImplicitActuatorCfg(
            joint_names_expr=["roll"], stiffness=0.0, damping=0.12, joint_effort_limit=5.5, joint_velocity_limit=50.0
        ),
        "steering": ImplicitActuatorCfg(
            joint_names_expr=["steer"], stiffness=0.0, damping=0.08, joint_effort_limit=5.5, joint_velocity_limit=50.0
        ),
        "lift": ImplicitActuatorCfg(
            joint_names_expr=["lift"],
            stiffness=2500.0,
            damping=350.0,
            armature=2.0,  # Provisional reflected inertia of the linear transmission (kg).
            joint_effort_limit=80.0,
            joint_velocity_limit=0.3,
        ),
    },
)
