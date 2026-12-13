# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UniArm single-wheel locomotion."""

import gymnasium as gym

gym.register(
    id="Isaac-UniArm-Mast-Rough-v0",
    entry_point=f"{__name__}.mast:MastEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mast:MastEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:MastPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-Payload-Rough-v0",
    entry_point=f"{__name__}.station_keeping:StationKeepingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.payload:PayloadEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:StationKeepingPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-StationKeeping-Rough-v0",
    entry_point=f"{__name__}.station_keeping:StationKeepingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.precision_cfg:StationKeepingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:StationKeepingPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-Precision-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.precision_cfg:PrecisionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:PrecisionPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-PoseCurriculum-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pose_curriculum:PoseCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:UniArmRoughPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-Posture-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.posture:PostureEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:UniArmRoughPPOCfg",
        "default_agent": "rsl_rl",
    },
)

gym.register(
    id="Isaac-UniArm-MovingArm-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.moving:MovingArmEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:UniArmRoughPPOCfg",
        "default_agent": "rsl_rl",
    },
)

for variant in ("", "Baseline", "Adaptive"):
    suffix = f"-{variant}" if variant else ""
    gym.register(
        id=f"Isaac-UniArm-Velocity-Flat{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.config:UniArm{variant}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo:UniArmPPOCfg",
            "default_agent": "rsl_rl",
        },
    )

gym.register(
    id="Isaac-UniArm-Velocity-Rough-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.rough:UniArmRoughEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo:UniArmRoughPPOCfg",
        "default_agent": "rsl_rl",
    },
)
