# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UniArm PPO settings."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class UniArmPPOCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 2000
    save_interval = 100
    experiment_name = "uniarm_velocity"
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[128, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=0.0005,
        schedule="adaptive",
        gamma=0.995,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class UniArmRoughPPOCfg(UniArmPPOCfg):
    experiment_name = "uniarm_velocity_rough"

    def __post_init__(self):
        self.algorithm.entropy_coef = 0.002


@configclass
class PrecisionPPOCfg(UniArmRoughPPOCfg):
    """Fine-tune the three controls with the incoming actor's sensor calibration."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "isaaclab_tasks.contrib.uniarm.fixed_actor.FixedNormalizationActor"
        self.algorithm.class_name = "isaaclab_tasks.contrib.uniarm.wheel_exploration.CappedLiftPPO"
        self.max_iterations = 2000
        self.save_interval = 10
        self.run_name = "precision_b"


@configclass
class StationKeepingPPOCfg(PrecisionPPOCfg):
    """Measure per-action KL under the adaptive learning rate in Experiment C."""

    def __post_init__(self):
        super().__post_init__()
        self.actor.class_name = "isaaclab_tasks.contrib.uniarm.fixed_actor.StationKeepingActor"
        self.algorithm.class_name = "isaaclab_tasks.contrib.uniarm.wheel_exploration.StationKeepingPPO"
        self.max_iterations = 1000
        self.run_name = "precision_c"


@configclass
class MastPPOCfg(StationKeepingPPOCfg):
    """Keep Experiment E's adaptive optimizer and exploration floors."""

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.class_name = "isaaclab_tasks.contrib.uniarm.wheel_exploration.SteeringRampPPO"
        self.run_name = "mast_f"
