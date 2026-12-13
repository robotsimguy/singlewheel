# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional RSL-RL actor for fine-tuning UniArm from a normalized checkpoint."""

import torch
from rsl_rl.models import MLPModel
from tensordict import TensorDict


class FixedNormalizationActor(MLPModel):
    """Keep the checkpoint's sensor scaling while PPO updates the policy weights.

    Select with ``agent.actor.class_name=isaaclab_tasks.contrib.uniarm.fixed_actor.FixedNormalizationActor``
    when resuming a calibrated policy. The critic can continue updating its own statistics.
    """

    def update_normalization(self, obs: TensorDict) -> None:
        """Leave the actor's loaded means and variances unchanged during rollout collection."""
        return


class FixedGravityActor(MLPModel):
    """Keep projected gravity calibrated to the loaded UniArm moving-arm checkpoint."""

    @torch.no_grad()
    def update_normalization(self, obs: TensorDict) -> None:
        """Update all sensor statistics except the first three entries of MovingPolicy."""
        if not self.obs_normalization or self.obs_groups != ["policy"] or self.obs_dim != 25:
            raise ValueError("FixedGravityActor requires the normalized 25-input UniArm policy group.")

        # MovingPolicy starts with projected gravity. Keep the shared count advancing
        # for the other inputs and preserve the checkpoint's normalizer layout.
        normalizer = self.obs_normalizer
        gravity = [buffer[..., :3] for buffer in (normalizer._mean, normalizer._var, normalizer._std)]
        saved = [view.clone() for view in gravity]
        super().update_normalization(obs)
        for view, value in zip(gravity, saved, strict=True):
            view.copy_(value)
