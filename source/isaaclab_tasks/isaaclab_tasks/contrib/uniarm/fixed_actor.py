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


class StationKeepingActor(FixedNormalizationActor):
    """Collect the three Gaussian KL components used by the adaptive PPO scheduler."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("kl_sum", torch.zeros(3), persistent=False)
        self.kl_samples = 0

    def get_kl_divergence(self, old_params, new_params):
        old = torch.distributions.Normal(*old_params)
        new = torch.distributions.Normal(*new_params)
        components = torch.distributions.kl_divergence(old, new)
        samples = components.detach().reshape(-1, 3)
        self.kl_sum.add_(samples.sum(dim=0))
        self.kl_samples += samples.shape[0]
        return components.sum(dim=-1)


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
