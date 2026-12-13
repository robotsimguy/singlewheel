# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional RSL-RL actor for fine-tuning UniArm from a normalized checkpoint."""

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
