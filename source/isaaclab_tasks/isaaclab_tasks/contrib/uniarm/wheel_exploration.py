# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO continuation with a minimum sampling standard deviation for the drive wheel."""

import torch
from rsl_rl.algorithms import PPO


class WheelExplorationPPO(PPO):
    """Maintain a minimum drive noise while learning all three action scales."""

    # UniArm orders actions as drive, steer, lift. Drive scales by 12 rad/s.
    min_drive_std = 0.010

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        distribution = self.get_policy().distribution
        if distribution.std_type != "scalar" or distribution.std_param.shape != (3,):
            raise ValueError("UniArm wheel exploration requires three Gaussian action scales.")
        self._action_std = distribution.std_param
        self._enforce_drive_floor()
        # Project after the optimizer step so PPO can still learn a larger standard deviation.
        self.optimizer.register_step_post_hook(self._enforce_drive_floor)

    @torch.no_grad()
    def _enforce_drive_floor(self, *args):
        self._action_std[0].clamp_(min=self.min_drive_std)

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        self._enforce_drive_floor()
        return load_iteration

    def update(self):
        losses, stats = super().update()
        for name, std in zip(("drive", "steer", "lift"), self._action_std.detach().tolist(), strict=True):
            stats[f"Exploration/{name}_std"] = std
        return losses, stats
