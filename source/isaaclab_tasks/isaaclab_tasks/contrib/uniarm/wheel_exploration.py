# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""PPO exploration controls and action statistics for UniArm."""

import torch
from rsl_rl.algorithms import PPO


class _UniArmPPO(PPO):
    """Report the learned Gaussian standard deviation of each UniArm action."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        distribution = self.get_policy().distribution
        if distribution.std_type != "scalar" or distribution.std_param.shape != (3,):
            raise ValueError("UniArm exploration requires three Gaussian action scales.")
        self._action_std = distribution.std_param

    def update(self):
        losses, stats = super().update()
        for name, std in zip(("drive", "steer", "lift"), self._action_std.detach().tolist(), strict=True):
            stats[f"Exploration/{name}_std"] = std
        return losses, stats


class ActionExplorationPPO(_UniArmPPO):
    """Widen all three action distributions once when continuing a previous policy."""

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("actor")) and not loaded_dict.get("uniarm_exploration_started"):
            with torch.no_grad():
                self._action_std.mul_(1.05)
        return load_iteration

    def save(self):
        checkpoint = super().save()
        checkpoint["uniarm_exploration_started"] = True
        return checkpoint


class CappedLiftPPO(ActionExplorationPPO):
    """Keep lift exploration bounded while PPO learns all three action scales."""

    max_lift_std = 1.20

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._cap_lift_std()
        self.optimizer.register_step_post_hook(self._cap_lift_std)

    @torch.no_grad()
    def _cap_lift_std(self, *args):
        # Only the third action controls lift. Leave the position targets unchanged.
        self._action_std[2].clamp_(max=self.max_lift_std)

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        self._cap_lift_std()
        return load_iteration


class WheelExplorationPPO(_UniArmPPO):
    """Maintain a minimum drive noise while learning all three action scales."""

    # UniArm orders actions as drive, steer, lift. Drive scales by 12 rad/s.
    min_drive_std = 0.010

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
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


class StationKeepingPPO(CappedLiftPPO, WheelExplorationPPO):
    """Apply both exploration bounds at load and after every optimizer step."""

    min_drive_std = 0.03

    def update(self):
        policy = self.get_policy()
        policy.kl_sum.zero_()
        policy.kl_samples = 0
        losses, stats = super().update()
        if policy.kl_samples:
            means = (policy.kl_sum / policy.kl_samples).tolist()
            for name, value in zip(("drive", "steer", "lift"), means, strict=True):
                stats[f"KL/{name}"] = value
        return losses, stats


class SteeringRampPPO(StationKeepingPPO):
    """Experiment E. Ramp the steering noise floor between complete PPO rollouts."""

    steer_target = 0.015
    ramp_updates = 200

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.steer_start = self.steer_target
        self.steer_updates = 0
        self.optimizer.register_step_post_hook(self._enforce_steer_floor)

    @property
    def steer_floor(self) -> float:
        progress = min(1.0, self.steer_updates / self.ramp_updates)
        return self.steer_start + progress * (self.steer_target - self.steer_start)

    @torch.no_grad()
    def _enforce_steer_floor(self, *args):
        self._action_std[1].clamp_(min=self.steer_floor)

    def load(self, loaded_dict, load_cfg, strict):
        load_iteration = super().load(loaded_dict, load_cfg, strict)
        if load_cfg is None or load_cfg.get("actor"):
            ramp = loaded_dict.get("uniarm_steer_ramp")
            if ramp is None:
                self.steer_start = min(self.steer_target, self._action_std[1].item())
                self.steer_updates = 0
            else:
                self.steer_start, self.steer_updates = ramp
            self._enforce_steer_floor()
        return load_iteration

    def save(self):
        checkpoint = super().save()
        checkpoint["uniarm_steer_ramp"] = (self.steer_start, self.steer_updates)
        return checkpoint

    def update(self):
        # The lift target is 0.045 + 0.025 * raw, clipped to [-0.01, 0.10] metres.
        lift = self.storage.actions[..., 2]
        saturation = torch.stack(((lift > 2.2).float().mean(), (lift < -2.2).float().mean()))
        losses, stats = super().update()
        # Advance only after the last minibatch, before collecting the next rollout.
        self.steer_updates += 1
        self._enforce_steer_floor()
        stats["Exploration/steer_floor"] = self.steer_floor
        stats["Exploration/steer_std"] = self._action_std[1].item()
        stats["Actions/lift_upper"], stats["Actions/lift_lower"] = saturation.tolist()
        return losses, stats
