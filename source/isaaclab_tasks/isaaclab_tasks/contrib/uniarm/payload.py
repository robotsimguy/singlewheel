# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Practice wider poses and rigidly carried loads without adding policy inputs."""

import math

import torch

from isaaclab.utils import configclass

from .precision import PrecisionMotion
from .precision_cfg import StationKeepingEnvCfg
from .station_keeping import StationCommand


class PayloadMotion(PrecisionMotion):
    """Combine a uniform cube and the original palm in the palm link frame."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # Stratify each existing group across 20 blocks. Membership survives asynchronous resets.
        index = torch.arange(env.num_envs, device=env.device)
        slot = self.slot = (7 * (index // 20) + index % 20) % 20
        self.tier = (slot >= 12).long() + (slot >= 17).long()
        self.previous_tier = self.tier.clone()
        self.core = self.tier == 0
        self.mode = torch.zeros_like(index)
        self.previous_mode = torch.zeros_like(index)
        self.age = torch.zeros_like(index)
        self.attach = torch.zeros_like(index)
        self.release = torch.zeros_like(index)
        self.load_kg = torch.zeros_like(index, dtype=torch.float32)
        self.carried_kg = torch.zeros_like(self.load_kg)

        palm = self._asset.body_names.index("palm")
        self.palm_ids = [palm]
        data = self._asset.data
        self.mass = data.body_mass.torch[:, palm].clone()
        self.center = data.body_com_pos_b.torch[:, palm].clone()
        self.inertia = data.body_inertia.torch[:, palm].reshape(-1, 3, 3).clone()
        self.offset = self.center.new_tensor([0.0, 0.0, env.cfg.payload_offset_m]) - self.center
        eye = torch.eye(3, device=env.device)
        self.parallel_axis = self.offset.square().sum(-1)[:, None, None] * eye - self.offset.unsqueeze(
            2
        ) * self.offset.unsqueeze(1)
        self.cube_inertia = eye * (env.cfg.payload_side_m**2 / 6.0)

    def _pose_limit(self, ids, random):
        tier = self.tier[ids, None]
        core = math.radians(self.reach_deg)
        extended = min(2.0, core + math.radians(15.0))
        return torch.where(tier == 0, core, torch.where(tier == 1, extended, 2.0))

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.previous_tier[ids] = self.tier[ids]
        super().reset(env_ids)
        # Action reset precedes command reset. Keep the completed episode's label for scoring.
        self.previous_mode[ids] = self.mode[ids]
        draw = torch.rand_like(self.load_kg[ids])
        self.mode[ids] = (draw >= 0.50).long() + (draw >= 0.80).long()
        self.load_kg[ids] = torch.empty_like(draw).uniform_(*self._env.cfg.payload_range_kg)
        self.age[ids] = 0
        # Align pickup with the reach, including the four-second delay after a brake approach.
        rate = self.rate[ids, 0]
        phase = math.pi * torch.empty_like(draw).uniform_(0.20, 0.65)
        pickup = (phase - self.phase[ids, 0]) / (rate * self._env.cfg.decimation)
        self.attach[ids] = pickup.ceil().long()
        self.release[ids] = self.attach[ids] + (torch.empty_like(draw).uniform_(1.5, 4.5) / self._env.step_dt).long()
        self._set_payload(ids, torch.where(self.mode[ids] == 1, self.load_kg[ids], 0.0))

    def process_actions(self, actions):
        super().process_actions(actions)
        self.age += 1
        # Batch switch events at 10 Hz. The body retains its velocity through each transition.
        if self._env.common_step_counter % 10 == 0:
            during = (self.age >= self.attach) & (self.age < self.release)
            loaded = (self.mode == 1) | ((self.mode == 2) & during)
            target = torch.where(loaded, self.load_kg, 0.0)
            changed = (target != self.carried_kg).nonzero().flatten()
            if changed.numel():
                self._set_payload(changed, target[changed])

    def _set_payload(self, ids, load):
        # Reference the unmodified tensors every time, including release and partial resets.
        self.carried_kg[ids] = load
        total = self.mass[ids] + load
        ratio = load / total
        center = self.center[ids] + ratio[:, None] * self.offset[ids]
        inertia = self.inertia[ids] + load[:, None, None] * self.cube_inertia
        inertia += (self.mass[ids] * ratio)[:, None, None] * self.parallel_axis[ids]
        env_ids = None if isinstance(ids, slice) else ids
        self._asset.set_masses_index(masses=total[:, None], body_ids=self.palm_ids, env_ids=env_ids)
        self._asset.set_coms_index(coms=center[:, None], body_ids=self.palm_ids, env_ids=env_ids)
        self._asset.set_inertias_index(inertias=inertia.reshape(-1, 1, 9), body_ids=self.palm_ids, env_ids=env_ids)


class PayloadCommand(StationCommand):
    """Train on every rollout, but score promotions only on the current pose tier."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.tier_results = torch.zeros(3, 2, device=self.device)
        self.load_results = torch.zeros_like(self.tier_results)

    def _promotion_samples(self, valid):
        return valid & self._env.action_manager.get_term("lift").core

    def _record_outcomes(self, ids, outcomes):
        motion = self._env.action_manager.get_term("lift")
        completed_tier = motion.previous_tier[ids]
        self.tier_results.index_add_(0, completed_tier, outcomes.float())
        self.load_results.index_add_(0, motion.previous_mode[ids], outcomes.float())
        super()._record_outcomes(ids, outcomes & (completed_tier == 0)[:, None])

    def _evaluate_window(self):
        super()._evaluate_window()
        for names, results in (
            (("core", "extended", "full_range"), self.tier_results),
            (("empty", "carried", "pickup_release"), self.load_results),
        ):
            for name, (episodes, survived) in zip(names, results.tolist(), strict=True):
                self.last_window[f"{name}_episodes"] = episodes
                self.last_window[f"{name}_survival"] = survived / max(1, episodes)
            results.zero_()


@configclass
class PayloadEnvCfg(StationKeepingEnvCfg):
    """Balance with a 65 mm cube centered between the finger pads."""

    payload_range_kg: tuple[float, float] = (0.020, 0.100)
    payload_side_m: float = 0.065
    payload_offset_m: float = 0.1175

    def __post_init__(self):
        super().__post_init__()
        self.actions.lift.class_type = PayloadMotion
        self.commands.velocity.class_type = PayloadCommand
