# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Position-aware reward targets and gated joint travel for UniArm."""

import math

import torch

from isaaclab.envs import ManagerBasedRLEnv

from isaaclab_tasks.core.velocity.mdp.rewards import track_lin_vel_xy_yaw_frame_exp

from .precision import DRIVE, PrecisionCommand, PrecisionDrift, stationary_speed


class StationKeepingEnv(ManagerBasedRLEnv):
    """Keep curriculum progress in Isaac Lab's RSL-RL environment checkpoint."""

    def checkpoint(self) -> dict[str, torch.Tensor]:
        motion = self.action_manager.get_term("lift")
        command = self.command_manager.get_term("velocity")
        return {
            "station_version": torch.tensor(3),
            "max_speed": torch.tensor(command.max_speed),
            "drive_windows": torch.tensor(command.drive_windows),
            "reach_deg": torch.tensor(motion.reach_deg, dtype=torch.float64),
            "passed_windows": torch.tensor(command.passed_windows),
            "previous_near": torch.tensor(command.previous_near, dtype=torch.float64),
        }

    def restore(self, saved: dict[str, torch.Tensor]) -> None:
        saved_deg = saved["reach_deg"].item()
        restored_deg = saved_deg if "station_version" in saved else max(self.cfg.station_start_deg, saved_deg)
        self.action_manager.get_term("lift").reach_deg = restored_deg
        command = self.command_manager.get_term("velocity")
        if "max_speed" in saved:
            command.max_speed = min(saved["max_speed"].item(), command.ceiling)
            command.drive_windows = saved["drive_windows"].item()
        command.passed_windows = saved["passed_windows"].item() if saved_deg == restored_deg else 0
        command.previous_near = saved["previous_near"].item()


class StationCommand(PrecisionCommand):
    """Require sustained position control and survival before widening joint travel."""

    use_global_speed_gate = False

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.passed_windows = 0
        self.previous_near = 0.0
        self.drive_windows = 0
        self.drive_totals = torch.zeros(6, device=self.device)

    def _brake_approach(self, speed: torch.Tensor):
        # Retain the sampled direction and keep a meaningful speed before the stop.
        reverse = self.cfg.ranges.lin_vel_x[0]
        forward = 0.15 + speed * (1.0 - 0.15 / self.max_speed)
        backward = -0.15 + speed * (1.0 - 0.15 / abs(reverse))
        # The brake cohort starts its arm trajectory at 4 s, after the latest stop.
        duration = torch.empty_like(speed).uniform_(*self._env.cfg.brake_duration_s)
        return torch.where(speed < 0, backward, forward), duration

    def _record_motion(self, error: torch.Tensor, valid: torch.Tensor):
        super()._record_motion(error, valid)
        drive = self._promotion_samples(valid) & (self._env.action_manager.get_term("lift").group == DRIVE)
        fast = drive & (self.command[:, 0] >= 0.8 * self.max_speed)
        reverse = drive & (self.command[:, 0] < 0)
        self.drive_totals += torch.stack(
            (
                drive.sum(),
                (drive * error).sum(),
                fast.sum(),
                (fast * error).sum(),
                reverse.sum(),
                (reverse * error).sum(),
            )
        )

    def _advance_drive(self):
        """Use ordinary driving alone so stationary practice and recovery pushes cannot veto speed."""
        cfg = self._env.cfg
        stats = self.last_window
        count, error, fast, fast_error, reverse, reverse_error = self.drive_totals.tolist()
        self.drive_totals.zero_()
        stats.update(
            drive_error=error / max(1, count),
            drive_fast_error=fast_error / max(1, fast),
            reverse_fraction=reverse / max(1, count),
            reverse_error=reverse_error / max(1, reverse),
        )
        enough = stats["drive_episodes"] >= 100
        passed = (
            enough
            and count > 0
            and fast >= 0.05 * count
            and stats["drive_survival"] >= cfg.minimum_drive_survival
            and stats["drive_error"] <= cfg.drive_error_limit
            and stats["drive_fast_error"] <= cfg.fast_drive_error_limit
        )
        self.drive_windows = self.drive_windows + 1 if passed else 0
        if self.drive_windows >= 2:
            self.max_speed = min(self.ceiling, self.max_speed + 0.25)
            self.drive_windows = 0
        elif enough and stats["drive_survival"] < 0.60:
            self.max_speed = max(1.0, self.max_speed - 0.25)
        stats["drive_windows"] = float(self.drive_windows)

    def _evaluate_window(self):
        super()._evaluate_window()
        self._advance_drive()
        motion = self._env.action_manager.get_term("lift")
        cfg = self._env.cfg
        stats = self.last_window
        near = stats["within_5cm"]
        passed = all(
            stats[f"{name}_episodes"] >= 100
            and stats[f"{name}_survival"] >= (cfg.minimum_reach_survival if name == "reach" else cfg.minimum_survival)
            for name in ("hold", "brake", "reach")
        )
        if passed and near >= cfg.minimum_near_fraction:
            self.passed_windows += 1
        else:
            self.passed_windows = 0
        if self.passed_windows >= 2:
            for ceiling, increment in ((80.0, 5.0), (95.0, 3.0), (math.degrees(2.0), 2.0)):
                if motion.reach_deg < ceiling:
                    motion.reach_deg = min(ceiling, motion.reach_deg + increment)
                    break
            self.passed_windows = 0
        elif stats["reach_episodes"] >= 100 and stats["reach_survival"] < 0.50:
            motion.reach_deg = max(cfg.initial_reach_deg, motion.reach_deg - 1.0)
        self.previous_near = near
        stats["passed_windows"] = float(self.passed_windows)


class LogDrift(PrecisionDrift):
    """Retain a position gradient up to three metres beyond the allowance."""

    def _cost(self, excess: torch.Tensor, scale: float) -> torch.Tensor:
        return torch.log1p(excess.clamp_max(3.0) / scale)


def _anchor_error(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Return world XY correction [m] and its magnitude outside the tolerance [m]."""
    cfg = env.reward_manager.get_term_cfg("drift")
    drift = cfg.func
    # The first zero-command step establishes the anchor. Drive can be evaluated
    # before the drift term, so mask the preceding command's anchor explicitly.
    offset = drift.anchor - env.scene["robot"].data.root_pos_w.torch[:, :2]
    offset = torch.where(drift.stopped[:, None], offset, 0.0)
    excess = (offset.norm(dim=1) - cfg.params["allowance"]).clamp_min(0.0)
    return offset, excess


def track_return(env, std: float, gain: float, max_speed: float) -> torch.Tensor:
    """Use the return velocity only as a reward target and keep the observed stop command at zero."""
    moving_score = track_lin_vel_xy_yaw_frame_exp(env, std, "velocity")
    stop = (env.command_manager.get_command("velocity") == 0).all(dim=1)
    offset, excess = _anchor_error(env)
    speed = (gain * excess).clamp_max(max_speed)
    desired = torch.nn.functional.normalize(offset, dim=1) * speed[:, None]
    error = desired - env.scene["robot"].data.root_lin_vel_w.torch[:, :2]
    return torch.where(stop, torch.exp(-error.square().sum(dim=1) / std**2), moving_score)


def settle_near_anchor(env, std: float, radius: float) -> torch.Tensor:
    """Taper the low-speed bonus with distance from the stop point."""
    _, excess = _anchor_error(env)
    return stationary_speed(env, std) * torch.exp(-(excess / radius).square())
