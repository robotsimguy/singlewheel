* Added the ``Isaac-UniArm-Velocity-Flat-v0`` and ``Isaac-UniArm-Velocity-Rough-v0`` single-wheel locomotion tasks with a locked arm and RSL-RL PPO.
* Added an optional ``ramp_rough_starts`` curriculum to ``Isaac-UniArm-MovingArm-Rough-v0``.
  It gradually restored the full mix of terrain types before evaluating whether to increase arm reach.
* Added separate stop-speed and moving-error diagnostics and an optional fixed-normalization
  actor for fine-tuning moving-arm UniArm checkpoints.
* Added ``Isaac-UniArm-Posture-Rough-v0`` to train wheel-only balance with full lift travel
  and no upright target. Non-wheel ground contact incurred a fall penalty and ended the episode.
* Added ``Isaac-UniArm-PoseCurriculum-Rough-v0`` with bent starts, independent joint
  motion and posture-specific survival and velocity tracking thresholds.
* Added optional 80–100 degree arm targets with separate survival and tracking
  metrics during the posture curriculum.
* Added an optional UniArm PPO drive noise floor and per-action exploration metrics.
* Added an optional one-time increase in exploration across all three UniArm actions.
* Added extra deep shoulder targets and per-shoulder survival and velocity metrics
  for the UniArm posture curriculum.
