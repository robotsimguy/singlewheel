# UniArm stopping and floor pickup lessons

13 December 2026 · Experiment G, H0 diagnostics and the launch of H

**No checkpoint completed a stationary lift in 512 approaches each.** Starting already crouched over a cube produced a very different result. At 62,640, 469 of 512 completed a three-second hold in the original sequence, then all 469 terminated with body contact. Approach control and safe placement need separate tests.

This note combines Claude's independent Experiment H review with follow-up measurements. It records the local training setup at launch. This documentation update contains no new policies or training code.

## What Claude caught

- **The old 3/4,096 result mixed alignment with braking.** In the open-loop test, 2,926 robots reached the speed threshold at some point. Only 60 closed their fingers. The cube could be 75 mm sideways and the pinch gate allowed 6 mm sideways. All three holds came from the ungated half. A single successful video tells us little about the distribution.
- **Early speed readings were biased.** We confirmed the 50-sample buffer started full of 1 m/s values. The validators now require half a second of real samples to score closure speed. This matters especially for crouched starts.
- **Extended-arm balance regressed while payload performance improved.** Claude's fixed comparison from 58,140 to 62,640 showed 56/100 falling to 2/100 staying within 10 cm at arm angles 106°/67°. Median final displacement rose from about 4 to 15 cm. Payload score rose from 0.851 to 0.877. Track both skills independently.
- **Position alone triggered reaching.** G latched readiness even while passing the cube and never reconsidered it. Claude reported forward speed of 0.41 m/s against a 0.30 command in training. A late zero command left little room for correction.
- **Reverse correction is weak.** Claude's claim that every overshoot was permanent goes beyond the evidence. In H0, 62,640 averaged −0.111 m/s for a −0.20 command. It could reverse, though it missed our error target.
- **Optimizer concerns remain open.** Claude reported drive and steer standard deviations at 0.030 and 0.015, steering dominating KL divergence, learning rates around 0.00002–0.00004 and lift upper clipping rising from 54% to 64%. These are monitoring priorities. H0 did not isolate their causal effects.

## H0 matched approaches

Each policy had 512 simulated closed-loop floor approaches with scripted arm control and simulator object pose. The older policy used its 25 inputs with zero weights for the extra 16. Ready uses G's original position gate. A stationary lift required mean planar speed ≤0.05 m/s over the preceding 0.5 s and peak mast displacement ≤5 cm from closure through 10 cm of lift.

| Checkpoint | Ready | Closed | Lifted | Held 3 s | Stationary lifts | Reverse MAE (m/s) |
|---|---|---|---|---|---|---|
| 57,640 | 163 | 5 | 2 | 0 | 0 | 0.144 |
| 60,650 | 147 | 22 | 14 | 6 | 0 | 0.127 |
| 62,640 | 198 | 14 | 4 | 3 | 0 | 0.090 |

Reverse mean absolute error used 100 flat-ground trials per policy, scoring the last two seconds of five at −0.20 m/s. All exceeded the proposed 0.08 m/s target. The forward-to-reverse case at 62,640 scored 0.073 m/s, so starting conditions matter.

We chose **60,650** for the pilot because it produced the most closures and lifts and retained more extended-arm precision than 62,640. Six holds versus three is weak evidence. Keep 57,640 as the posture reference and 62,640 as the reverse reference.

## Testing Claude's set-down hypothesis

At 62,640 we varied the sequence after a verified hold. Each condition used 512 matched crouched floor starts, seed 77, with roughly 15 seconds per episode. Final survival includes robots that never achieved a hold.

| Sequence | Held 3 s | Alive at end | Held and alive at end |
|---|---|---|---|
| Keep holding | 470 | 471 | 468 |
| Carry without lowering | 463 | 461 | 457 |
| Lower and release without driving | 464 | 3 | 0 |
| Original carry, lower and release | 469 | 6 | 0 |

The original benchmark had 68 holds among 116 floor starts and zero final survivors. An instrumented rerun had 71 holds among 116. All 71 ended in body contact a median 4.60 seconds after hold success. Lowering ran from 1.5 to 3.1 seconds and opening was scheduled at 3.3 seconds. Every one of those terminations followed scheduled opening. The controls implicate the lowering and release sequence. They cannot distinguish ground contact by a finger from a later loss of balance. Log the contacting link and isolate opening and withdrawal next.

## Experiment H at launch

- Resume 60,650 for 5,000 PPO updates with 4,096 Newton MJWarp environments. The existing 5% approach group now practices floor approaches. The rest retain mixed practice.
- Cap approach speed at 0.25 m/s, apply a distance-dependent speed limit and damp motion using wheel encoder and gyro feedback. The braking coefficient is provisional.
- Require 0.5 s continuously within 3.5 cm longitudinal error, 2.5 cm lateral error, 0.15 rad bearing error, 0.05 m/s estimated wheel speed and 0.15 rad/s gyro yaw rate. Reacquire beyond 1.5 times those bounds before closure. Require the strict dwell again to close.
- Reward low simulated planar speed near the cube-relative standoff before grasping and low speed after closure. The independent evaluation still uses measured mast motion. Wheel speed alone cannot certify a stationary lift.
- Keep holding after success. Carry and set-down are disabled in H. The placement failure remains unresolved.
- Restore the full 114.6° arm range independently of reach failures. The prior fallback to 66° was a curriculum effect. Full exposure alone says nothing about mastery.

## What would count as progress

Claude proposed matched evaluations every 500 updates. Compare stationary lifts per approach, overshoot, closure speed, peak drift, three-second holds and final survival. Report counts at every stage so a stricter gate cannot look successful simply by refusing to close. Keep extended-arm precision, forward and reverse tracking, payload score (proposed minimum 0.87), per-action KL, learning rate and lift clipping visible before increasing the approach share. These are proposed checks. H performance was still unknown at launch.

Local evidence includes the original validate_stop and validate_low logs, h0.json, h0_reference.pt, each h0_<checkpoint>.json drive evaluation and stop_h.log. See also [the earlier Precision B to C findings](performance_boost.md).
