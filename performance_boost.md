# UniArm performance boost from Precision B to C

Precision C rewarded the robot for returning to the place where it received the stop command.
In B, the robot could drift away, settle there and still collect the low-speed bonus.
This is the strongest explanation for the improvement in stopping accuracy. We changed several
things together, so the experiment cannot tell us how much each change contributed.

## What improved

C started from Precision B checkpoint 28,750. After 1,000 more PPO iterations, median endpoint
error fell **87.6% at rest**, **92.8% after braking** and **68.9% during the 45/30 reach**.
The number of trials that stayed within 5 cm throughout the neutral scoring window rose from 12 to 37.

| Run and iteration | Neutral error (cm) | Braking error (cm) | 45/30 reach error (cm) | Neutral within 5 cm | 80/20 survival | 106/67/2 survival |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B 28,750 (parent) | 25.78 | 58.51 | 53.58 | 12% | 84% | 0% |
| C 29,350 | 2.96 | 6.26 | 4.59 | 29% | 95% | 0% |
| C 29,750 | 3.19 | 4.21 | 16.67 | 37% | 97% | 0% |
| C 30,650 (extension) | 4.57 | 7.09 | 13.37 | 33% | 97% | 0% |

Checkpoint choice matters. C 29,750 had the best braking result in this table.
C 29,350 was more accurate during the moderate reach. The extension retained much of the gain,
but more training did not consistently improve every metric.

## What changed in Precision C

1. **Give the policy a reason to roll back.** At zero command, record a stop point.
   Let e be planar distance from that point beyond a 2.5 cm allowance, in meters.
   The velocity reward targets motion toward the point at min(e / 1 second, 0.30 m/s).
   The operator's command stays zero. For example, at 20 cm away, the reward favors
   rolling back at 0.175 m/s. The old velocity objective favored stopping there.
2. **Pay for stillness near the point.** The low-speed bonus became
   `2 * exp(-(speed / 0.08)^2) * exp(-(e / 0.10)^2)`, with speed in m/s.
   At 20 cm away, even perfect stillness earns under 5% of the maximum bonus.
3. **Reward progress while returning.** B's distance cost flattened as distance grew.
   C uses `cost = ln(1 + min(e, 3) / 0.20)` and rewards reductions in that cost
   with `0.25 * (previous_cost - cost) / dt` across consecutive stopped steps.
   This gives immediate credit for correcting drift before the robot reaches the target.
4. **Restore drive exploration.** B's drive action standard deviation had fallen to about
   0.0038. C set a floor of 0.03 so PPO could sample larger wheel corrections.
   We retained the adaptive learning rate and monitored policy changes per action.
5. **Advance arm difficulty based on performance.** B widened the arm range on a timer.
   C began at 66 degrees and required two consecutive 30-second windows with at least
   100 outcomes per window, at least 80% survival in hold, brake and reach, and at least
   20% of stop samples within 5 cm with a nondecreasing trend. Passing widened the range
   by 2 degrees. Reach survival below 50% reduced it by 1 degree down to the 66-degree floor.

Both runs retained the fixed actor observation statistics introduced in A. Policy weights
continued learning. The policy controlled drive, steering and lift while the arm followed
external commands. These tests used an unloaded arm. They do not establish grasping or
payload performance.

## How to read the results

UniArm/evaluate_precision.py evaluated seven matched conditions in Isaac Lab with Newton,
100 trials per condition, eight seconds each, randomized initial tilt, flat ground and no pushes.
Braking trials commanded 0.5 m/s for two seconds before stopping. Reaches began at second
three and took 3.5 seconds. Pose labels give shoulder, elbow and, where shown, wrist angles in degrees.

Errors are median planar distances among survivors at the end of the trial, measured from
the starting point or the position at the brake command. The neutral 5 cm test requires
staying inside the radius throughout seconds 3 through 8. A small endpoint error can hide
earlier excursions. The curriculum measures individual samples, so its percentage differs.

The 80/20 pose saw failures fall from 16 in 100 to 3 in 100. All 100 trials still failed
at 106/67/2. Training failure rates mix different arm difficulties as the curriculum changes,
so use matched poses to judge balance gains.

To isolate the main cause, restart from B 28,750 with the new stop rewards alone and compare
against full C at equal training budgets across multiple seeds.
