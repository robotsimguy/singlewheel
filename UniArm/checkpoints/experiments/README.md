# UniArm moving-arm experiments

The policy balances a single wheel using drive, steering and lift. Shoulder, elbow,
wrist and finger targets come from external commands. The actor has 25 inputs,
including arm angles, arm rates and estimated displacement during stops.

## Run the native viewer

Follow the [installation instructions](../../../README.md) and run from the repository root.
The viewer builds the gripper asset from the included URDF and meshes and loads
[Experiment F at 33,350](mast_f/model_33350.pt) by default. This is an early snapshot.

```shell
uv run python UniArm/live_rtx_cube.py
```

Enter `drive 0.25 0`, `stop`, `arm 45 30 0`, `grip`, `open` or `neutral` in the command
panel. Use `drive -0.25 0` for reverse. Speed is in m/s, yaw rate in rad/s and joint
angles in degrees. The viewer allows palm and finger contact with the cube while
checking for ground strikes. A successful grip still depends on alignment and balance.

To try the earlier policy used for the original cube trials, run

```shell
uv run python UniArm/live_rtx_cube.py --checkpoint UniArm/checkpoints/experiments/actor_fixed/model_30220.pt
```

## Checkpoint guide

Iteration numbers overlap across experiments. Use the directory and iteration together.
[SHA256SUMS](SHA256SUMS) lists hashes of the model files relative to this directory.

| Directory | Iterations | Purpose |
| --- | --- | --- |
| [actor_fixed](actor_fixed) | 30,220 | Earlier interactive viewer policy |
| [precision_b](precision_b) | 28,750 | Starting point for Precision C |
| [precision_c](precision_c) | 29,750 | Position-aware return and settling rewards |
| [precision_c_extend](precision_c_extend) | 31,750 | Parent of the payload run |
| [payload](payload) | 32,140, 32,750, 33,140 | Control with randomized loads, reverse commands and wider arm sampling |
| [steering_e](steering_e) | 32,750, 33,140 | Fork of payload at 32,140 with a steering exploration floor |
| [mast_f](mast_f) | 33,350 | Fork of E at 33,140 with corrected displacement feedback |

The [Precision C report](../../../performance_boost.md) describes the original reward changes.
Payload training samples empty episodes (50%), continuous loads (30%) and attachment
followed by release (20%). Loads of 20–100 g change the palm's mass, center of mass
and inertia. This models carrying a rigid object. The training task does not teach
finger closure or simulate grasp acquisition.

## Matched comparison at 33,140

Experiment E raised the minimum steering standard deviation to 0.015 over 200 PPO
updates. Both branches started at 32,140. The [recorded results](comparison_33140.json)
show improved neutral positioning alongside lower payload survival.

| Metric | Payload control | Steering E |
| --- | ---: | ---: |
| Neutral hold median final error | 3.63 cm | 2.24 cm |
| Neutral braking median final error | 7.21 cm | 4.42 cm |
| 45°/30° hold trials staying within 10 cm | 14/100 | 9/100 |
| 80°/20° hold survival | 87/100 | 95/100 |
| 106°/67°/2° hold survival | 0/100 | 0/100 |
| Mixed payload evaluation survival | 1,483/2,048 | 1,433/2,048 |
| Continuous-load survival | 412/589 | 391/589 |

The flat-ground precision test runs 100 trials per condition over eight seconds.
Median errors use survivors only. Containment scores cover seconds 3–8.
In the braking cases the stop command arrives at second 2. The updated evaluator
also reports peak error, time to enter and remain within 10 cm for at least the
last second, and the maximum error over the final two seconds. Earlier score files
retain their original fields. A separate payload test evaluates the first 15-second
episode in each of 2,048 environments using a fixed initial pose distribution.

## Evaluate or resume Experiment F

```shell
uv run python UniArm/evaluate_precision.py UniArm/checkpoints/experiments/mast_f/model_33350.pt --output precision_33350.json
uv run python UniArm/evaluate_payload.py UniArm/checkpoints/experiments/mast_f/model_33350.pt
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-Mast-Rough-v0 --checkpoint UniArm/checkpoints/experiments/mast_f/model_33350.pt --num_envs 4096 --max_iterations 14790 --seed 42 --viz none --run_name mast_f_resume
```

The payload evaluator writes a sibling `.payload.json` file. Both evaluators detect
Experiment F from checkpoint metadata. The training command resumes at 33,350 and
targets 48,140. The run uses 32 policy steps per PPO iteration per environment.

| Iteration | Scheduled training change |
| --- | --- |
| 33,140 | Use gravity and gyro readings to correct wheel travel for the change in mast lean since the stop. |
| 33,640 | Begin a 500-update ramp of a linear penalty on raw lift magnitude above 2.2. |
| 34,140 | Dedicate 25% of drive command resamples to straight reverse practice. |
| 34,640 | Shift the core, extended and full-range pose mix from 60/25/15 to 80/15/5. Restore harder poses gradually with promotions. |

The included F checkpoint has only the first change active. Later stages are scheduled,
and their effectiveness remains to be evaluated. The critic still uses the same
observations as the actor. See the [task implementation](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/mast.py).

The [33,350 benchmark](mast_f/model_33350.precision.json) recorded 2.15 cm median
neutral hold error and 5.77 cm median braking error. Only 50 of 100 neutral braking
trials stayed within 10 cm for the final two seconds. The simulator reported one
EPA horizon warning during this evaluation. Its effect on the results is unknown.

## Experiment F extension

Training resumed at 48,140. These selected snapshots include fixed precision results alongside each checkpoint.

- [54,140](mast_f_extend/model_54140.pt) had the highest survival among extension tests through 56,640 at 694/700.
- [56,140](mast_f_extend/model_56140.pt) achieved median errors of 2.21 cm in neutral hold and 1.95 cm in the 45/30 hold.
- [57,640](mast_f_extend/model_57640.pt) achieved median errors of 1.86 cm in neutral hold and 1.54 cm in the 45/30 hold.
- [58,140](mast_f_extend/model_58140.pt) completed the 25,000-iteration run and survived 689/700 precision trials. Both precision and payload results are included.
- [53,640](mast_f_extend/model_53640.pt) powered the OVRTX demonstration.

```sh
uv run python UniArm/live_rtx_cube.py --checkpoint UniArm/checkpoints/experiments/mast_f_extend/model_54140.pt
```
