# UniArm posture training

This run resumed checkpoint 22,600 for 5,000 PPO iterations with 4,096 environments on rough terrain. The balance policy controls wheel speed, steering and lift. Shoulder, elbow and wrist follow separate commands. The policy observes their angles and rates along with the mast IMU and wheel encoders. Through checkpoint 25,049, actor observation normalization used the statistics stored in checkpoint 22,600. The critic updates its own statistics during training.

## Replay

After installing the dependencies in the [repository README](../../../README.md), run this command from the repository root.

```shell
uv run python UniArm/replay.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --checkpoint UniArm/checkpoints/posture/model_23100.pt --visualizer newton_rtx
```

Substitute any available checkpoint in this directory. The viewer starts with one robot from the original-motion group. Use `--num_envs 20` to include all five motion groups in one scene. Replay starts at ±66° unless you set `env.initial_reach_deg` to an available stage.

## Posture curriculum

| Share | Episode scenario |
|---:|---|
| 20% | Straight start with synchronized arm motion |
| 30% | Random bent start with a small mast adjustment to bring the center of mass above the axle |
| 25% | Independent joint motion with different periods |
| 15% | Larger arm motions with varying speeds |
| 10% | Tilted starts and stronger pushes |

The arm range progresses through ±66°, ±80°, ±100° and the joint limit of approximately ±114.6°. Advancement requires two consecutive windows with at least 85% full-episode survival and average planar tracking error at or below 0.30 m/s in every group. The original group keeps the ±66° routine throughout. The final-stage survival target is 90%. Terrain keeps the same rough features and uses a 5 cm heightfield grid to reduce contact overflow.

## Rewards and termination

| Reward | Weight |
|---|---:|
| Survival | +2.0 |
| Fall event | −2.0 |
| Forward velocity tracking | +1.5 |
| Yaw tracking | +0.75 |
| Mast angular velocity in roll and pitch | −0.05 |
| Wheel slip | −0.5 |
| Change in action | −0.01 |
| Drift during stop commands | −1.0 |
| Proximity to steering limits | −0.2 |
| Motor effort | −0.1 |

The posture task removes the upright and tilt-recovery rewards. The lift uses its full mechanical travel with no height target. Ground contact on a non-wheel body above 0.1 N or excessive lift speed ends the episode. Episodes time out after 15 seconds, with map exits recorded separately.

The [reward implementation](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/rewards.py), [reward configuration](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/config.py), [posture overrides](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/posture.py) and [curriculum](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/pose_curriculum.py) are included. The resolved training settings are in [env.yaml](params/env.yaml) and [agent.yaml](params/agent.yaml). Machine-specific paths were made relative for publication.

## Checkpoints and scores

Checkpoint 22,600 is the baseline. Checkpoints in 500-iteration increments are accompanied by results from the same 1,920 seeded scenarios. The evaluations use the five motion groups at ±66° and report full-episode survival, velocity error and speed during stop commands. Survival excludes map exits.


## Wider arm targets after checkpoint 24,200

The continuation from checkpoint 24,200 retains the curriculum and give 10% of episode starts in the four varied-motion groups a deeper target. That is about 8% of starts across all five groups. In these episodes, one randomly selected joint receives a target of 80–100° in either direction. The two other targets stay within ±25°. The original-motion group keeps its usual routine. The training logs track survival and velocity error for wider-target episodes separately.

The continuation loads the policy, optimizer and normalization statistics from checkpoint 24,200. Simulator episodes and curriculum counters restart when the continuation launches. See the continuation settings in [env.yaml](params_wide/env.yaml) and [agent.yaml](params_wide/agent.yaml).

The `evaluation_wide_*.json` files score deeper targets on a separate set of fixed scenarios. The `wide` row reports outcomes for episodes assigned a wider target and the fraction that physically reached at least 80°. The existing fixed evaluations at ±66° continue to track performance on the original distribution.

To include wider targets in the viewer, append `--num_envs 20 env.wide_arm_probability=1.0` to the replay command. This selects wider targets for the four varied-motion groups.

## Stopping at 5,000 episodes

The run resumed from checkpoint 25,000 with a budget of 5,000 episode endings across all environments. Training stopped at checkpoint 25,049 after recording 5,096 endings. The budget is checked after each PPO update, so the final rollout can carry the count slightly past 5,000. The counts are recorded in [episode_budget.json](episode_budget.json).

## Running observation normalization after checkpoint 25,049

This continuation starts from checkpoint 25,049 and targets 35,049 over 10,000 PPO iterations with 4,096 environments. RSL-RL updates the running mean and variance of each of the 25 actor inputs using the accumulated statistics from the checkpoint. The critic updates its own statistics. The reward weights and the probability of wider arm targets match the preceding run.

To reproduce the training launch from the repository root, use the checkpoint and flags below. The resolved settings are in [env.yaml](params_running/env.yaml) and [agent.yaml](params_running/agent.yaml).

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_25049.pt --max_iterations 10000 --run_name adaptive_norm_10k agent.actor.class_name=MLPModel agent.actor.obs_normalization=true agent.save_interval=50 env.wide_arm_probability=0.10
```

## Drive exploration from checkpoint 25,350

The first 301 iterations with running normalization led to checkpoint 25,350. From there the continuation targets 35,049 with 9,699 additional PPO iterations. [WheelExplorationPPO](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/wheel_exploration.py) enforces a minimum standard deviation of 0.010 for the raw wheel-drive action when loading the policy and after each optimizer step. PPO can still increase the standard deviation. Steering and lift keep their own learned scales. The global entropy coefficient stays at 0.002.

Each raw drive unit corresponds to 12 rad/s, so the minimum standard deviation of the wheel velocity command is 0.12 rad/s before clipping. This is an experimental setting based on the scale of earlier UniArm policies. The deterministic replay policy uses the mean action.

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_25350.pt --max_iterations 9699 --run_name wheel_noise_010 agent.actor.class_name=MLPModel agent.actor.obs_normalization=true agent.algorithm.class_name=isaaclab_tasks.contrib.uniarm.wheel_exploration.WheelExplorationPPO agent.save_interval=10 env.wide_arm_probability=0.10
```

TensorBoard reports the action scales under `Exploration/drive_std`, `Exploration/steer_std` and `Exploration/lift_std`. See the resolved [environment](params_drive/env.yaml) and [agent](params_drive/agent.yaml) settings.

## Exploration across all actions from checkpoint 25,560

Checkpoint 25,560 is the last checkpoint of the drive-only trial. The remaining 9,489 iterations target 35,049. This continuation raises the PPO entropy coefficient from 0.002 to 0.005, applied to the combined action distribution. [ActionExplorationPPO](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/wheel_exploration.py) increases the learned drive, steering and lift standard deviations by 5% once on loading the earlier checkpoint. It then lets PPO adjust all three freely. A checkpoint flag prevents repeating that boost on further resumes. Running observation statistics continue updating.

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_25560.pt --max_iterations 9489 --run_name all_actions_005 agent.actor.class_name=MLPModel agent.actor.obs_normalization=true agent.algorithm.class_name=isaaclab_tasks.contrib.uniarm.wheel_exploration.ActionExplorationPPO agent.algorithm.entropy_coef=0.005 agent.save_interval=10 env.wide_arm_probability=0.10
```

The external arm commands continue to include occasional targets between 80° and 100°. The wide-angle results starting at 25,560 also report survival by the joint assigned that target. See the resolved [environment](params_all_actions/env.yaml) and [agent](params_all_actions/agent.yaml) settings.

## More practice with deep shoulder bends from checkpoint 25,790

The original-motion group continues its synchronized routine. In the four other groups each new episode has a 10% chance of a deep target chosen uniformly across the three joints and a separate 10% chance of a deep shoulder target. These choices are mutually exclusive. That raises the shoulder probability from 3.33% to 13.33% per eligible reset. The elbow and wrist each retain 3.33%. The selected joint moves toward 80–100° in either direction, with the other targets within ±25°.

The fixed evaluation samples the same scenarios as before so that survival by joint stays comparable. The training mix changes the difficulty of the combined wide-angle score. Use the separate shoulder figures to track progress. Training reports the number of completed deep shoulder episodes, survival and planar tracking error for deep shoulder targets under `Curriculum/speed/wide_shoulder_*` in TensorBoard.

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_25790.pt --max_iterations 9259 --run_name shoulder_focus agent.actor.class_name=MLPModel agent.actor.obs_normalization=true agent.algorithm.class_name=isaaclab_tasks.contrib.uniarm.wheel_exploration.ActionExplorationPPO agent.algorithm.entropy_coef=0.005 agent.save_interval=10 env.wide_arm_probability=0.10 env.extra_shoulder_probability=0.10
```

The [environment settings](params_shoulder/env.yaml) and [PPO settings](params_shoulder/agent.yaml) record this continuation. The checkpoint retains the marker for the earlier one-time action noise increase.

## Lift exploration trial from checkpoint 26,500

The [last checkpoint of the previous run](model_31420.pt) is retained for recovery. This 2,000-iteration trial restarts from [26,500](model_26500.pt) and finishes at 28,500. New checkpoints go in [lift_cap_002](lift_cap_002/) to preserve the earlier models with the same iteration numbers.

[CappedLiftPPO](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/wheel_exploration.py) limits the learned standard deviation of the lift action to 1.20 after loading and after each optimizer step. Drive and steering remain adaptive. This leaves lift travel unchanged. The PPO entropy coefficient is 0.002 and the MJWarp constraint capacity is 128. The 4,096 environments keep the same rough terrain, rewards, observation normalization and arm sampling. No separate evaluation runs are scheduled.

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_26500.pt --max_iterations 2000 --run_name lift_cap_002 agent.actor.class_name=MLPModel agent.actor.obs_normalization=true agent.algorithm.class_name=isaaclab_tasks.contrib.uniarm.wheel_exploration.CappedLiftPPO agent.algorithm.entropy_coef=0.002 agent.save_interval=10 env.wide_arm_probability=0.10 env.extra_shoulder_probability=0.10 env.sim.physics.solver_cfg.njmax=128
```

See the resolved [environment](lift_cap_002/params/env.yaml) and [agent](lift_cap_002/params/agent.yaml) settings. Both published YAML files represent Python tuples as standard YAML sequences.

## Fixed gravity normalization trial from checkpoint 26,500

This 2,000-iteration trial repeats the [lift exploration trial](lift_cap_002/) from [checkpoint 26,500](model_26500.pt). The only training change is the [actor](../../../source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm/fixed_actor.py). It preserves the checkpoint's mean, variance and standard deviation for the first three policy inputs, the projected gravity vector. The robot still observes its current tilt at each step. The remaining 22 actor inputs and all critic inputs keep updating their normalization statistics.

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-PoseCurriculum-Rough-v0 --num_envs 4096 --checkpoint UniArm/checkpoints/posture/model_26500.pt --max_iterations 2000 --run_name gravity_fixed_002 agent.actor.class_name=isaaclab_tasks.contrib.uniarm.fixed_actor.FixedGravityActor agent.actor.obs_normalization=true agent.algorithm.class_name=isaaclab_tasks.contrib.uniarm.wheel_exploration.CappedLiftPPO agent.algorithm.entropy_coef=0.002 agent.save_interval=10 env.wide_arm_probability=0.10 env.extra_shoulder_probability=0.10 env.sim.physics.solver_cfg.njmax=128
```

The [trial directory](gravity_fixed_002/) holds checkpoints at 500-iteration intervals through 28,500. The resolved [environment](gravity_fixed_002/params/env.yaml) and [agent](gravity_fixed_002/params/agent.yaml) files use standard YAML sequences for Python tuples. Compare matching iteration ranges in the training logs. No separate evaluations are scheduled.
