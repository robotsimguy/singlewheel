# Singlewheel

See [stopping and floor pickup lessons](experiment_h.md) for the Experiment H review and benchmark results.

For the moving arm, see [UniArm experiments and checkpoints](UniArm/checkpoints/experiments/README.md).
It covers the 25-input policy, live Newton cube viewer, payload benchmarks and Experiment F training.

Run a trained UniArm single-wheel balancing policy on rough terrain using Isaac Lab, Newton MJWarp and RSL-RL PPO. The robot tracks forward velocity and yaw commands using 19 proprioceptive inputs. The upper arm is locked for locomotion.

## Replay

Use a CUDA-capable NVIDIA GPU and a desktop session for the Newton viewer. Install Git LFS and uv, then run these commands from a terminal.

```shell
git lfs install
git clone https://github.com/robotsimguy/singlewheel.git
cd singlewheel
uv sync --locked --python 3.12 --extra rsl-rl
uv run python UniArm/replay.py
```

The viewer starts one robot with the final checkpoint of the first 1,000-iteration run. Episodes reset automatically. To select another policy, append `--checkpoint` and the path to its file under [UniArm/checkpoints](UniArm/checkpoints). Each run directory uses the original training timestamp. The continuation directory contains a snapshot taken during training.

## Train

```shell
uv run python scripts/reinforcement_learning/train.py --task Isaac-UniArm-Velocity-Rough-v0 --num_envs 4096 --max_iterations 1000
```

To continue from the original trained policy, append `--checkpoint UniArm/checkpoints/2026-12-11_21-22-16/model_999.pt`. Reduce the environment count for GPUs with less memory. TensorBoard reads `logs/rsl_rl/uniarm_velocity_rough`.

The [task package](source/isaaclab_tasks/isaaclab_tasks/contrib/uniarm) contains the reward functions and weights, robot actuators, observations, terrain and speed curricula, and PPO settings. The initial run finished at the 0-1 m/s command stage with a 30.1% failure rate in its final curriculum window. The wheel speed limit corresponds to 2.75 m/s under ideal rolling.

The [robot assets](UniArm/assets) include the training USD, URDF and meshes. This source snapshot is based on Isaac Lab commit `7a65afdd78dd9c696fc7e9840c08cc8f4ced0005`. See the [upstream README](README-IsaacLab.md) for Isaac Lab documentation.

## Moving-arm checkpoints

The [moving-arm policies](UniArm/checkpoints/moving) use 25 observations and three locomotion actions. Replay the starting checkpoint of the extended run with this command from the repository root.

```shell
uv run python UniArm/replay.py --task Isaac-UniArm-MovingArm-Rough-v0 --checkpoint UniArm/checkpoints/moving/model_5400.pt env.initial_reach_deg=18.0
```

For later checkpoints, substitute the filename and the initial reach in degrees from the matching JSON file. Each episode uses randomized shoulder, elbow and wrist targets. The curriculum may change the range during playback.

## Posture curriculum checkpoints

The [posture training README](UniArm/checkpoints/posture/README.md) documents independently moving arm joints, the reward changes, replay commands and evaluation results for the 5,000-iteration continuation from checkpoint 22,600.
