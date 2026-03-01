# CLAUDE.md - Project Guide

## Overview

Franka Panda robot pick-and-place task built on NVIDIA Isaac Lab using `ManagerBasedRLEnv`. Trained with RSL-RL (GPU-optimized PPO). Supports keyboard teleoperation via Isaac Lab's `Se3Keyboard`.

## Running Tests

**IMPORTANT:** Always use `./run_tests.sh` to run tests, never `python -m pytest` directly.

```bash
./run_tests.sh                    # Run all tests
./run_tests.sh -v                 # Verbose output
./run_tests.sh -k test_name       # Run specific test
./run_tests.sh --cov              # With coverage
```

**Why:** This project depends on Isaac Lab's Python environment (`~/Repositories/IsaacLab/isaaclab.sh -p`) which includes PyTorch, Isaac Sim, and other dependencies. Using system Python will fail.

## Shell Scripts

| Script | Purpose |
|--------|---------|
| `./run.sh scripts/train.py` | Train PPO agent (add `--headless --num_envs 4096`) |
| `./run.sh scripts/play.py` | Evaluate trained policy (requires `--checkpoint`) |
| `./run.sh scripts/teleop.py` | Keyboard teleoperation |
| `./run_tests.sh` | Run pytest tests |

All scripts use Isaac Lab's Python interpreter.

## RL Training Workflow

```bash
# 1. Train PPO
./run.sh scripts/train.py --headless --num_envs 4096

# 2. Monitor training
tensorboard --logdir logs/rsl_rl/franka_pick_place/

# 3. Evaluate trained policy
./run.sh scripts/play.py --checkpoint logs/rsl_rl/franka_pick_place/<run>/model_3000.pt

# 4. Keyboard teleoperation
./run.sh scripts/teleop.py
```

## Project Structure

```
tasks/
  __init__.py                          # Package init
  pick_place_env_cfg.py                # Base env config (scene, obs, rewards, terms)
  mdp/
    __init__.py                        # Re-exports isaaclab.envs.mdp + custom terms
    observations.py                    # object_position_in_robot_root_frame
    rewards.py                         # object_is_lifted, object_ee_distance, etc.
    terminations.py                    # object_reached_goal
  config/
    __init__.py                        # gym.register calls
    franka_ik_rel_env_cfg.py           # Franka + DiffIK + cube config
    agents/
      __init__.py
      rsl_rl_ppo_cfg.py               # RSL-RL PPO hyperparameters
scripts/
  train.py                             # RSL-RL training script
  play.py                              # Policy evaluation script
  teleop.py                            # Keyboard teleoperation script
logs/                                  # TensorBoard + model checkpoints
```

## Key Architecture

### Environment: `ManagerBasedRLEnv`
Isaac Lab's config-driven environment. All MDP components are specified as config dataclasses:
- **Scene**: `PickPlaceSceneCfg` — Franka robot, cube object, ground plane, EE frame sensor
- **Actions**: `DifferentialInverseKinematicsActionCfg` (arm) + `BinaryJointPositionActionCfg` (gripper)
- **Observations**: joint pos/vel, object position in robot frame, goal pose, last action (~30D)
- **Rewards**: reaching, lifting, goal tracking (coarse + fine), task-complete bonus, action/joint penalties
- **Terminations**: time-out, object dropping, object reached goal

### Custom MDP Terms (in `tasks/mdp/`)
- `object_position_in_robot_root_frame()` — object pos in robot body frame
- `object_is_lifted()` — binary reward for lifting above threshold
- `object_ee_distance()` — tanh-kernel reward for EE→object distance
- `object_goal_distance()` — tanh-kernel reward for object→goal distance
- `object_reached_goal_bonus()` — sparse bonus when object within threshold of goal
- `object_reached_goal()` — termination when object reaches goal

### Gym Environments
- `Isaac-PickPlace-Cube-Franka-IK-Rel-v0` — training (4096 envs)
- `Isaac-PickPlace-Cube-Franka-IK-Rel-Play-v0` — play/teleop (50 envs, no obs corruption)

## Teleoperation Controls (Se3Keyboard)

- **W/S** — move forward/backward (X)
- **A/D** — move left/right (Y)
- **Q/E** — move up/down (Z)
- **Z/X** — roll
- **T/G** — pitch
- **C/V** — yaw
- **K** — toggle gripper
- **R** — reset environment
- **ESC** — exit

## Observation Space (~30D)

- Joint positions relative (7)
- Joint velocities relative (7)
- Object position in robot frame (3)
- Target object pose command (6)
- Last action (7-8)

## Action Space (7-8D)

- End-effector relative pose: dx, dy, dz, droll, dpitch, dyaw (6)
- Gripper command: binary open/close (1)

## Development Notes

- Isaac Lab path: `~/Repositories/IsaacLab`
- All isaaclab imports only work inside Isaac Lab's Python environment
- Pyright errors for isaaclab imports are expected in IDE — code runs correctly via `./run.sh`
- RSL-RL PPO config: [256, 128, 64] network, 3000 iterations, lr=1e-4 adaptive
- Home position: `[0.0, -1.0, 0.0, -2.2, 0.0, 2.4, 0.8, 0.04, 0.04]`
- Cube: 4cm green cube on ground plane at [0.45, 0, 0.02]
- Goal workspace: x=[0.3, 0.6], y=[-0.3, 0.3], z=[0.02, 0.20]
