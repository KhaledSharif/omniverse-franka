# Franka Pick-and-Place with Isaac Lab

A Franka Panda pick-and-place task built on [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab) using `ManagerBasedRLEnv`. Trained with RSL-RL (GPU-optimized PPO) and supports keyboard teleoperation via Isaac Lab's `Se3Keyboard`.

![Franka Panda](cover.jpg)

## Quick Start

### Prerequisites
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) installed at `~/Repositories/IsaacLab`
- Isaac Sim 5.0.0 (bundled with Isaac Lab)
- RSL-RL: `./run.sh -m pip install rsl-rl-lib`

### Train

```bash
# Train PPO (headless, 4096 parallel envs)
./run.sh scripts/train.py --headless --num_envs 4096

# Monitor training
tensorboard --logdir logs/rsl_rl/franka_pick_place/
```

### Evaluate

```bash
# Play back a trained checkpoint
./run.sh scripts/play.py --checkpoint logs/rsl_rl/franka_pick_place/<run>/model_3000.pt

# Real-time playback
./run.sh scripts/play.py --checkpoint <path> --real-time
```

### Teleoperate

```bash
# Keyboard teleoperation
./run.sh scripts/teleop.py
```

## Project Structure

```
tasks/
  pick_place_env_cfg.py          # Base env config (scene, obs, rewards, terminations)
  mdp/
    observations.py              # Object position in robot frame
    rewards.py                   # Reaching, lifting, goal tracking, task-complete bonus
    terminations.py              # Object reached goal
  config/
    __init__.py                  # Gym environment registration
    franka_ik_rel_env_cfg.py     # Franka + DiffIK + cube + ground plane
    agents/
      rsl_rl_ppo_cfg.py          # RSL-RL PPO hyperparameters
scripts/
  train.py                       # RSL-RL training
  play.py                        # Policy evaluation + JIT/ONNX export
  teleop.py                      # Keyboard teleoperation
```

## Environment

### Registered Gym IDs

| ID | Purpose | Num Envs |
|----|---------|----------|
| `Isaac-PickPlace-Cube-Franka-IK-Rel-v0` | Training | 4096 |
| `Isaac-PickPlace-Cube-Franka-IK-Rel-Play-v0` | Play / Teleop | 50 |

### Scene
- **Robot**: Franka Panda with high-PD gains for IK tracking
- **Object**: 4cm green cube on ground plane
- **Control**: Differential IK (relative mode) + binary gripper
- **No table** — the robot and cube sit directly on a ground plane

### Observation Space (~30D)

| Component | Dimensions |
|-----------|-----------|
| Joint positions (relative) | 7 |
| Joint velocities (relative) | 7 |
| Object position in robot frame | 3 |
| Target pose command | 6 |
| Last action | 7-8 |

### Action Space (7D)

| Component | Dimensions |
|-----------|-----------|
| End-effector relative pose (dx, dy, dz, droll, dpitch, dyaw) | 6 |
| Gripper command (binary open/close) | 1 |

### Rewards

| Term | Weight | Description |
|------|--------|-------------|
| `reaching_object` | 1.0 | Tanh-kernel EE→object distance (std=0.1) |
| `lifting_object` | 15.0 | Binary reward for lifting above 4cm |
| `object_goal_tracking` | 16.0 | Tanh-kernel object→goal distance (std=0.3) |
| `object_goal_tracking_fine` | 5.0 | Fine-grained goal tracking (std=0.05) |
| `task_complete_bonus` | 10.0 | Sparse bonus when object within 3cm of goal |
| `action_rate` | -1e-4 | L2 action rate penalty (curriculum → -0.1) |
| `joint_vel` | -1e-4 | L2 joint velocity penalty (curriculum → -0.1) |

### Terminations
- **Time-out**: 10s episodes (~500 policy steps at 50Hz)
- **Object dropping**: Object falls below z=-0.05
- **Task complete**: Object within 3cm of goal

## Teleoperation Controls

Isaac Lab's `Se3Keyboard` device:

| Key | Action |
|-----|--------|
| W/S | Move forward/backward (X) |
| A/D | Move left/right (Y) |
| Q/E | Move up/down (Z) |
| Z/X | Roll |
| T/G | Pitch |
| C/V | Yaw |
| K | Toggle gripper |
| R | Reset environment |
| ESC | Exit |

## Training Details

### PPO Hyperparameters (RSL-RL)

| Parameter | Value |
|-----------|-------|
| Network | [256, 128, 64] ELU |
| Learning rate | 1e-4 (adaptive) |
| Gamma | 0.99 |
| Lambda (GAE) | 0.95 |
| Clip | 0.2 |
| Entropy coef | 0.006 |
| Steps per env | 24 |
| Max iterations | 3000 |
| Mini-batches | 4 |
| Learning epochs | 5 |

### Home Position

```
panda_joint1: 0.0, panda_joint2: -1.0, panda_joint3: 0.0,
panda_joint4: -2.2, panda_joint5: 0.0, panda_joint6: 2.4,
panda_joint7: 0.8, panda_finger_joints: 0.04
```

### Goal Workspace

| Axis | Range |
|------|-------|
| X | [0.3, 0.6] m |
| Y | [-0.3, 0.3] m |
| Z | [0.02, 0.20] m |
