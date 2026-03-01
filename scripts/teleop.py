# Copyright (c) 2025, Khaled Nakhleh. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Script to run keyboard teleoperation for Franka pick-and-place."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Keyboard teleoperation for Franka pick-and-place.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to simulate.")
parser.add_argument(
    "--task",
    type=str,
    default="Isaac-PickPlace-Cube-Franka-IK-Rel-Play-v0",
    help="Name of the task.",
)
parser.add_argument("--sensitivity", type=float, default=1.0, help="Sensitivity factor.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm

import tasks.config  # noqa: F401 — triggers gym.register
from tasks.config.franka_ik_rel_env_cfg import FrankaPickPlaceEnvCfg_PLAY
from tasks.mdp import object_reached_goal


def main():
    """Run keyboard teleoperation."""
    # create config
    env_cfg = FrankaPickPlaceEnvCfg_PLAY()

    # override with CLI arguments
    env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # disable time-out for unlimited teleoperation
    env_cfg.terminations.time_out = None
    # set goal resampling to a very large number (resample only on reset)
    env_cfg.commands.object_pose.resampling_time_range = (1.0e9, 1.0e9)
    # add termination when object reaches goal (so env resets on success)
    env_cfg.terminations.object_reached_goal = DoneTerm(func=object_reached_goal)

    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    # create keyboard teleoperation interface
    sensitivity = args_cli.sensitivity
    teleop_interface = Se3Keyboard(
        Se3KeyboardCfg(pos_sensitivity=0.05 * sensitivity, rot_sensitivity=0.05 * sensitivity)
    )

    # flags for controlling teleoperation
    should_reset = False

    def reset_callback():
        nonlocal should_reset
        should_reset = True

    teleop_interface.add_callback("R", reset_callback)

    # reset environment
    env.reset()
    teleop_interface.reset()

    print("[INFO] Teleoperation started.")
    print("  W/S/A/D/Q/E — position XYZ")
    print("  Z/X, T/G, C/V — rotation roll/pitch/yaw")
    print("  K — toggle gripper")
    print("  R — reset environment")
    print("  ESC — exit")

    # simulate environment
    while simulation_app.is_running():
        with torch.inference_mode():
            # get device command
            action = teleop_interface.advance()
            actions = action.repeat(env.num_envs, 1)
            # apply actions
            env.step(actions)

            if should_reset:
                env.reset()
                should_reset = False

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
