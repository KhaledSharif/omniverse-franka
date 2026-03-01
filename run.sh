#!/bin/bash
# Universal Isaac Lab Python script launcher
#
# Usage:
#   ./run.sh scripts/train.py --headless --num_envs 4096
#   ./run.sh scripts/play.py --checkpoint logs/rsl_rl/.../model_3000.pt
#   ./run.sh scripts/teleop.py
#   ./run.sh -c "import gymnasium as gym; ..."   # Run inline Python

ISAACLAB_PATH=~/Repositories/IsaacLab
ISAACLAB_SH="$ISAACLAB_PATH/isaaclab.sh"

# Add project root to PYTHONPATH so 'tasks' package is importable
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Check if Isaac Lab exists
if [ ! -f "$ISAACLAB_SH" ]; then
    echo "Error: Isaac Lab not found at $ISAACLAB_SH"
    echo "Please update the ISAACLAB_PATH variable in this script to point to your Isaac Lab installation."
    exit 1
fi

# Run with Isaac Lab's Python
if [ $# -gt 0 ] && [[ "$1" == *.py ]]; then
    SCRIPT="$1"
    shift
    echo "Running $SCRIPT with Isaac Lab's Python..."
    "$ISAACLAB_SH" -p "$SCRIPT" "$@"
elif [ $# -gt 0 ] && [[ "$1" == "-c" ]]; then
    shift
    "$ISAACLAB_SH" -p -c "$@"
elif [ $# -gt 0 ] && [[ "$1" == "-m" ]]; then
    shift
    "$ISAACLAB_SH" -p -m "$@"
else
    echo "Usage:"
    echo "  ./run.sh scripts/train.py [args]    # Train PPO agent"
    echo "  ./run.sh scripts/play.py [args]     # Evaluate trained policy"
    echo "  ./run.sh scripts/teleop.py [args]   # Keyboard teleoperation"
    echo "  ./run.sh -c 'python code'           # Run inline Python"
    echo "  ./run.sh -m module [args]            # Run Python module"
fi
