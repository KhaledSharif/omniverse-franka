#!/bin/bash
# Convenience wrapper to run pytest tests using Isaac Lab's Python interpreter
#
# Usage:
#   ./run_tests.sh                    # Run all tests
#   ./run_tests.sh -v                 # Run with verbose output
#   ./run_tests.sh -k test_name       # Run specific test
#   ./run_tests.sh --cov              # Run with coverage

ISAACLAB_PATH=~/Repositories/IsaacLab
ISAACLAB_SH="$ISAACLAB_PATH/isaaclab.sh"

# Check if Isaac Lab exists
if [ ! -f "$ISAACLAB_SH" ]; then
    echo "Error: Isaac Lab not found at $ISAACLAB_SH"
    echo "Please update the ISAACLAB_PATH variable in this script to point to your Isaac Lab installation."
    exit 1
fi

# Run pytest with all passed arguments
echo "Running tests with Isaac Lab's Python..."
"$ISAACLAB_SH" -p -m pytest tests/ "$@"
