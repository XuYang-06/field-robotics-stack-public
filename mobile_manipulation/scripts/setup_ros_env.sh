#!/usr/bin/env bash
# Project-local ROS2 Jazzy environment setup script.
# Sources this INSTEAD of modifying .bashrc or conda config.
#
# Usage:
#   source scripts/setup_ros_env.sh          # for ROS operations
#   source scripts/setup_ros_env.sh --test   # for offline pytest (disables ROS plugins)
#
# This script:
# - Activates the conda ros2_jazzy environment (where rclpy is installed)
# - Sets ROS_DISTRO and ROS_VERSION
# - Does NOT pollute system python's path
# - Does NOT modify .bashrc

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Activate conda environment if not already active
if [ "${CONDA_DEFAULT_ENV}" != "ros2_jazzy" ]; then
    if command -v conda &>/dev/null; then
        eval "$(conda shell.bash hook 2>/dev/null)"
        conda activate ros2_jazzy
    else
        echo "ERROR: conda not found. Install Anaconda/Miniconda and create ros2_jazzy environment." >&2
        return 1 2>/dev/null || exit 1
    fi
fi

# Ensure ROS environment variables
export ROS_DISTRO="${ROS_DISTRO:-jazzy}"
export ROS_VERSION=2
export ROS_PYTHON_VERSION=3

# Add project to PYTHONPATH for imports
if [[ ":$PYTHONPATH:" != *":$PROJECT_ROOT:"* ]]; then
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
fi

# Test mode: disable pytest plugin autoloading to avoid launch_testing_ros conflicts
if [ "$1" = "--test" ]; then
    export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    echo "Test mode: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
    echo "Run: python3 -m pytest tests/ -v"
else
    # Unset test-mode variable so ROS launch tests can load plugins
    unset PYTEST_DISABLE_PLUGIN_AUTOLOAD
    echo "ROS mode: ready for colcon build / ros2 launch"
fi

echo "Environment: Python $(python3 --version 2>&1 | awk '{print $2}'), ROS2 $ROS_DISTRO"
echo "Project root: $PROJECT_ROOT"
