#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GO2_INSTALL_BASE="${GO2_INSTALL_BASE:-$ROOT/navigation/install_wheeled}"
source "$ROOT/navigation/scripts/setup_environment.sh"
set +u
if [[ -f "$ROOT/navigation/install_hybrid/local_setup.bash" ]]; then
  source "$ROOT/navigation/install_hybrid/local_setup.bash"
fi
if [[ -f "$ROOT/navigation/install_astar2d/local_setup.bash" ]]; then
  source "$ROOT/navigation/install_astar2d/local_setup.bash"
fi
set -u
export ROS_DOMAIN_ID="${WHEELED_ROS_DOMAIN_ID:-${ROS_DOMAIN_ID:-0}}"
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="$ROOT/navigation/scripts/fastdds_large_data.xml"
unset CYCLONEDDS_URI
exec "${INTEGRATION_PYTHON:-/usr/bin/python3}" "$ROOT/run_integration.py" "$@"
