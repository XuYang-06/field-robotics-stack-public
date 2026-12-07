#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/../nx_environment.sh" ]]; then
  source "$ROOT/../nx_environment.sh"
elif [[ -f /opt/ros/foxy/setup.bash ]]; then
  source /opt/ros/foxy/setup.bash
fi
exec "${INTEGRATION_PYTHON:-python3}" "$ROOT/run_marker_navigation.py" "$@"
