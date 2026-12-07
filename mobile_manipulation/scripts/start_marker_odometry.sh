#!/usr/bin/env bash
# Default is passive CAN feedback for remote-control surveying.
set -eo pipefail
ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/../nx_environment.sh" ]]; then
  source "$ROOT/../nx_environment.sh"
else
  source /opt/ros/foxy/setup.bash
fi
read_only=true
if [[ "${1:-}" == --motion ]]; then
  read_only=false
  shift
fi
exec ros2 run bunker_base bunker_base_node --ros-args \
  -p read_only:="$read_only" -p is_bunker_mini:=true "$@"
