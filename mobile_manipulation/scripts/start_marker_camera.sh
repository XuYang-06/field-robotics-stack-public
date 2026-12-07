#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -P "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT/../nx_environment.sh" ]]; then
  source "$ROOT/../nx_environment.sh"
else
  source /opt/ros/foxy/setup.bash
fi
export PYTHONPATH="$ROOT/navigation/src/drivers/go2_camera_bridge${PYTHONPATH:+:$PYTHONPATH}"
exec "${INTEGRATION_PYTHON:-python3}" -m go2_camera_bridge.d435i_realsense_driver \
  --ros-args --params-file "$ROOT/config/marker_camera.yaml" "$@"
