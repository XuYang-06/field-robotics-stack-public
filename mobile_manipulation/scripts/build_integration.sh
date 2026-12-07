#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GO2_INSTALL_BASE="${WHEELED_NAV_INSTALL_BASE:-$ROOT/navigation/install_wheeled}"
export GO2_BUILD_BASE="${GO2_BUILD_BASE:-$ROOT/navigation/build_wheeled}"
export GO2_LOG_BASE="${GO2_LOG_BASE:-$ROOT/navigation/log_wheeled}"
# A new Integration folder contains source, not the old machine's underlay.
bash "$ROOT/navigation/scripts/build_workspace.sh" "$@"
bash "$ROOT/navigation/scripts/build_wheeled_hybrid.sh" "$@"
bash "$ROOT/navigation/scripts/build_wheeled_astar2d.sh" "$@"
exec bash "$ROOT/navigation/scripts/build_wheeled_survey.sh" "$@"
