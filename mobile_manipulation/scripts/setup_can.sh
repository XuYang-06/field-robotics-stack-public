#!/usr/bin/env bash
# Set up SocketCAN interface for BUNKER MINI communication.
# Usage: sudo bash scripts/setup_can.sh [can_interface] [bitrate]
#
# Defaults: can0, 500000 (500 kbps — CONFIRM with BUNKER MINI documentation)
#
# WARNING: CAN bitrate MUST match the BUNKER MINI controller's configuration.
# Do NOT guess — verify with AgileX documentation or factory support.
# Common AgileX UGV bitrates: 500000 (500kbps) or 1000000 (1Mbps).

set -e

CAN_IF="${1:-can0}"
BITRATE="${2:-500000}"

echo "Setting up SocketCAN interface: $CAN_IF at ${BITRATE} bps"
echo "WARNING: Verify bitrate matches BUNKER MINI controller configuration."
echo ""

# Bring down if already up
ip link set "$CAN_IF" down 2>/dev/null || true

# Configure bitrate and bring up
ip link set "$CAN_IF" type can bitrate "$BITRATE"
ip link set "$CAN_IF" up

echo "CAN interface $CAN_IF is UP at ${BITRATE} bps"
ip -d link show "$CAN_IF"

echo ""
echo "To test: candump $CAN_IF (should show frames when BUNKER is powered)"
echo "To bring down: sudo ip link set $CAN_IF down"
