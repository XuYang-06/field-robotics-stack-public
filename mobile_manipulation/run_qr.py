#!/usr/bin/env python3
"""ArUco ROS frontend (legacy entrypoint name); Hikvision driver supplied separately."""
import argparse
from integration_core.qr_node import run

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    run(parser.parse_args().config)
