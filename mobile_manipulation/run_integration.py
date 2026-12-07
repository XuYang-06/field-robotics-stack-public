#!/usr/bin/env python3
"""Integration entry: check, offline synthetic workflow, or ROS2 full system."""
import argparse
import json
import os
from pathlib import Path
import sys


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check',action='store_true',help='只检查配置，不打开设备')
    modes.add_argument('--simulate',action='store_true',help='离线演示当前两层流程；建图/视觉使用替身，绝不连接硬件')
    modes.add_argument('--run',action='store_true',help='真实集成，保留所有真机参数校验')
    modes.add_argument('--ros-preview',action='store_true',help='ROS建图/导航预览，机构仿真且USB不打开')
    parser.add_argument('--config',default=os.environ.get('INTEGRATION_CONFIG',str(Path(__file__).resolve().parent/'config/integration.json')))
    parser.add_argument('--trips',type=int,default=None,help='卸件次数上限；当前最多两次后保持等待，默认两次')
    args=parser.parse_args(argv)
    if args.trips is not None and args.trips<0:
        parser.error('--trips必须非负')
    if args.simulate:
        from integration_core.simulation import run
        print(json.dumps(run(args.trips if args.trips is not None else 2),ensure_ascii=False,indent=2))
        return 0
    from integration_core.config import read,validate
    from integration_core.ros_runtime import arm_config
    try:
        config=read(args.config)
        # Zone points can be recorded during mapping; physical docking data
        # must already be valid. --check still reports all missing entries.
        errors=validate(config,require_hardware=args.run,require_stations=args.check)
        arm=arm_config(config)
        if args.check or args.run:
            errors.extend(arm.check())
            if arm.arm.motion_precision_mm is None:
                errors.append('机械臂运动精度尚未实测，跟随阈值不能确定')
            if config.get('arm',{}).get('tool_offset_mm') is None:
                errors.append('Z1工具偏移尚未确认')
        if errors:
            print('集成配置尚未完成；未打开ROS/USB/Z1：')
            for item in errors:
                print(' - '+item)
            return 2
        if args.check:
            from integration_core.ros_runtime import wheel_profile
            wheel_profile(config,True)
            print('集成参数检查通过；尚未连接设备或验证现场运动。')
            return 0
        from integration_core.ros_runtime import run
        run(config,dry_run=not args.run,trips=args.trips)
        return 0
    except (ValueError,OSError,ImportError,RuntimeError) as exc:
        print('无法启动集成：'+str(exc),file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
