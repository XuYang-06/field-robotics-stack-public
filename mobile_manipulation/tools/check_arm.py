#!/usr/bin/env python3
"""Z1 自检。import-only 不连设备；连接测试结束后固定放平并保持使能。"""
from __future__ import annotations
import argparse
import importlib
import math
import os
import platform
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gripper_cell.config import ArmConfig, CellConfig
from gripper_cell.z1_arm import UnitreeZ1Arm
from gripper_cell.errors import CellError

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lib", default="", help="编译后的 SDK lib 目录")
    p.add_argument("--import-only", action="store_true", help="只导入，不连接设备")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--wiggle", type=float, default=0.0, help="J6 移动角度（度）后返回")
    return p.parse_args()

def check_import(cfg):
    if cfg.sdk_lib_path:
        sys.path.insert(0, os.path.expanduser(cfg.sdk_lib_path))
    print("Python %s；%s/%s" % (platform.python_version(),platform.system(),platform.machine()))
    try:
        sdk = importlib.import_module(cfg.sdk_module)
        arm_type = getattr(sdk, cfg.arm_class)
        if not hasattr(arm_type, "communication_ok"):
            raise ImportError("绑定缺少 communication_ok，需 patch_z1_sdk.py 后重新编译")
    except (ImportError, AttributeError) as exc:
        print("SDK 检查失败：%s" % exc)
        return 1
    print("SDK 绑定检查通过：%s" % getattr(sdk,"__file__","?"))
    return 0

def run_connect_test(cfg, seconds, wiggle_deg):
    cell_cfg = CellConfig(arm=cfg)
    cell_cfg.validate_hardware()
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(wiggle_deg):
        raise CellError("seconds 必须为正有限数，wiggle 必须为有限数")
    arm = UnitreeZ1Arm(cfg)
    arm.connect()
    ok = True
    try:
        print("状态：%s；初始角度：%s" % (arm.state_name(),arm.current_q()))
        f0, t0 = arm.sent_frames(), time.monotonic()
        while time.monotonic() - t0 < seconds:
            arm.check_health()
            time.sleep(0.02)
        hz = (arm.sent_frames()-f0)/(time.monotonic()-t0)
        print("实际发送频率：%.1f Hz" % hz)
        if hz < 0.8 / cfg.dt:
            ok = False
        if wiggle_deg:
            start = arm.current_q()
            target = list(start)
            target[5] += math.radians(wiggle_deg)
            arm.move_joints(target, speed=min(0.2,cfg.speed))
            if not arm.wait_idle(cfg.timeout):
                raise CellError("J6 自检运动未到位")
            arm.move_joints(start, speed=min(0.2,cfg.speed))
            if not arm.wait_idle(cfg.timeout):
                raise CellError("J6 返回未到位")
    except (Exception, KeyboardInterrupt) as exc:
        print("自检失败：%s" % exc)
        ok = False
    finally:
        try:
            arm.check_health()
            arm.stop()
            arm.move_joints(cfg.home_pose, speed=cfg.speed)
            if not arm.wait_idle(cfg.timeout):
                raise CellError("自检后放平未到位")
            print("已回固定放平位并保持使能；本程序继续保持运行。")
        except Exception as exc:
            print("无法回放平：%s；未发送 PASSIVE。" % exc)
            ok = False
        arm.close()
    if arm._running.is_set():
        while True:
            try:
                arm.hold_forever()
            except KeyboardInterrupt:
                print("继续保持使能；不会自动失力退出。")
            except CellError as exc:
                print("保持失败：%s" % exc)
                return 1
    return 0 if ok else 1

def main():
    args = parse_args()
    cfg = ArmConfig()
    if args.lib:
        cfg.sdk_lib_path = args.lib
    if args.import_only:
        return check_import(cfg)
    try:
        return run_connect_test(cfg,args.seconds,args.wiggle)
    except (Exception,KeyboardInterrupt) as exc:
        print("自检未能启动：%s" % exc)
        return 1

if __name__ == "__main__":
    sys.exit(main())