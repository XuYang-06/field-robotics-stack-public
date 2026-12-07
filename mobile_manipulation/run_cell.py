#!/usr/bin/env python3
"""Jetson 协同入口。导航由同进程的外部上层代码实现。"""
from __future__ import annotations
import argparse
import logging
import sys
import time
from gripper_cell import config as cfgmod
from gripper_cell.config import CellConfig
from gripper_cell.coordinator import CellCoordinator
from gripper_cell.cell_api import CellController
from gripper_cell.transport import run_transport_loop
from gripper_cell.errors import CellError
from gripper_cell.interfaces import RmCommand, RmSignal
from gripper_cell.real_cell import RealCell

LOG = logging.getLogger(__name__)

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Jetson：初始化工具 / 离线完整搬运仿真；实际导航由同进程外部代码调度")
    p.add_argument("--t", dest="t_s", type=float, help="覆盖五处停顿（秒）")
    p.add_argument("--sim", action="store_true", help="只运行离线仿真，使用明确标记的仿真放平位")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="参数及整段路径检查，不打开设备")
    modes.add_argument("--home", action="store_true", help="仅 RM 回零，不连接机械臂")
    p.add_argument("--stationary", action="store_true", help="操作者确认小车已停稳，允许上电初始化")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    return p.parse_args(argv)

def _print_report(result):
    for stamp, state, detail in result.timeline:
        print("%7.2f  %-18s %s" % (stamp, state, detail))
    print("%s 阶段完成" % result.operation if result.ok else "阶段失败：" + (result.error or "未知"))
    print("阶段=%s；可能带件=%s；放平=%s；使能保持=%s" % (result.phase.value, result.load_may_be_held, result.arm_home, result.holding))

def _print_check(cfg, problems):
    if problems:
        print("参数检查未通过：")
        for item in problems:
            print("  - " + item)
        return 2
    print("参数及整段提升路径检查通过（未检查实物碰撞间隙）。")
    print("PARAMS_CONFIRMED=%s；电机转动量由 RM 固件执行。" % cfgmod.PARAMS_CONFIRMED)
    return 0

def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(levelname)s %(name)s | %(message)s")
    cfg = CellConfig()
    if args.t_s is not None:
        cfg.timing.t1 = cfg.timing.t2 = cfg.timing.t3 = cfg.timing.t4 = cfg.timing.t5 = args.t_s
    if args.sim:
        cfg._simulation_only = True
        if cfg.arm.home_pose is None:
            cfg.arm.home_pose = CellCoordinator.HOME_SEED
            print("[仿真] 使用 synthetic 放平位；不是现场标定参数。")
    problems = cfg.check(include_arm=not args.home)
    if args.check:
        return _print_check(cfg, problems)
    if not args.sim and not cfgmod.PARAMS_CONFIRMED:
        print("真机已阻止：PARAMS_CONFIRMED=False，需先确认现场参数。")
        return 3
    if problems:
        return _print_check(cfg, problems)
    if not args.sim and not args.home and not args.stationary:
        print("真机已阻止：需要 --stationary 确认小车已停稳。")
        return 2
    cell = None
    sim_controller = None
    rm = arm = None
    try:
        if args.sim:
            sim_controller = CellController.simulated(cfg)
            rm, gripper, arm = sim_controller.rm, sim_controller.gripper, sim_controller.arm
        else:
            cell = RealCell(cfg)
            cell.start(rm_only=args.home)
            rm, gripper, arm = cell.rm, cell.gripper, cell.arm
        if args.home:
            rm.begin_cycle()
            rm.prepare(RmSignal.HOME_DONE)
            rm.send(RmCommand.HOME_ALL)
            ok = rm.wait_for(RmSignal.HOME_DONE, cfg.rm.signal_timeout_s)
            print("RM 回零：" + ("完成" if ok else "超时"))
            if not ok:
                rm.request_fault()
            return 0 if ok else 1
        if args.sim:
            def simulated_navigation(check_health):
                print("[仿真导航] %s：保持各机构最后状态，不发送轮子报文" % sim_controller.phase.value)
                check_health()
                time.sleep(0.05)
                check_health()
                if sim_controller.phase.value == "READY_LOADED":
                    print("[仿真] 卸件点位置调整、停稳；模拟 RM 发送 0x04")
                    rm.issue_unload_request()
            trips = run_transport_loop(sim_controller,
                navigate_to_pickup=simulated_navigation,
                navigate_to_dropoff=simulated_navigation,
                vehicle_is_stationary=lambda: True,
                stop_vehicle=lambda: None,
                should_stop=lambda: False,
                max_trips=1)
            result = sim_controller.last_result
            print("[仿真] 已完成 %d 次取件、带件运输及卸件" % trips)
        else:
            coordinator = CellCoordinator(cfg, rm, gripper, arm)
            result = coordinator.initialize()
            print("后续导航与取/卸件由同进程外部代码调用 CellController / run_transport_loop 调度。")
        _print_report(result)
        if not args.sim and result.holding:
            print("机械臂已放平并保持使能，程序继续运行。Ctrl+C 只请求停止，不解除使能。")
            while True:
                try:
                    arm.check_health()
                    time.sleep(0.1)
                except KeyboardInterrupt:
                    print("保持使能继续；本程序不提供 PASSIVE/失力退出操作。")
        return 0 if result.ok else 1
    except (Exception, KeyboardInterrupt) as exc:
        LOG.error("运行失败：%s", exc)
        if rm is not None:
            try:
                rm.request_fault()
            except Exception:
                LOG.error("RM 停止请求无法送达")
        return 1
    finally:
        if args.sim and rm is not None:
            rm.stop()
        if cell is not None:
            cell.close()  # 只关闭本模块 USB 会话，Z1 保持线程不会被关闭。

if __name__ == "__main__":
    sys.exit(main())
