"""同进程搬运调度；导航、轮子控制及实际停稳判断均由外部回调提供。"""
from __future__ import annotations
from typing import Callable, Optional
from .coordinator import CellPhase
from .errors import CellError


def run_transport_loop(cell, *, navigate_to_pickup: Callable,
                       navigate_to_dropoff: Callable,
                       vehicle_is_stationary: Callable[[], bool],
                       stop_vehicle: Callable[[], None],
                       should_stop: Callable[[], bool],
                       max_trips: Optional[int] = None) -> int:
    """执行完整搬运循环，返回已成功卸件次数。

    两个导航回调接收 cell.check_health，应在导航循环持续调用它；
    卸件导航回调须包含到站后的最终位置调整，RM 停稳后发送 0x04。
    回调返回只表示导航代码返回，仍须 vehicle_is_stationary 实测/确认停稳。
    路线、目的坐标、雷达/相机、轮子报文均不由本函数实现。
    错误时调用外部停车回调，并让机构保持；不重试、不自动丢弃载荷。
    """
    if max_trips is not None and (not isinstance(max_trips, int) or isinstance(max_trips, bool) or max_trips < 0):
        raise ValueError("max_trips 必须是非负整数或 None")

    def stationary():
        if vehicle_is_stationary() is not True:
            raise CellError("外部导航尚未确认小车停稳")

    def navigation(callback):
        cell.begin_navigation()
        callback(cell.check_health)
        stationary()
        cell.check_health()
        cell.end_navigation(vehicle_stationary=True)

    def successful(result):
        if not result.ok:
            raise CellError("%s 失败：%s" % (result.operation, result.error))

    trips = 0
    try:
        stationary()
        if cell.phase == CellPhase.UNINITIALIZED:
            successful(cell.initialize(vehicle_stationary=True))
        if cell.phase != CellPhase.READY_EMPTY:
            raise CellError("搬运循环必须从空载初始化完成状态开始")
        while not should_stop() and (max_trips is None or trips < max_trips):
            navigation(navigate_to_pickup)
            successful(cell.pick(vehicle_stationary=True))
            navigation(navigate_to_dropoff)
            placed = cell.place(vehicle_stationary=True)
            successful(placed)
            if not placed.next_pick_requested:
                raise CellError("卸件完成后尚未发送下一轮准备请求 0x23，禁止开始下一次导航")
            trips += 1
        return trips
    except (Exception, KeyboardInterrupt):
        try:
            stop_vehicle()
        finally:
            # 只取消/冻结；带件状态绝不通过 close 或重新初始化来清理。
            if cell.phase != CellPhase.FAULT:
                cell.abort()
        raise
