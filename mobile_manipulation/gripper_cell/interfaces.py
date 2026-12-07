# -*- coding: utf-8 -*-
"""interfaces.py —— 设备接口 + RM 板协议码（v3）。

现在的分工：
    * RM 板      —— 执行全部电机动作（齿条 A、夹爪 B、提升），并上报状态与提升位置；
    * Jetson     —— 只发命令、等回报，另外直接控制 Z1 机械臂；
    * 导航/车轮  —— 外部代码实现，同进程共用 SerialLink，不在本包解析轮子指令。

所以本文件只保留：
    RmSignal / RmCommand  —— 串口协议码
    RmLink                —— 串口链路（发命令、等信号、读提升位置）
    Gripper               —— 夹爪开合（底层仍是 RmLink）
    ArmController         —— 机械臂
"""

from __future__ import annotations

import abc
from enum import IntEnum
from typing import Optional, Sequence


class RmSignal(IntEnum):
    """RM 板 → Jetson 的回报码（帧的 CMD 字段，偏移 2）。"""

    GRIPPER_CLOSED = 0x02   # 夹爪闭合到位
    UNLOAD_REQUEST = 0x04   # 到卸件点调整、停稳后，RM 请求 Jetson 开始卸件
    GRIPPER_OPENED = 0x06   # 夹爪已回到最大开合
    PICK_SUCCESS = 0x08     # 夹持及抬升成功，保持载荷，允许带件导航
    PLACE_SUCCESS = 0x09    # RM 卸件复位完成；Jetson 还须核对 Z1 放平
    GRIPPER_RACK_RESET = 0x0A  # 第二层夹爪及齿条均已复位，允许主机继续后半段
    RACK_DONE = 0x31        # 齿条动作完成
    HOME_DONE = 0x36        # 上电回零完成
    LIFT_DONE = 0x37        # 提升动作完成
    LIFT_POS = 0x40         # 提升位置遥测（载荷 4 字节 int32）


class RmCommand(IntEnum):
    """Jetson → RM 板的命令码（帧的 CMD 字段，偏移 2）。"""

    HEARTBEAT = 0x10        # 心跳
    START = 0x20            # 开始指令
    GRIPPER_CLOSE = 0x21    # 夹爪闭合（固件里 5.7 rad）
    GRIPPER_OPEN = 0x22     # 夹爪张开（回 0 rad）
    NEXT_PICK = 0x23        # 仅准备下一次取件，禁止提前改变机构目标
    UNLOAD_ARRIVAL = 0x24   # 卸件区视觉精调且停稳；RM随后返回0x04
    RACK_MOVE = 0x30        # 齿条按固件里的 S_RAD 移动
    RACK_HOME = 0x32        # 齿条回 0 位
    LIFT_UP = 0x33          # 提升 +H
    LIFT_DOWN = 0x34        # DATA为一个LiftDownStage阶段字节
    HOME_ALL = 0x35         # 上电回零（固件决定回哪些轴）
    FAULT = 0x7E            # 故障


class LiftDownStage(IntEnum):
    FIRST_LAYER_TO_BASE = 0x00
    SECOND_LAYER_PRESEAT = 0x01
    SECOND_LAYER_TO_BASE = 0x02


class RmLink(abc.ABC):
    """与 RM 板的串口链路。"""

    @abc.abstractmethod
    def start(self) -> None:
        """注册接收、启动心跳。"""

    @abc.abstractmethod
    def stop(self) -> None:
        """停止心跳。"""

    @abc.abstractmethod
    def send(self, code: int, payload: bytes = b"") -> None:
        """发一条命令。"""

    @abc.abstractmethod
    def wait_for(self, code: int, timeout: Optional[float] = None) -> bool:
        """等某个回报码；超时返回 False。"""

    @abc.abstractmethod
    def lift_position_mm(self) -> Optional[float]:
        """最近一次提升位置遥测（mm）；还没收到或已过期返回 None。"""

    @abc.abstractmethod
    def lift_snapshot(self, *, completed: bool = False):
        """原子位置样本；completed=True 取 0x37 到达时已有的最后一帧位置。"""

    @abc.abstractmethod
    def home_snapshot(self):
        """0x36到达时已有的位置样本；后到0x40不能补作此前归零证明。"""

    def check_health(self) -> None:
        """故障时抛出 CellError；具体链路负责实现。"""

    def prepare(self, *codes: int) -> None:
        """发命令前建立回报边界，清除指定码的旧回报。"""

    def begin_cycle(self) -> None:
        """清除上一轮未处理事件，保留当前有效位置。"""

    def request_fault(self) -> None:
        """请求 RM 停止后续控制输出；送达不代表已执行。"""
        self.send(RmCommand.FAULT)


class Gripper(abc.ABC):
    """夹爪开合（电机 B 在 RM 板 CAN2 上，由固件驱动）。"""

    def set_guard(self, guard) -> None:
        """等待期间调用的健康/取消检查。"""

    @abc.abstractmethod
    def close(self, timeout: Optional[float] = None) -> None:
        """发闭合命令并等 0x02。"""

    @abc.abstractmethod
    def open(self, timeout: Optional[float] = None) -> None:
        """发张开命令并等 0x06。"""


class ArmController(abc.ABC):
    """宇树 Z1 pro。"""

    def set_guard(self, guard) -> None:
        """阻塞运动/到位等待期间调用的外部健康与取消检查。"""

    @abc.abstractmethod
    def connect(self) -> None:
        """连接机械臂。"""

    @abc.abstractmethod
    def move_joints(self, joints_rad: Sequence[float],
                    speed: Optional[float] = None) -> None:
        """关节空间运动（阻塞式命令）。"""

    @abc.abstractmethod
    def stream_joints(self, joints_rad: Sequence[float]) -> None:
        """流式更新关节目标（非阻塞，50 Hz 连续调）。"""

    @abc.abstractmethod
    def current_q(self) -> Sequence[float]:
        """当前 6 个关节角（rad）。"""

    @abc.abstractmethod
    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        """等运动结束；True=正常结束。"""

    @abc.abstractmethod
    def stop(self) -> None:
        """停止机械臂。"""

    def check_health(self) -> None:
        """验证通信和反馈可用，故障时抛 CellError。"""
