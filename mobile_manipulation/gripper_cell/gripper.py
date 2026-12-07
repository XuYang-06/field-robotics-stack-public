# -*- coding: utf-8 -*-
"""gripper.py —— 夹爪开合（电机 B 挂在 RM 板 CAN2 上，由 RM 板固件驱动）。

控制分工：
    Jetson 只通过串口给 RM 板发命令：
        0x21 闭合  → RM 板驱动电机 B 正转 5.7 rad → 回 0x02
        0x22 张开  → RM 板驱动电机 B 回到 0 rad  → 回 0x06
    Jetson 这边不做角度换算、不做回零（这些都在 RM 固件里）。

为什么这样：
    电机 B 物理上接在 RM C 型板的 CAN2 接口，Jetson 没有直接连到这条总线，
    电机 A/B 都只能“发命令 + 等回报”，转动量在 RM 固件执行。
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from .errors import SignalTimeout
from .interfaces import Gripper, RmCommand, RmLink, RmSignal

LOG = logging.getLogger(__name__)


class RmGripper(Gripper):
    """通过 RM 板控制夹爪。"""

    def __init__(self, rm: RmLink, cfg, name: str = "夹爪") -> None:
        """保存串口链路和超时配置。

        参数：
            rm   RM 板链路（实现了 RmLink 接口）
            cfg  config.CellConfig（用 cfg.rm.gripper_timeout_s）
            name 日志名
        """
        self.rm = rm
        self.cfg = cfg
        self.name = name
        self._guard = self.rm.check_health

    def set_guard(self, guard) -> None:
        """协同器注入健康/取消检查，避免等待夹爪时漏掉机械臂故障。"""
        self._guard = guard

    def _wait_signal(self, code, timeout) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            self._guard()
            remain = max(0.0, deadline - time.monotonic())
            if self.rm.wait_for(code, min(0.02, remain)):
                self._guard()
                return True
            if time.monotonic() >= deadline:
                return False

    # ------------------------------------------------------------------ #
    def close(self, timeout: Optional[float] = None) -> None:
        """发闭合命令，等 RM 板回“闭合到位”。

        参数：
            timeout 等回报的超时（s），None 用配置值
        异常：
            SignalTimeout 超时没收到 0x02
        """
        timeout = self.cfg.rm.gripper_timeout_s if timeout is None else timeout
        LOG.info("[%s] 发送闭合命令（0x%02X），等 0x%02X，超时 %.1f s",
                 self.name, int(RmCommand.GRIPPER_CLOSE),
                 int(RmSignal.GRIPPER_CLOSED), timeout)

        self._guard()
        self.rm.prepare(RmSignal.GRIPPER_CLOSED)
        self.rm.send(RmCommand.GRIPPER_CLOSE)
        if not self._wait_signal(RmSignal.GRIPPER_CLOSED, timeout):
            raise SignalTimeout("[%s] %.1f 秒内没收到“夹爪闭合到位”（0x02），"
                                "检查 RM 板固件与电机 B" % (self.name, timeout))
        LOG.info("[%s] 已闭合到位", self.name)

    # ------------------------------------------------------------------ #
    def open(self, timeout: Optional[float] = None) -> None:
        """发张开命令，等 RM 板回“已回到最大开合”。

        参数：
            timeout 等回报的超时（s）
        异常：
            SignalTimeout 超时没收到 0x06
        """
        timeout = self.cfg.rm.gripper_timeout_s if timeout is None else timeout
        LOG.info("[%s] 发送张开命令（0x%02X），等 0x%02X，超时 %.1f s",
                 self.name, int(RmCommand.GRIPPER_OPEN),
                 int(RmSignal.GRIPPER_OPENED), timeout)

        self._guard()
        self.rm.prepare(RmSignal.GRIPPER_OPENED)
        self.rm.send(RmCommand.GRIPPER_OPEN)
        if not self._wait_signal(RmSignal.GRIPPER_OPENED, timeout):
            raise SignalTimeout("[%s] %.1f 秒内没收到“夹爪已回到最大开合”（0x06），"
                                "检查 RM 板固件与电机 B" % (self.name, timeout))
        LOG.info("[%s] 已回到最大开合", self.name)
