"""真机装配：RM USB 工艺通道与 Z1；允许借用同进程唯一的串口对象。"""
from __future__ import annotations
import logging
from .config import CellConfig
from .errors import CellError

LOG = logging.getLogger(__name__)

class RealCell:
    def __init__(self, cfg: CellConfig, serial_link=None) -> None:
        self.cfg = cfg
        self.serial = serial_link
        self._owns_serial = serial_link is None
        self.rm = self.gripper = self.arm = None
        self._started = False

    def start(self, *, rm_only=False) -> None:
        if self._started:
            raise CellError("RealCell 已启动")
        self.cfg.validate_hardware(include_arm=not rm_only)
        from .gripper import RmGripper
        from .rm_board import RmBoardLink
        from .serial_link import SerialLink
        from .z1_arm import UnitreeZ1Arm
        try:
            if self.serial is None:
                self.serial = SerialLink(self.cfg.rm.port, self.cfg.rm.baud, "rm")
            self.rm = RmBoardLink(self.serial, self.cfg.rm)
            # 在打开串口/接收字节之前注册 RM 解析器。
            self.serial.set_receiver(self.rm._feed)
            if self._owns_serial:
                self.serial.open()
            else:
                self.serial.check_health()
            self.rm.start()
            self.gripper = RmGripper(self.rm, self.cfg)
            if not rm_only:
                self.arm = UnitreeZ1Arm(self.cfg.arm)
                self.arm.connect()
            self._started = True
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """关闭 RM 会话；借用串口归宿主管理，Z1 保持线程继续运行。"""
        if self.arm is not None:
            try:
                self.arm.close()
            except Exception:
                LOG.exception("机械臂上层会话结束失败；未请求失能")
        if self.rm is not None:
            try:
                self.rm.stop()
            except Exception:
                LOG.exception("RM 会话关闭失败")
        if self._owns_serial and self.serial is not None:
            try:
                self.serial.close()
            except Exception:
                LOG.exception("USB 关闭失败")
        self._started = False
