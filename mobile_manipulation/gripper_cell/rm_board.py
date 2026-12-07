"""RM USB 协议：AA55 | CMD | LEN | DATA | CRC_H | CRC_L。

CRC16/MODBUS 覆盖 CMD+LEN+DATA；DATA 最多 16 字节。
0x40 为 int32 小端累计脉冲数，静止/运动均 20～50 Hz，最终位置先于 0x37。
电机转动量只在 RM 固件执行，Jetson 不生成 CAN/PWM 控制量。
"""
from __future__ import annotations
import logging
import struct
import threading
import time
from typing import Dict, Optional
from .errors import CellError, CycleCancelled, DeviceFault
from .interfaces import RmCommand, RmLink, RmSignal

LOG = logging.getLogger(__name__)
HEAD = b"\xAA\x55"
MAX_DATA = 16

def crc16_modbus(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc & 0xFFFF

def build_frame(cmd: int, payload: bytes = b"") -> bytes:
    if not isinstance(cmd, int) or not 0 <= cmd <= 255:
        raise CellError("命令码必须在 0～255 内")
    if not isinstance(payload, bytes) or len(payload) > MAX_DATA:
        raise CellError("单帧 DATA 必须是最多 16 字节的 bytes")
    body = bytes([cmd, len(payload)]) + payload
    return HEAD + body + crc16_modbus(body).to_bytes(2, "big")

class RmBoardLink(RmLink):
    def __init__(self, link, cfg, name: str = "rm") -> None:
        self.link, self.cfg, self.name = link, cfg, name
        self._cond = threading.Condition()
        self._events: Dict[int, int] = {}
        self._buf = bytearray()
        self._feed_lock = threading.Lock()
        self._lift_pos_mm = None
        self._lift_pos_t = 0.0
        self._lift_sequence = 0
        self._lift_done_sequence = 0
        self._lift_done_snapshot = (None, 0.0, 0)
        self._home_done_snapshot = (None, 0.0, 0)
        self._running = threading.Event()
        self._shutdown = threading.Event()
        self._hb_thread = None
        self._fault = None
        self._inhibited = False
        self._stopped = False
        self._command_lock = threading.RLock()

    def start(self) -> None:
        if self._running.is_set():
            raise DeviceFault("RM 链路已启动")
        self.link.set_receiver(self._feed)
        self._stopped = False
        self._shutdown.clear()
        self._running.set()
        if self.cfg.heartbeat_s > 0:
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, name="rm-heartbeat", daemon=True)
            self._hb_thread.start()

    def stop(self) -> None:
        self._stopped = True
        self.link.remove_receiver(self._feed)
        self._running.clear()
        self._shutdown.set()
        with self._cond:
            self._cond.notify_all()
        if self._hb_thread is not None:
            self._hb_thread.join(timeout=0.5)

    def check_health(self) -> None:
        if self._fault is not None:
            raise DeviceFault("RM 链路故障：%s" % self._fault) from self._fault
        if self._stopped:
            raise DeviceFault("RM 链路已关闭")
        self.link.check_health()

    def begin_cycle(self) -> None:
        if not self._running.is_set() and self._hb_thread is not None:
            self._hb_thread.join(timeout=0.5)
            if self._hb_thread.is_alive():
                raise DeviceFault("上一轮心跳线程尚未退出，禁止重启会话")
        with self._command_lock:
            self.check_health()
            self.clear()
            self._inhibited = False
            if not self._running.is_set():
                self.start()

    def prepare(self, *codes: int) -> None:
        # 必须在 send 前调用；不能在 wait 前清空，以免丢掉快速回报。
        with self._cond:
            for code in codes:
                self._events.pop(int(code), None)

    def send(self, code: int, payload: bytes = b"") -> None:
        with self._command_lock:
            self.check_health()
            if self._inhibited and int(code) not in (RmCommand.FAULT, RmCommand.HEARTBEAT):
                raise CycleCancelled("RM 工艺命令已锁定，需显式开始新一轮")
            self.link.write(build_frame(int(code), payload))

    def request_fault(self) -> None:
        with self._command_lock:
            self._inhibited = True
            self._running.clear()
            self._shutdown.set()
            self.link.write(build_frame(RmCommand.FAULT))

    def _feed(self, chunk: bytes) -> None:
        with self._feed_lock:
            self._parse(chunk)

    def _parse(self, chunk: bytes) -> None:
        self._buf.extend(chunk)
        while True:
            idx = self._buf.find(HEAD)
            if idx < 0:
                self._buf[:] = b"\xAA" if self._buf.endswith(b"\xAA") else b""
                return
            if idx:
                del self._buf[:idx]
            if len(self._buf) < 4:
                return
            length = self._buf[3]
            if length > MAX_DATA:
                del self._buf[0]
                continue
            total = 6 + length
            if len(self._buf) < total:
                return
            frame = bytes(self._buf[:total])
            if crc16_modbus(frame[2:-2]) != int.from_bytes(frame[-2:], "big"):
                del self._buf[0]
                continue
            del self._buf[:total]
            self._handle(frame[2], frame[4:-2])

    def _handle(self, code: int, payload: bytes) -> None:
        try:
            signal = RmSignal(code)
        except ValueError:
            return
        with self._cond:
            if signal == RmSignal.LIFT_POS:
                if len(payload) != 4:
                    return
                self._lift_pos_mm = struct.unpack("<i", payload)[0] * self.cfg.lift_pos_scale
                self._lift_pos_t = time.monotonic()
                self._lift_sequence += 1
            elif not payload:
                self._events[code] = self._events.get(code, 0) + 1
                if signal == RmSignal.LIFT_DONE:
                    self._lift_done_sequence = self._lift_sequence
                    self._lift_done_snapshot = (self._lift_pos_mm, self._lift_pos_t, self._lift_sequence)
                elif signal == RmSignal.HOME_DONE:
                    self._home_done_snapshot = (self._lift_pos_mm, self._lift_pos_t, self._lift_sequence)
            self._cond.notify_all()

    def wait_for(self, code: int, timeout: Optional[float] = None) -> bool:
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while True:
                self.check_health()
                if self._inhibited:
                    raise CycleCancelled("RM 本轮已取消")
                if self._events.get(int(code), 0):
                    self._events[int(code)] -= 1
                    return True
                remain = None if deadline is None else deadline - time.monotonic()
                if remain is not None and remain <= 0:
                    return False
                self._cond.wait(0.02 if remain is None else min(0.02, remain))

    def pending(self) -> Dict[int, int]:
        with self._cond:
            return dict(self._events)

    def clear(self) -> None:
        with self._cond:
            self._events.clear()

    def lift_position_mm(self) -> Optional[float]:
        return self.lift_snapshot()[0]

    def lift_snapshot(self, *, completed=False):
        """原子读取 (位置mm, 接收时刻, 帧序号)，序号不是固件事务 ID。"""
        self.check_health()
        with self._cond:
            pos, stamp, sequence = self._lift_done_snapshot if completed else (
                self._lift_pos_mm, self._lift_pos_t, self._lift_sequence)
            if time.monotonic() - stamp > self.cfg.lift_pos_stale_s:
                pos = None
            return pos, stamp, sequence

    def _heartbeat_loop(self) -> None:
        while self._running.is_set():
            try:
                self.send(RmCommand.HEARTBEAT)
            except Exception as exc:
                self._fault = exc
                self._running.clear()
                with self._cond:
                    self._cond.notify_all()
                break
            self._shutdown.wait(self.cfg.heartbeat_s)

    def home_snapshot(self):
        self.check_health()
        with self._cond:
            pos, stamp, sequence = self._home_done_snapshot
            if time.monotonic() - stamp > self.cfg.lift_pos_stale_s:
                pos = None
            return pos, stamp, sequence
