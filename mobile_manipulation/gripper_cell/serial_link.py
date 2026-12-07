"""USB CDC 字节流：线程安全发送、及时接收、故障向上层传播。"""
from __future__ import annotations
import logging
import os
import threading
from typing import Callable, Optional
from .errors import DeviceFault

LOG = logging.getLogger(__name__)

class SerialLink:
    def __init__(self, port: str, baud: int = 115200, name: str = "rm") -> None:
        self.port, self.baud, self.name = port, baud, name
        self._serial = None
        self._receiver: Optional[Callable[[bytes], None]] = None
        self._receivers = []
        self._receiver_lock = threading.Lock()
        self._thread = None
        self._running = threading.Event()
        self._write_lock = threading.Lock()
        self._fault: Optional[Exception] = None

    def open(self) -> None:
        if self._serial is not None:
            raise DeviceFault("串口已打开，不能重复 open")
        import serial
        self._fault = None
        self._serial = serial.Serial(
            port=self.port, baudrate=self.baud, bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE, stopbits=serial.STOPBITS_ONE,
            timeout=0.02, write_timeout=0.2,
            **({'exclusive': True} if os.name == 'posix' else {}))
        self._running.set()
        self._thread = threading.Thread(target=self._rx_loop, name="serial-rx-" + self.name, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running.clear()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=0.5)
        with self._write_lock:
            if self._serial is not None:
                self._serial.close()
                self._serial = None

    def set_receiver(self, receiver: Callable[[bytes], None]) -> None:
        """设置本模块接收器，不影响导航代码通过 add_receiver 注册的接收器。"""
        if self._receiver is not None:
            self.remove_receiver(self._receiver)
        self._receiver = receiver
        self.add_receiver(receiver)

    def add_receiver(self, receiver: Callable[[bytes], None]) -> None:
        """同进程广播字节流；接收回调应快速返回，不运行控制算法。"""
        with self._receiver_lock:
            if receiver not in self._receivers:
                self._receivers.append(receiver)

    def remove_receiver(self, receiver: Callable[[bytes], None]) -> None:
        with self._receiver_lock:
            if receiver in self._receivers:
                self._receivers.remove(receiver)

    def check_health(self) -> None:
        if self._fault is not None:
            raise DeviceFault("[%s] USB 串口故障：%s" % (self.name, self._fault)) from self._fault
        if self._serial is None:
            raise DeviceFault("[%s] USB 串口未打开" % self.name)

    def write(self, data: bytes) -> None:
        with self._write_lock:
            self.check_health()
            try:
                written = self._serial.write(data)
                if written != len(data):
                    raise OSError("串口短写：%s/%d" % (written, len(data)))
            except Exception as exc:
                self._fault = exc
                self._running.clear()
                raise DeviceFault("[%s] USB 发送失败：%s" % (self.name, exc)) from exc

    def _rx_loop(self) -> None:
        while self._running.is_set():
            try:
                chunk = self._serial.read(1)
                if chunk:
                    waiting = min(self._serial.in_waiting, 4096)
                    if waiting:
                        chunk += self._serial.read(waiting)
                    with self._receiver_lock:
                        receivers = list(self._receivers)
                    for receiver in receivers:
                        try:
                            receiver(chunk)
                        except Exception:
                            LOG.exception("串口接收回调失败：%r", receiver)
            except Exception as exc:
                if self._running.is_set():
                    self._fault = exc
                    LOG.error("[%s] USB 接收故障：%s", self.name, exc)
                self._running.clear()
                break
