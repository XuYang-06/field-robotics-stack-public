"""One serial owner; demultiplex verified A6/32-byte and AA55 frames."""
import logging
import threading
from gripper_cell.errors import DeviceFault
from gripper_cell.rm_board import MAX_DATA, crc16_modbus
from .upstream import wheel_protocol

LOG = logging.getLogger(__name__)


def resolve_port(selection,ports=None):
    """Retain the original bridge's STM32 VID/PID auto-discovery."""
    if not isinstance(selection,str) or not selection.strip():
        raise DeviceFault('USB串口名不能为空')
    if selection.lower()!='auto':
        return selection
    if ports is None:
        from serial.tools import list_ports
        ports=list_ports.comports()
    protocol=wheel_protocol()
    matches=[item.device for item in ports if item.vid==protocol.STM32_USB_VID and item.pid==protocol.STM32_USB_PID]
    if len(matches)!=1:
        raise DeviceFault('需要唯一STM32 USB CDC 0483:5740，发现：'+(', '.join(matches) or '无'))
    return matches[0]


class DualFrameDecoder:
    def __init__(self, receive):
        self.receive = receive
        self.buffer = bytearray()
        self.lock = threading.Lock()
        self.crc_failures = 0
        self.rx_bytes = 0

    def feed(self, data):
        packets = []
        with self.lock:
            self.rx_bytes += len(data)
            self.buffer.extend(data)
            while self.buffer:
                if self.buffer[0] == 0xAA:
                    if len(self.buffer) < 2:
                        break
                    if self.buffer[1] != 0x55:
                        del self.buffer[0]
                        continue
                    if len(self.buffer) < 4:
                        break
                    size = self.buffer[3]
                    if size > MAX_DATA:
                        del self.buffer[0]
                        continue
                    size += 6
                    kind = 'rm'
                elif self.buffer[0] == 0xA6:
                    size, kind = 32, 'wheel'
                else:
                    del self.buffer[0]
                    continue
                if len(self.buffer) < size:
                    break
                frame = bytes(self.buffer[:size])
                valid = (crc16_modbus(frame[2:-2]) == int.from_bytes(frame[-2:], 'big')
                         if kind == 'rm' else
                         wheel_protocol().crc16_mcrf4xx(frame[:-2]) == int.from_bytes(frame[-2:], 'little'))
                if not valid:
                    self.crc_failures += 1
                    del self.buffer[0]
                    continue
                del self.buffer[:size]
                packets.append((kind, frame))
        for kind, frame in packets:
            self.receive(kind, frame)


class _RmChannel:
    def __init__(self, owner):
        self.owner = owner
        self.receivers = []
        self.receiver = None
        self.lock = threading.Lock()

    def set_receiver(self, receiver):
        with self.lock:
            if self.receiver in self.receivers:
                self.receivers.remove(self.receiver)
            self.receiver = receiver
            if receiver not in self.receivers:
                self.receivers.append(receiver)

    def remove_receiver(self, receiver):
        with self.lock:
            if receiver in self.receivers:
                self.receivers.remove(receiver)

    def dispatch(self, frame):
        with self.lock:
            receivers = list(self.receivers)
        for receive in receivers:
            receive(frame)

    def check_health(self):
        self.owner.check_health()

    def write(self, frame):
        self.owner.check_health()
        self.owner.serial.write(frame)


class SharedUsb:
    """Borrowed by CellController; only this object owns the physical serial."""
    def __init__(self, serial):
        self.serial = serial
        self.rm_channel = _RmChannel(self)
        self.decoder = DualFrameDecoder(self._receive)
        self.rx_wheel_frames = 0
        self.rx_rm_frames = 0
        self.tx_wheel_frames = 0
        self.fault = None
        self.started = False

    def start(self):
        if self.started:
            raise DeviceFault('共享USB已启动')
        self.serial.add_receiver(self.decoder.feed)
        try:
            self.serial.open()
        except Exception:
            self.serial.remove_receiver(self.decoder.feed)
            raise
        self.started = True

    def _receive(self, kind, frame):
        if kind == 'wheel':
            self.rx_wheel_frames += 1
        else:
            self.rx_rm_frames += 1
            try:
                self.rm_channel.dispatch(frame)
            except Exception as exc:
                self.fault = exc
                LOG.exception('RM回报分发失败')

    def check_health(self):
        if self.fault is not None:
            raise DeviceFault('共享USB接收分发故障：%s' % self.fault) from self.fault
        self.serial.check_health()

    def send_velocity(self, raw_turn, raw_drive):
        self.check_health()
        self.serial.write(wheel_protocol().build_velocity_frame(raw_turn, raw_drive))
        self.tx_wheel_frames += 1

    def close(self):
        self.serial.remove_receiver(self.decoder.feed)
        self.serial.close()
        self.started = False
