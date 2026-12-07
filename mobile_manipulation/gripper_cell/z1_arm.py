"""Z1 LOWCMD 适配：持续使能、限速流式指令、健康检查及可取消插值。

需要 SDK 额外暴露 communication_ok()，参见 tools/patch_z1_sdk.py。
close() 不结束保持线程，也不切 PASSIVE；宿主进程必须持续运行。
"""
from __future__ import annotations
import importlib
import logging
import math
import os
import sys
import threading
import time
from typing import Optional, Sequence
from .errors import CycleCancelled, DeviceFault, SdkInterfaceError
from .interfaces import ArmController

LOG = logging.getLogger(__name__)

class UnitreeZ1Arm(ArmController):
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._arm = None
        self._np = None
        self._model = None
        self._lock = threading.RLock()
        self._io_lock = threading.Lock()
        self._target = None
        self._sent_q = None
        self._velocity = float(cfg.speed)
        self._running = threading.Event()
        self._thread = None
        self._fault = None
        self._dt = float(cfg.dt)
        self._send_count = 0
        self._last_exchange_t = 0.0
        self._motion_generation = 0
        self._guard = lambda: None

    def set_guard(self, guard) -> None:
        self._guard = guard

    def connect(self) -> None:
        if self._arm is not None:
            raise SdkInterfaceError("机械臂对象已经连接，禁止重复连接")
        if self.cfg.sdk_lib_path:
            path = os.path.expanduser(self.cfg.sdk_lib_path)
            if not os.path.isdir(path):
                raise SdkInterfaceError("SDK 路径不存在：" + path)
            if path not in sys.path:
                sys.path.insert(0, path)
        try:
            import numpy as np
            uai = importlib.import_module(self.cfg.sdk_module)
            cls = getattr(uai, self.cfg.arm_class)
        except (ImportError, AttributeError) as exc:
            raise SdkInterfaceError("Z1 SDK 导入失败，请在 Jetson 编译绑定：%s" % exc) from exc
        self._np = np
        arm = cls(bool(self.cfg.has_gripper))
        # 在改变 FSM 前拒绝无法检查通信状态的绑定版本。
        if not callable(getattr(arm, "communication_ok", None)):
            raise SdkInterfaceError("SDK 缺少 communication_ok；先运行 tools/patch_z1_sdk.py 再重新编译")
        self._arm = arm
        try:
            arm.setFsmLowcmd()
            self._dt = float(arm._ctrlComp.dt)
            if not math.isfinite(self._dt) or self._dt <= 0:
                raise SdkInterfaceError("SDK 控制周期无效")
            self._model = getattr(arm._ctrlComp, "armModel", None)
            q = self._read_q()
            self._validate_joints(q)
            if not bool(arm.communication_ok()):
                raise DeviceFault("Z1 SDK 报告通信不可用，不能开始控制")
            with self._lock:
                self._target = q.copy()
                self._sent_q = q.copy()
            self._last_exchange_t = time.monotonic()
            self._running.set()
            # 非 daemon：正常返回 Python 主线程不能悄悄杀掉机械臂保持。
            self._thread = threading.Thread(target=self._send_loop, name="z1-hold", daemon=False)
            self._thread.start()
        except Exception as exc:
            self._fault = exc
            # 不因初始化错误再向机械臂发送 PASSIVE。
            raise SdkInterfaceError("机械臂初始化失败：%s" % exc) from exc

    def _validate_joints(self, joints) -> None:
        if len(joints) != 6 or any(not math.isfinite(float(v)) or not self.cfg.limits_rad[i][0] <= float(v) <= self.cfg.limits_rad[i][1]
                                   for i, v in enumerate(joints)):
            raise DeviceFault("关节角必须是限位内的 6 个有限数（rad）")

    def _read_q(self):
        q = self._np.array(self._arm.lowstate.getQ(), dtype=float).reshape(6)
        if not self._np.all(self._np.isfinite(q)):
            raise DeviceFault("机械臂反馈包含非有限数")
        return q

    def check_health(self) -> None:
        if self._fault is not None:
            raise DeviceFault("Z1 控制故障：%s" % self._fault) from self._fault
        if self._arm is None or not self._running.is_set():
            raise DeviceFault("Z1 控制线程未运行")
        if time.monotonic() - self._last_exchange_t > self.cfg.feedback_stale_s:
            raise DeviceFault("Z1 控制交换超时；禁止用旧反馈继续运动")
        if not self._io_lock.acquire(timeout=self.cfg.feedback_stale_s):
            raise DeviceFault("Z1 SDK 调用阻塞，无法确认反馈")
        try:
            if not bool(self._arm.communication_ok()):
                raise DeviceFault("Z1 SDK 报告通信/反馈不可用")
        finally:
            self._io_lock.release()

    def current_q(self):
        self.check_health()
        with self._io_lock:
            return [float(v) for v in self._read_q()]

    def state_name(self):
        self.check_health()
        return str(self._arm.getCurrentState()).split(".")[-1]

    def sent_frames(self):
        return self._send_count

    def _send_loop(self) -> None:
        np = self._np
        period = self._dt
        next_t = time.monotonic()
        try:
            prev = self._read_q() if self._sent_q is None else self._sent_q.copy()
            while self._running.is_set():
                with self._lock:
                    target = self._target.copy()
                    velocity = self._velocity
                    # 所有目标（包括 50 Hz 跟随）在 500 Hz 上连续插值。
                    q = prev + np.clip(target - prev, -velocity * period, velocity * period)
                    qd = (q - prev) / period
                    self._sent_q = q.copy()
                tau = np.zeros(6)
                if self.cfg.use_inverse_dynamics:
                    if self._model is None:
                        raise DeviceFault("缺少逆动力学模型，禁止悄悄退回零前馈力矩")
                    tau = self._model.inverseDynamics(q, qd, np.zeros(6), np.zeros(6))
                    if not np.all(np.isfinite(tau)):
                        raise DeviceFault("逆动力学输出非有限力矩")
                with self._io_lock:
                    self._arm.setArmCmd(q, qd, tau)
                    self._arm.sendRecv()
                    if not bool(self._arm.communication_ok()):
                        raise DeviceFault("SDK 报告 Z1 通信中断")
                    self._read_q()
                self._last_exchange_t = time.monotonic()
                self._send_count += 1
                prev = q
                next_t += period
                delay = next_t - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    next_t = time.monotonic()
        except Exception as exc:
            self._fault = exc
            self._running.clear()
            LOG.error("机械臂控制故障；不能保证保持或回位：%s", exc)

    def move_joints(self, joints_rad: Sequence[float], speed: Optional[float] = None) -> None:
        self._guard()
        self.check_health()
        self._validate_joints(joints_rad)
        vel = self.cfg.speed if speed is None else speed
        if not math.isfinite(vel) or vel <= 0 or vel > self.cfg.speed:
            raise DeviceFault("关节速度必须为正且不超过配置速度")
        np = self._np
        start = np.array(self.current_q(), dtype=float)
        target = np.array(joints_rad, dtype=float)
        delta = target - start
        duration = max(float(np.max(np.abs(delta))) / vel, 3 * self._dt)
        with self._lock:
            generation = self._motion_generation
            self._velocity = vel
        t0 = time.monotonic()
        while True:
            self._guard()
            self.check_health()
            ratio = min(1.0, (time.monotonic() - t0) / duration)
            with self._lock:
                if generation != self._motion_generation:
                    raise CycleCancelled("关节插值已取消")
                self._target = start + delta * ratio
            if ratio >= 1:
                return
            time.sleep(self._dt)

    def stream_joints(self, joints_rad: Sequence[float]) -> None:
        self.check_health()
        self._validate_joints(joints_rad)
        with self._lock:
            self._velocity = self.cfg.speed
            self._target = self._np.array(joints_rad, dtype=float)

    def wait_idle(self, timeout: Optional[float] = None, tol_rad: float = 0.02) -> bool:
        deadline = time.monotonic() + (self.cfg.timeout if timeout is None else timeout)
        while True:
            self._guard()
            self.check_health()
            with self._lock:
                target = self._target.copy()
            q = self.current_q()
            if float(self._np.max(self._np.abs(self._np.array(q) - target))) <= tol_rad:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def stop(self) -> None:
        # 先使进行中的插值失效，随后冻结目标；取消不依赖旧插值自然结束。
        with self._lock:
            self._motion_generation += 1
        self.check_health()
        q = self.current_q()
        with self._lock:
            self._target = self._np.array(q, dtype=float)
            self._velocity = self.cfg.speed

    def close(self) -> None:
        """结束上层使用时保留使能；不停止控制线程、不发送 PASSIVE。"""
        if self._running.is_set():
            LOG.info("Z1 保持控制继续运行，宿主进程必须保持存活")

    def hold_forever(self) -> None:
        while True:
            self.check_health()
            time.sleep(0.1)
