"""同进程搬运接口：initialize → 空载导航 → pick → 带件导航 → place。"""
from __future__ import annotations
import threading
import time
from typing import Optional
from .config import CellConfig
from .coordinator import CellCoordinator, CellPhase, CycleResult
from .errors import CellError
from .interfaces import RmSignal

class CellController:
    def __init__(self, cfg: Optional[CellConfig] = None, *, serial_link=None) -> None:
        self.cfg = cfg or CellConfig()
        self._serial_link = serial_link
        self._cell = None
        self.rm = self.gripper = self.arm = None
        self._open = False
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._coordinator = None
        self._running = False
        self._last_result = None
        self._generation = 0
        self._outcomes = {}
        self._navigation_active = False
        self._navigation_q = None
        self._navigation_lift = None
        self._simulation = False

    @classmethod
    def simulated(cls, cfg=None, *, scale=0.05):
        """独立复制仿真配置，使用相同阶段/导航 API，不打开真实设备。"""
        from copy import deepcopy
        from .sim import build_sim_cell
        sim_cfg = deepcopy(cfg) if cfg is not None else CellConfig()
        rm, gripper, arm = build_sim_cell(sim_cfg, scale=scale)
        problems = sim_cfg.check()
        if problems:
            rm.stop()
            raise CellError("；".join(problems))
        cell = cls(sim_cfg)
        cell.rm, cell.gripper, cell.arm = rm, gripper, arm
        cell._coordinator = CellCoordinator(sim_cfg, rm, gripper, arm)
        cell._simulation = True
        cell._open = True
        return cell

    @property
    def phase(self):
        with self._lock:
            return self._coordinator.phase if self._coordinator is not None else CellPhase.UNINITIALIZED

    @property
    def last_result(self):
        with self._lock:
            return self._last_result

    def open(self) -> None:
        """只建立通信；上电动作由 initialize 显式执行，完成后才允许导航。"""
        from .real_cell import RealCell
        with self._lock:
            if self._open or self._cell is not None:
                raise CellError("控制器已打开/用过；禁止重复连接同一机械臂")
            self.cfg.validate_hardware()
            cell = RealCell(self.cfg, self._serial_link)
            try:
                cell.start()
                co = CellCoordinator(self.cfg, cell.rm, cell.gripper, cell.arm)
            except Exception:
                cell.close()
                raise
            self._cell = cell
            self.rm, self.gripper, self.arm = cell.rm, cell.gripper, cell.arm
            self._coordinator = co
            self._open = True

    def initialize(self, *, vehicle_stationary: bool = False):
        """上电后执行一次：固定放平、夹爪最大开合、齿条及提升初始位。"""
        return self._run_operation("initialize", vehicle_stationary)

    def pick(self, *, vehicle_stationary: bool = False):
        """取件点停稳后：平移、夹持、机械臂到 P1、协同提升、等第一次 0x08。"""
        return self._run_operation("pick", vehicle_stationary)

    def place(self, *, vehicle_stationary: bool = False):
        """等 0x04、停顿 t3、同步下降、松爪、齿条复位、放平、等 0x09，再发准备指令 0x23。"""
        return self._run_operation("place", vehicle_stationary)

    def place_stacked(self, *, vehicle_stationary: bool = False):
        """第二层：跟随首段→放平→0x22/0x32/0x0A→提升独自回基准。"""
        if not self._simulation and self.cfg.rm.stack_first_descent_confirmed is not True:
            raise CellError("第二层首段下降量尚未现场确认，禁止真机执行")
        return self._run_operation("place_stacked",vehicle_stationary)

    def _run_operation(self, operation, vehicle_stationary):
        with self._changed:
            self._require_open()
            if self._running or self._navigation_active:
                raise CellError("导航与机构协同不能同时进行")
            if vehicle_stationary is not True:
                raise CellError("上层必须确认小车已停稳：vehicle_stationary=True")
            allowed = {
                "initialize": (CellPhase.UNINITIALIZED, CellPhase.FAULT),
                "pick": (CellPhase.READY_EMPTY,),
                "place": (CellPhase.READY_LOADED,),
                "place_stacked": (CellPhase.READY_LOADED,),
            }
            if self.phase not in allowed[operation]:
                raise CellError("%s 不能在 %s 执行" % (operation, self.phase.value))
            if operation == "initialize" and self._coordinator._load_may_be_held:
                raise CellError("可能仍夹持工件，禁止自动初始化；等待人工处置")
            if self._simulation:
                problems = self.cfg.check()
                if problems:
                    raise CellError("；".join(problems))
            else:
                self.cfg.validate_hardware()
            self._coordinator.prepare_operation()
            self._running = True
            self._generation += 1
            generation = self._generation
            self._last_result = None
            co = self._coordinator
            self._changed.notify_all()
        result = None
        try:
            result = getattr(co, operation)()
            return result
        finally:
            with self._changed:
                self._last_result = result
                self._outcomes[generation] = bool(result is not None and result.ok)
                self._running = False
                self._changed.notify_all()

    def wait_success(self, timeout: Optional[float] = None) -> bool:
        """观察当前操作结果。取件成功不表示已卸件；请同时查看 operation/phase。"""
        timeout = self.cfg.rm.success_timeout_s if timeout is None else timeout
        deadline = time.monotonic() + timeout
        with self._changed:
            self._require_open()
            if not self._running and self._last_result is not None:
                return self._last_result.ok
            wanted = self._generation if self._running else self._generation + 1
            while wanted not in self._outcomes:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not self._open:
                    return False
                self._changed.wait(min(0.05, remaining))
            return self._outcomes[wanted]

    def abort(self) -> None:
        """取消当前操作；带件时冻结姿态，不自动松爪、下降或回放平。"""
        with self._lock:
            self._require_open()
            if self._running:
                self._coordinator.abort()
            else:
                error = self._coordinator.hold_loaded_fault()
                self._last_result = CycleResult(False, 0, error="保持并等待人工处置",
                    holding=error is None, recovery_error=error, operation="abort",
                    phase=CellPhase.FAULT, load_may_be_held=self._coordinator._load_may_be_held)

    def wait_finished(self, timeout: Optional[float] = None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while self._running:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._changed.wait(0.05 if remaining is None else min(0.05, remaining))
            return self._last_result

    def close(self) -> None:
        """关闭本模块会话不触发运动；带件、导航或协同中禁止关闭。"""
        with self._changed:
            if self._running or self._navigation_active:
                raise CellError("先停止导航/协同，不能直接关闭")
            if not self._open:
                return
            if self._coordinator._load_may_be_held:
                raise CellError("可能仍夹持工件，禁止结束保持会话；需人工处置")
            if self._cell is not None:
                self._cell.close()
            elif self._simulation:
                self.rm.stop()
                self.arm.close()
            self._open = False
            self._changed.notify_all()

    def lift_position_mm(self):
        self._require_open()
        return self.rm.lift_position_mm()

    def begin_navigation(self) -> None:
        """初始化后或取/卸件成功后导航；仅记录状态，不触发任何机构复位。"""
        with self._lock:
            self._require_open()
            if self._running or self._navigation_active:
                raise CellError("协同/导航模式尚未结束")
            if self.phase not in (CellPhase.READY_EMPTY, CellPhase.READY_LOADED):
                raise CellError("初始化或当前操作未成功，禁止导航")
            self.rm.check_health()
            self.arm.check_health()
            if not self.arm.wait_idle(self.cfg.arm.timeout):
                raise CellError("机械臂尚未停稳，不能进入导航")
            q = self.arm.current_q()
            pos = self.rm.lift_position_mm()
            if pos is None:
                raise CellError("缺少提升位置上报，不能确认保持状态")
            if self.phase == CellPhase.READY_LOADED:
                # 清掉取件点的旧请求；保留本次带件导航结束附近到达的请求。
                self.rm.prepare(RmSignal.UNLOAD_REQUEST)
            self._navigation_q = list(q)
            self._navigation_lift = pos
            self._navigation_active = True

    def end_navigation(self, *, vehicle_stationary: bool = False) -> None:
        with self._lock:
            self._require_open()
            if vehicle_stationary is not True:
                raise CellError("确认小车已停稳后才能结束导航模式")
            # 直接使用 API 的导航代码也不能跳过最后一次保持检查。
            self.check_health()
            self._navigation_active = False
            self._navigation_q = self._navigation_lift = None

    def check_health(self) -> None:
        """外部导航循环持续调用；异常时由轮子代码立即停车，机构保持并锁存故障。"""
        with self._lock:
            self._require_open()
            try:
                self.rm.check_health()
                self.arm.check_health()
                if self._navigation_active:
                    pos = self.rm.lift_position_mm()
                    if pos is None:
                        raise CellError("导航保持期间提升位置上报缺失或过期")
                    if abs(pos - self._navigation_lift) > self.cfg.rm.lift_position_tolerance_mm:
                        raise CellError("导航保持期间提升位置发生变化")
                    if any(abs(a-b) > 0.02 for a,b in zip(self.arm.current_q(), self._navigation_q)):
                        raise CellError("导航保持期间机械臂关节发生变化")
            except CellError:
                if self._running:
                    self._coordinator.abort()
                else:
                    self._coordinator.hold_loaded_fault()
                raise

    def _require_open(self):
        if not self._open:
            raise CellError("CellController 尚未 open")
