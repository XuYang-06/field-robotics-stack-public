"""搬运状态机：上电初始化→空载导航→取件抬升→带件导航→卸件复位。"""
from __future__ import annotations
import logging
import math
import threading
import time
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from .config import CellConfig
from .errors import CellError, ConfigError, CycleCancelled, MotionTimeout, SignalTimeout
from .interfaces import RmCommand, RmSignal, LiftDownStage

LOG = logging.getLogger(__name__)

class CellPhase(str, Enum):
    """阶段跨两段导航持久保存，不将带件运输作为协同暂停。"""
    UNINITIALIZED = "UNINITIALIZED"
    READY_EMPTY = "READY_EMPTY"
    READY_LOADED = "READY_LOADED"
    FAULT = "FAULT"

@dataclass
class CycleResult:
    ok: bool
    elapsed_s: float
    timeline: List[Tuple[float, str, str]] = field(default_factory=list)
    error: Optional[str] = None
    arm_home: bool = False
    holding: bool = False
    recovery_error: Optional[str] = None
    operation: str = ""
    phase: CellPhase = CellPhase.UNINITIALIZED
    load_may_be_held: bool = False
    next_pick_requested: bool = False  # 仅表示请求写出，没有 RM 准备完成 ACK

class CellCoordinator:
    # 仅作 IK 数值种子；不是现场放平位。
    HOME_SEED = (0.0, 0.6, -1.2, 0.0, 0.6, 0.0)

    def __init__(self, cfg, rm, gripper, arm) -> None:
        self.cfg, self.rm, self.gripper, self.arm = cfg, rm, gripper, arm
        self.kin = cfg.kinematics()
        self._q = None
        self._home_q = None
        self._cancel = threading.Event()
        self._run_lock = threading.Lock()
        self._origin = time.monotonic()
        self._timeline = []
        self._arm_home = False
        self._lift_top_z = None
        self._lift_top_pos = None
        self._lift_bottom_pos = None
        self._last_lift_position = None
        self._tracking_lift = False
        self.phase = CellPhase.UNINITIALIZED
        self._load_may_be_held = False
        self._operation = ""
        self._next_pick_requested = False
        self.gripper.set_guard(self._check_active)
        self.arm.set_guard(self._check_active)

    def initialize(self) -> CycleResult:
        if self._load_may_be_held:
            raise CellError("可能仍夹持工件，禁止通过初始化自动松爪/回零")
        return self._execute("initialize", (CellPhase.UNINITIALIZED, CellPhase.FAULT),
                             CellPhase.READY_EMPTY, (self._step_home_prepare,))

    def pick(self) -> CycleResult:
        return self._execute("pick", (CellPhase.READY_EMPTY,), CellPhase.READY_LOADED,
                             (self._step_rack_move, self._step_gripper_close,
                              self._step_arm_to_p1, self._step_lift_up,
                              self._step_wait_pick_success))

    def place(self) -> CycleResult:
        steps = (self._step_wait_unload_request, self._step_lower, self._step_release, self._step_rack_home,
                 self._step_arm_home, self._step_wait_place_success,
                 self._step_request_next_pick)
        return self._execute("place", (CellPhase.READY_LOADED,), CellPhase.READY_EMPTY, steps)

    def place_stacked(self) -> CycleResult:
        distance=self.cfg.rm.stack_first_descent_mm
        if (isinstance(distance,bool) or not isinstance(distance,(int,float)) or
                not math.isfinite(distance) or not 0<distance<self.cfg.rm.lift_height_mm):
            raise ConfigError("第二层首段下降量必须大于0且小于提升量")
        if not self.cfg._simulation_only and self.cfg.rm.stack_first_descent_confirmed is not True:
            raise ConfigError("第二层首段下降量仍为暂定，禁止真机执行")
        steps=(self._step_wait_unload_request,self._step_stack_lower_first,
               self._step_stack_arm_clear,self._step_stack_release,self._step_rack_home,self._step_stack_wait_reset,
               self._step_stack_lower_empty,
               self._step_wait_place_success,self._step_request_next_pick)
        return self._execute("place_stacked",(CellPhase.READY_LOADED,),CellPhase.READY_EMPTY,steps)

    def _execute(self, operation, expected_phases, success_phase, steps) -> CycleResult:
        if not self._run_lock.acquire(blocking=False):
            raise CellError("本协调器已有运行中的流程")
        if self.phase not in expected_phases:
            self._run_lock.release()
            raise CellError("%s 不能在 %s 阶段执行" % (operation, self.phase.value))
        self._origin = time.monotonic()
        self._timeline = []
        self._operation = operation
        self._next_pick_requested = False
        self._enter("START", operation)
        try:
            problems = self.cfg.check()
            if problems:
                raise ConfigError("；".join(problems))
            self._capture_home_pose()
            self._check_cancel()
            if operation == "initialize":
                # 显式空载重新初始化时，旧位置不能阻止 RM 重新建立原点。
                self._last_lift_position = None
                self.rm.begin_cycle()
            # 只清理本阶段的成功信号，保留跨导航的机构状态。
            self.rm.prepare(RmSignal.PICK_SUCCESS, RmSignal.PLACE_SUCCESS)
            if operation == "pick":
                self.rm.prepare(RmSignal.UNLOAD_REQUEST)
            for step in steps:
                self._check_active()
                step()
                self._check_active()
            self.phase = success_phase
            self._enter("FINISHED", "%s 完成，%s，保持最后状态" % (operation, self.phase.value))
            return CycleResult(True, self._elapsed(), list(self._timeline),
                               arm_home=self._arm_home, holding=True, operation=operation,
                               phase=self.phase, load_may_be_held=self._load_may_be_held,
                               next_pick_requested=self._next_pick_requested)
        except (Exception, KeyboardInterrupt) as exc:
            self._enter("ABORTED", str(exc) or "用户中断")
            self.phase = CellPhase.FAULT
            if self._load_may_be_held:
                recovery_error = self.hold_loaded_fault()
            else:
                recovery_error = self.recover_to_home()
            error = str(exc) or "用户中断"
            if recovery_error:
                error += "；回位未完成：" + recovery_error
            return CycleResult(False, self._elapsed(), list(self._timeline), error,
                               self._arm_home, recovery_error is None, recovery_error,
                               operation, self.phase, self._load_may_be_held)
        finally:
            self._run_lock.release()

    def abort(self) -> None:
        """跨线程取消；带件时保持并报错，空载才允许受控回放平。"""
        self._cancel.set()
        self._request_rm_stop()
        try:
            self.arm.stop()
        except Exception:
            LOG.exception("取消时机械臂停止失败")

    def prepare_operation(self) -> None:
        """由持有调度锁的上层在公布新操作前调用，不在运行入口清除取消。"""
        if self._run_lock.locked():
            raise CellError("操作运行中，禁止重置取消状态")
        self._cancel.clear()

    def hold_loaded_fault(self) -> Optional[str]:
        """可能带件时禁止自动松爪、下降、回零或回放平。"""
        self.phase = CellPhase.FAULT
        self._request_rm_stop()
        try:
            self.arm.check_health()
            self.arm.stop()
            self._enter("HOLDING_LOAD_FAULT", "保持当前姿态，等待人工处置；不自动松爪/回放平")
            return None
        except Exception as exc:
            self._enter("HOLD_UNAVAILABLE", "通信/反馈不可用，不能保证姿态保持：%s" % exc)
            return str(exc)

    def _request_rm_stop(self) -> None:
        try:
            self.rm.request_fault()
        except Exception as exc:
            LOG.error("RM 停止请求未能发送（不代表 RM 已停）：%s", exc)

    def recover_to_home(self) -> Optional[str]:
        """仅在机械臂健康且固定放平位有效时回位；失败不失能、不自动重试。"""
        if self._load_may_be_held:
            return self.hold_loaded_fault()
        self._request_rm_stop()
        # 恢复只依赖 Z1 自身健康，不被已锁存的取消/RM 故障阻止。
        self.arm.set_guard(self.arm.check_health)
        try:
            self.arm.check_health()
            self.arm.stop()
            self._capture_home_pose()
            self._enter("RECOVER_HOME", "受控回固定放平位")
            self.arm.move_joints(self._home_q, speed=self.cfg.arm.speed)
            if not self.arm.wait_idle(self.cfg.arm.timeout):
                raise MotionTimeout("故障回放平超时")
            self.arm.check_health()
            self._q = list(self._home_q)
            self._arm_home = True
            self._enter("HOLDING", "放平到位，继续使能保持")
            return None
        except Exception as exc:
            self._arm_home = False
            self._enter("RECOVERY_BLOCKED", str(exc))
            LOG.error("无法回放平，不自动重试、不切 PASSIVE：%s", exc)
            return str(exc)
        finally:
            self.arm.set_guard(self._check_active)

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise CycleCancelled("本轮已取消")

    def _check_active(self) -> None:
        self._check_cancel()
        self.rm.check_health()
        self.arm.check_health()
        if self._operation=='place_stacked' and self._arm_home:
            self._check_home_hold()
        if self._last_lift_position is not None:
            pos = self.rm.lift_position_mm()
            if pos is None:
                raise CellError("提升位置上报缺失或过期，停止流程并保持")
            if not self._tracking_lift and abs(pos - self._last_lift_position) > self.cfg.rm.lift_position_tolerance_mm:
                raise CellError("提升偏离已确认的保持位置，停止流程并保持")

    def _wait(self, code, timeout, message) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            self._check_active()
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            if self.rm.wait_for(code, 0.02 if remaining is None else min(0.02, remaining)):
                self._check_active()
                return
            if deadline is not None and time.monotonic() >= deadline:
                raise SignalTimeout(message)

    def _command_wait(self, cmd, signal, timeout, message, *extra_signals) -> None:
        self._check_active()
        self.rm.prepare(signal, *extra_signals)
        self._check_cancel()
        self.rm.send(cmd)
        self._wait(signal, timeout, message)

    def _step_home_prepare(self) -> None:
        self._enter("0_HOME", "机械臂固定放平 + RM HOME_ALL")
        self._move_arm(self._home_q, "放平位")
        _, _, before_home = self.rm.lift_snapshot()
        self._command_wait(RmCommand.HOME_ALL, RmSignal.HOME_DONE,
                           self.cfg.rm.signal_timeout_s, "RM 回零完成 0x36 超时")
        self._lift_bottom_pos, _, sequence = self.rm.home_snapshot()
        if (self._lift_bottom_pos is None or sequence <= before_home
                or abs(self._lift_bottom_pos) > self.cfg.rm.lift_position_tolerance_mm):
            raise CellError("初始化缺少已归零的提升位置上报")
        self._last_lift_position = self._lift_bottom_pos
        self._load_may_be_held = False

    def _step_rack_move(self) -> None:
        pos = self.rm.lift_position_mm()
        if pos is None or self._lift_bottom_pos is None or abs(pos - self._lift_bottom_pos) > self.cfg.rm.lift_position_tolerance_mm:
            raise CellError("空载导航后提升位置与初始状态不符")
        self._enter("1_RACK_MOVE", "齿条执行 RM 固件中的转动量")
        self._command_wait(RmCommand.RACK_MOVE, RmSignal.RACK_DONE,
                           self.cfg.rm.rack_timeout_s, "齿条完成 0x31 超时")

    def _step_gripper_close(self) -> None:
        self._enter("2_GRIPPER_CLOSE", "开始→t1→闭合")
        self._check_active()
        self.rm.send(RmCommand.START)
        self._delay(self.cfg.timing.t1, "t1")
        # 闭合开始即视为可能夹持；ACK 丢失也不允许自动回放平。
        self._load_may_be_held = True
        self.gripper.close()

    def _step_arm_to_p1(self) -> None:
        self._enter("3_ARM_P1", "机械臂到 P1，仅按自身反馈确认")
        q = self._solve_ik(self.cfg.arm.p1(), self._q or self._home_q or self.HOME_SEED, "P1")
        self._move_arm(q, "P1")
        # 不等待 RM 0x03，也不向 RM 虚构机械臂到位信号。

    def _step_lift_up(self) -> None:
        self._delay(self.cfg.timing.t2, "t2")
        self._enter("4_LIFT_UP", "按 RM 累计脉冲数同步上升")
        self.rm.prepare(RmSignal.PICK_SUCCESS)
        self._lift_top_z = self._run_tracked_lift(
            RmCommand.LIFT_UP, self.cfg.rm.lift_height_mm, self.cfg.arm.p1_z_mm, "提升上升")
        self._lift_top_pos = self._last_lift_position

    def _step_wait_pick_success(self) -> None:
        self._enter("PICK_SUCCESS", "等待 RM 取件/抬升成功 0x08；保持夹持与提升高度")
        self._wait(RmSignal.PICK_SUCCESS, self.cfg.rm.success_timeout_s, "RM 取件成功 0x08 超时")

    def _step_wait_unload_request(self) -> None:
        # 不在这里清空 0x04：有效请求可能在最终停稳后、place 调用前到达。
        self._enter("5_WAIT_UNLOAD_REQUEST", "卸件点已调整停稳，保持带件状态，等待 RM 0x04")
        self._wait(RmSignal.UNLOAD_REQUEST, self.cfg.rm.unload_request_timeout_s,
                   "等待 RM 卸件请求 0x04 超时")

    def _prepare_lower(self) -> None:
        self._enter("5_PLACE_DELAY", "已收到 RM 卸件请求 0x04，停顿 t3 后下降")
        self._delay(self.cfg.timing.t3, "RM 卸件请求后的停顿 t3")
        if self._lift_top_z is None:
            raise CellError("没有已验证的上升终点")
        pos = self.rm.lift_position_mm()
        if pos is None or self._lift_top_pos is None or abs(pos - self._lift_top_pos) > self.cfg.rm.lift_position_tolerance_mm:
            raise CellError("带件导航后提升位置发生变化，禁止直接下降")

    def _step_lower(self) -> None:
        self._prepare_lower()
        self._enter("6_LOWER", "首层按累计脉冲数同步下降")
        self._run_tracked_lift(RmCommand.LIFT_DOWN,-self.cfg.rm.lift_height_mm,self._lift_top_z,"提升下降",
                               payload=bytes([LiftDownStage.FIRST_LAYER_TO_BASE]))
        if self._lift_bottom_pos is None or abs(self._last_lift_position - self._lift_bottom_pos) > self.cfg.rm.lift_position_tolerance_mm:
            raise CellError("下降终点未回到取件基准，禁止松爪")

    def _step_stack_lower_first(self) -> None:
        self._prepare_lower()
        self.rm.prepare(RmSignal.GRIPPER_RACK_RESET)
        self._enter("6_STACK_PRESEAT","第二层首段下降，Z1同步跟随；RM完成后保持")
        self._run_tracked_lift(RmCommand.LIFT_DOWN,-self.cfg.rm.stack_first_descent_mm,
                               self._lift_top_z,"第二层首段下降",
                               payload=bytes([LiftDownStage.SECOND_LAYER_PRESEAT]))

    def _step_stack_release(self) -> None:
        if not self._arm_home:
            raise CellError("Z1尚未放平，禁止第二层松爪")
        self._delay(self.cfg.timing.t4,"t4")
        self._enter("7_STACK_RELEASE","首段完成后发送0x22；综合复位前仍按可能带件处理")
        self.gripper.open()

    def _step_stack_arm_clear(self) -> None:
        self._enter("STACK_ARM_CLEAR","首段到位后Z1先放平，再允许松爪/齿条复位")
        self._move_arm(self._home_q,"第二层松爪前放平")

    def _step_stack_wait_reset(self) -> None:
        self._enter("STACK_WAIT_RESET","夹爪0x06、齿条0x31之后仍须等综合复位0x0A")
        self._wait(RmSignal.GRIPPER_RACK_RESET,self.cfg.rm.signal_timeout_s,"夹爪齿条综合复位0x0A超时")
        self._load_may_be_held=False

    def _step_stack_lower_empty(self) -> None:
        if self._load_may_be_held or not self._arm_home:
            raise CellError("尚未综合复位并放平，禁止第二段下降")
        pos=self.rm.lift_position_mm()
        if pos is None or self._lift_bottom_pos is None:
            raise CellError("第二段缺少新鲜提升位置/取件基准")
        self.rm.prepare(RmSignal.PLACE_SUCCESS)
        self._enter("STACK_RETURN_BASE","Z1放平保持，提升独自回取件基准")
        self._tracking_lift=True
        try:
            self._track_lift(RmCommand.LIFT_DOWN,self._lift_bottom_pos-pos,0,"第二层空载回基准",
                             payload=bytes([LiftDownStage.SECOND_LAYER_TO_BASE]),follow_arm=False)
        finally:
            self._tracking_lift=False
        if abs(self._last_lift_position-self._lift_bottom_pos)>self.cfg.rm.lift_position_tolerance_mm:
            raise CellError("第二段下降未回取件基准")

    def _step_release(self) -> None:
        self._delay(self.cfg.timing.t4, "t4")
        self._enter("7_RELEASE", "下降到位后松爪")
        self.gripper.open()
        self._load_may_be_held = False

    def _step_rack_home(self) -> None:
        self._enter("8_RACK_HOME", "松爪后齿条回初始位")
        self._command_wait(RmCommand.RACK_HOME, RmSignal.RACK_DONE,
                           self.cfg.rm.rack_timeout_s, "齿条回零超时", RmSignal.PLACE_SUCCESS)

    def _step_arm_home(self) -> None:
        self._enter("9_ARM_HOME", "松爪、齿条复位后机械臂回固定放平位")
        self._move_arm(self._home_q, "放平位")

    def _step_wait_place_success(self) -> None:
        self._delay(self.cfg.timing.t5, "t5")
        self._enter("PLACE_SUCCESS", "等待 RM 卸件复位成功 0x09")
        self._wait(RmSignal.PLACE_SUCCESS, self.cfg.rm.success_timeout_s, "RM 卸件成功 0x09 超时")

    def _step_request_next_pick(self) -> None:
        self._check_active()
        if self._load_may_be_held or not self._arm_home:
            raise CellError("卸件及机械臂放平尚未完成，禁止准备下一次取件")
        self._enter("NEXT_PICK_REQUEST", "收到 0x09 且 Z1 放平后发送 0x23；只准备、不运动")
        self.rm.send(RmCommand.NEXT_PICK)
        self._next_pick_requested = True

    def _run_tracked_lift(self, cmd, delta_mm, z_arm_start_mm, label, *, payload=b"") -> float:
        self._check_active()
        self._tracking_lift = True
        try:
            return self._track_lift(cmd, delta_mm, z_arm_start_mm, label,payload=payload)
        finally:
            self._tracking_lift = False

    def _track_lift(self, cmd, delta_mm, z_arm_start_mm, label, *, payload=b"", follow_arm=True) -> float:
        self._check_active()
        pos0, _, seq0 = self.rm.lift_snapshot()
        if pos0 is None:
            raise CellError(label + "：缺少新鲜提升位置遥测 0x40")
        if follow_arm:
            self._check_follow_error((self.cfg.arm.p1_x_mm,self.cfg.arm.p1_y_mm,z_arm_start_mm))
        else:
            self._check_home_hold()
        self.rm.prepare(RmSignal.LIFT_DONE)
        self._check_cancel()
        self.rm.send(cmd,payload)
        period = 1.0 / self.cfg.arm.track_hz
        deadline = time.monotonic() + self.cfg.rm.lift_timeout_s
        next_t = time.monotonic()
        while True:
            self._check_active()
            # 非阻塞查询完成信号，不再额外等待 20 ms 降低跟随频率。
            done = self.rm.wait_for(RmSignal.LIFT_DONE, 0)
            pos, _, seq = self.rm.lift_snapshot(completed=done)
            if pos is None:
                raise CellError(label + "：提升位置遥测缺失或过期")
            delta = pos - pos0
            tolerance = self.cfg.rm.lift_position_tolerance_mm
            if delta * (1 if delta_mm > 0 else -1) < -tolerance or abs(delta) > abs(delta_mm) + tolerance:
                raise CellError(label + "：位置方向或行程与预期不符")
            z = z_arm_start_mm + delta
            if done and (seq <= seq0 or abs(delta - delta_mm) > tolerance):
                raise CellError(label + "：0x37 未附带匹配的新鲜最终脉冲数")
            if follow_arm:
                self._check_follow_error((self.cfg.arm.p1_x_mm,self.cfg.arm.p1_y_mm,z))
                self._command_z(self.cfg.arm.p1_x_mm,self.cfg.arm.p1_y_mm,z)
            else:
                self._check_home_hold()
            if done:
                break
            if time.monotonic() >= deadline:
                raise SignalTimeout(label + "：等待 0x37 超时")
            next_t += period
            delay = next_t - time.monotonic()
            if delay < 0:
                next_t = time.monotonic()
                delay = 0
            if self._cancel.wait(delay):
                raise CycleCancelled("跟随已取消")
        # RM 已完成提升，Z1 等待末段到位期间也必须监测提升保持。
        self._last_lift_position = pos
        self._tracking_lift = False
        if not self.arm.wait_idle(self.cfg.arm.timeout):
            raise MotionTimeout(label + "：机械臂末段超时")
        self._check_active()
        if follow_arm:
            self._check_follow_error((self.cfg.arm.p1_x_mm,self.cfg.arm.p1_y_mm,z))
        else:
            self._check_home_hold()
        return z

    def _check_home_hold(self) -> None:
        # 复用导航保持所用的0.02 rad关节偏差判据，不向Z1发送下降目标。
        actual=self.arm.current_q()
        if (self._home_q is None or actual is None or len(actual)!=6 or
                any(not math.isfinite(a) or abs(a-b)>0.02 for a,b in zip(actual,self._home_q))):
            raise CellError("空载下降期间Z1偏离放平保持位")

    def _check_follow_error(self, target_mm) -> None:
        tolerance = self.cfg.arm.follow_tolerance_mm()
        if tolerance is None:
            # 真机入口拒绝精度未实测的配置；离线测试可保留未提供状态。
            return
        actual = self.kin.forward_mm(self.arm.current_q())
        error = math.dist(actual, target_mm)
        if not math.isfinite(error) or error > tolerance:
            raise CellError("机械臂实际跟随误差 %.3f mm 超过阈值 %.3f mm（实测精度+2 mm）" % (error, tolerance))

    def _command_z(self, x_mm, y_mm, z_mm) -> None:
        self._check_active()
        q = self._solve_ik((x_mm, y_mm, z_mm), self._q or self._home_q or self.HOME_SEED, "跟随")
        self.arm.stream_joints(q)
        self._q = q
        self._arm_home = False

    def _solve_ik(self, target_mm, seed, what) -> List[float]:
        if not all(math.isfinite(v) for v in target_mm):
            raise CellError(what + "：目标必须是有限数")
        q, residual = self.kin.inverse(target_mm, seed=seed, max_iter=self.cfg.arm.ik_max_iter,
                                       tol_mm=self.cfg.arm.ik_tol_mm, damping=self.cfg.arm.ik_damping)
        if not math.isfinite(residual) or residual > self.cfg.arm.ik_tol_mm:
            raise CellError("%s 逆解残差 %.3f mm 超限" % (what, residual))
        return q

    def _move_arm(self, joints, what) -> None:
        self._check_active()
        if joints is None:
            raise ConfigError("缺少固定放平位")
        self._arm_home = False
        self.arm.move_joints(joints, speed=self.cfg.arm.speed)
        if not self.arm.wait_idle(self.cfg.arm.timeout):
            raise MotionTimeout("机械臂 %s 超时" % what)
        self._check_active()
        self._q = list(joints)
        self._arm_home = self._home_q is not None and list(joints) == self._home_q

    def _capture_home_pose(self) -> None:
        home = self.cfg.arm.home_pose
        if home is None or len(home) != 6 or any(
                not math.isfinite(v) or not self.cfg.arm.limits_rad[i][0] <= v <= self.cfg.arm.limits_rad[i][1]
                for i, v in enumerate(home)):
            raise ConfigError("必须提供限位内固定的 ARM_HOME_POSE（J1～J6，rad）")
        self._home_q = list(home)

    def _delay(self, seconds, why) -> None:
        deadline = time.monotonic() + seconds
        while True:
            self._check_active()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self._cancel.wait(min(0.02, remaining))

    def _enter(self, state, detail="") -> None:
        self._timeline.append((self._elapsed(), state, detail))
        LOG.info("[%7.2fs] %-18s %s", self._elapsed(), state, detail)

    def _elapsed(self) -> float:
        return time.monotonic() - self._origin
