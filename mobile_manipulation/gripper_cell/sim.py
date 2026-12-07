"""离线设备：复用真实帧解析/事件链路，模拟固件位置上报及动作完成。"""
from __future__ import annotations
import struct
import threading
import time
from .config import S_RAD
from .errors import CycleCancelled, DeviceFault
from .interfaces import ArmController, RmCommand, RmSignal,LiftDownStage
from .rm_board import RmBoardLink, build_frame
from .gripper import RmGripper

class SimArm(ArmController):
    """只用于逻辑仿真，不能证明真实关节动力学或碰撞间隙。"""
    def __init__(self, speed=0.6, scale=0.05):
        self.speed, self.scale = speed, scale
        self._joints = [0.0] * 6
        self._moving = False
        self.last_move_t = 0.0
        self._generation = 0
        self._fault = None
        self._guard = lambda: None

    def set_guard(self, guard):
        self._guard = guard

    def connect(self):
        pass

    def check_health(self):
        if self._fault:
            raise DeviceFault(str(self._fault))

    def move_joints(self, joints_rad, speed=None):
        self._guard()
        self.check_health()
        generation = self._generation
        duration = max(0.002, max(abs(a-b) for a,b in zip(joints_rad,self._joints)) / (speed or self.speed) * self.scale)
        self.last_move_t = time.monotonic()
        self._moving = True
        deadline = time.monotonic() + duration
        while time.monotonic() < deadline:
            self._guard()
            if generation != self._generation:
                raise CycleCancelled("仿真插值已取消")
            self.check_health()
            time.sleep(min(0.002, max(0, deadline-time.monotonic())))
        if generation != self._generation:
            raise CycleCancelled("仿真插值已取消")
        self._joints = list(joints_rad)
        self._moving = False

    def stream_joints(self, joints_rad):
        self.check_health()
        self._joints = list(joints_rad)

    def current_q(self):
        self.check_health()
        return list(self._joints)

    def wait_idle(self, timeout=None):
        self._guard()
        self.check_health()
        self._moving = False
        return True

    def stop(self):
        self._generation += 1
        self._moving = False

    def close(self):
        pass

class _MemoryTransport:
    def __init__(self):
        self.receiver = None
        self.owner = None
        self.closed = False

    def set_receiver(self, receiver):
        self.receiver = receiver

    def remove_receiver(self, receiver):
        if self.receiver == receiver:
            self.receiver = None

    def check_health(self):
        if self.closed:
            raise DeviceFault("仿真 USB 断开")

    def write(self, data):
        self.check_health()
        self.owner._accept(data[2], data[4:-2])

class SimRm(RmBoardLink):
    def __init__(self, cfg, scale=0.05):
        self.cell_cfg = cfg
        self.scale = scale
        self._lift_pos = 0.0
        self.rack_pos_rad = 0.0
        self.gripper_closed = False
        self.sent = []
        self.sent_frames=[]
        self._split_state='idle'
        self.auto_reset_success=True
        self._workers = []
        self._sim_stop = threading.Event()
        self._generation = 0
        self._telem_thread = None
        self.telemetry_enabled = True
        self.auto_success = True
        self.auto_pick_success = True
        self.auto_place_success = True
        self.next_pick_preparations = 0
        self.next_pick_ready = False
        link = _MemoryTransport()
        super().__init__(link, cfg.rm, "sim-rm")
        link.owner = self

    def start(self):
        super().start()
        if self._telem_thread is None or not self._telem_thread.is_alive():
            self._sim_stop.clear()
            self._telem_thread = threading.Thread(target=self._telemetry_loop, daemon=True)
            self._telem_thread.start()
        self._publish_position()

    def stop(self):
        self._generation += 1
        self._sim_stop.set()
        super().stop()
        for worker in self._workers:
            worker.join(timeout=0.3)
        if self._telem_thread:
            self._telem_thread.join(timeout=0.3)

    def _emit(self, code):
        self._feed(build_frame(int(code)))

    def _publish_position(self):
        if self.telemetry_enabled:
            raw = round(self._lift_pos / self.cfg.lift_pos_scale)
            self._feed(build_frame(RmSignal.LIFT_POS, struct.pack("<i", raw)))

    def _telemetry_loop(self):
        while not self._sim_stop.wait(0.02):
            self._publish_position()

    def _accept(self, code, payload):
        self.sent.append(code)
        self.sent_frames.append((int(code),bytes(payload)))
        if code == RmCommand.FAULT:
            self._generation += 1
            self._split_state='fault'
            return
        if code == RmCommand.UNLOAD_ARRIVAL:
            if not self.gripper_closed or abs(self._lift_pos-self.cfg.lift_height_mm)>self.cfg.lift_pos_scale:
                raise DeviceFault('模拟RM尚未带件到提升终点，拒绝卸件到位通知')
            self.issue_unload_request()
            return
        if code == RmCommand.NEXT_PICK:
            if self.gripper_closed or self.rack_pos_rad != 0 or abs(self._lift_pos) > self.cfg.lift_pos_scale:
                raise DeviceFault("模拟 RM 尚未卸件复位，拒绝准备下一轮")
            # 只更新准备状态，不移动齿条、夹爪、提升，也不生成动作回报。
            self.next_pick_ready = True
            self.next_pick_preparations += 1
            return
        if code in (RmCommand.HOME_ALL, RmCommand.RACK_MOVE):
            self.next_pick_ready = False
        actions = {
            RmCommand.HOME_ALL: self._do_home,
            RmCommand.RACK_MOVE: lambda: self._do_rack(True),
            RmCommand.RACK_HOME: lambda: self._do_rack(False),
            RmCommand.GRIPPER_CLOSE: lambda: self._do_gripper(True),
            RmCommand.GRIPPER_OPEN: lambda: self._do_gripper(False),
            RmCommand.LIFT_UP: lambda: self._do_lift(self.cfg.lift_height_mm),
        }
        if code==RmCommand.LIFT_DOWN:
            if len(payload)!=1:
                raise DeviceFault('0x34必须带一个阶段字节')
            try:
                stage=LiftDownStage(payload[0])
            except ValueError as exc:
                raise DeviceFault('未知0x34阶段') from exc
            if stage in (LiftDownStage.FIRST_LAYER_TO_BASE,LiftDownStage.SECOND_LAYER_PRESEAT):
                if self._split_state!='idle' or not self.gripper_closed or abs(self._lift_pos-self.cfg.lift_height_mm)>self.cfg.lift_pos_scale:
                    raise DeviceFault('首层/第二层首段只能从带件提升终点启动')
                if stage==LiftDownStage.FIRST_LAYER_TO_BASE:
                    actions[code]=lambda:self._do_lift(-self._lift_pos)
                else:
                    self._split_state='preseat_moving'
                    actions[code]=lambda:self._do_lift(-self.cfg.stack_first_descent_mm,
                        before_done=lambda:setattr(self,'_split_state','paused'))
            else:
                if self._split_state!='reset_done' or self.gripper_closed or self.rack_pos_rad!=0:
                    raise DeviceFault('0x34末段必须在夹爪和齿条均复位后启动')
                self._split_state='return_moving'
                actions[code]=lambda:self._do_lift(-self._lift_pos,
                    before_done=lambda:setattr(self,'_split_state','idle'),emit_place=True)
        if code in actions:
            worker = threading.Thread(target=actions[code], daemon=True)
            self._workers.append(worker)
            worker.start()

    def _sleep(self, seconds):
        generation = self._generation
        if self._sim_stop.wait(max(0.002, seconds * self.scale)) or generation != self._generation:
            raise CycleCancelled("仿真固件动作已取消")

    def _do_home(self):
        try:
            self._sleep(0.6)
            self.rack_pos_rad = 0.0
            self.gripper_closed = False
            self._lift_pos = 0.0
            self._split_state='idle'
            self._publish_position()
            self._emit(RmSignal.HOME_DONE)
        except CycleCancelled:
            pass

    def _do_rack(self, move):
        try:
            self._sleep(0.5)
            self.rack_pos_rad = S_RAD if move else 0.0
            self._emit(RmSignal.RACK_DONE)
            if not move and self._split_state=='paused' and not self.gripper_closed:
                self._split_state='reset_done'
                if self.auto_reset_success:
                    self._emit(RmSignal.GRIPPER_RACK_RESET)
            elif not move and self.auto_success and self.auto_place_success:
                self._sleep(0.05)
                self._emit(RmSignal.PLACE_SUCCESS)
        except CycleCancelled:
            pass

    def _do_gripper(self, close):
        try:
            self._sleep(0.6)
            self.gripper_closed = close
            self._emit(RmSignal.GRIPPER_CLOSED if close else RmSignal.GRIPPER_OPENED)
        except CycleCancelled:
            pass

    def _do_lift(self, delta, *, before_done=None,emit_place=False):
        try:
            start = self._lift_pos
            # 缩放模拟动作耗时，不把这个速度当作真实 RM 固件参数。
            duration = max(0.08, abs(delta) / 40 * self.scale)
            generation = self._generation
            origin = time.monotonic()
            while True:
                if generation != self._generation or self._sim_stop.is_set():
                    return
                ratio = min(1.0, (time.monotonic()-origin)/duration)
                self._lift_pos = start + delta*ratio
                self._publish_position()
                if ratio >= 1:
                    break
                self._sim_stop.wait(0.02)
            if before_done is not None:
                before_done()
            self._emit(RmSignal.LIFT_DONE)
            if delta > 0 and self.auto_success and self.auto_pick_success:
                self._emit(RmSignal.PICK_SUCCESS)
            if emit_place and self.auto_success and self.auto_place_success:
                self._emit(RmSignal.PLACE_SUCCESS)
        except CycleCancelled:
            pass

    def issue_unload_request(self):
        """仅模拟 RM 在卸件点调整停稳后发出的请求；不自动触发。"""
        self._emit(RmSignal.UNLOAD_REQUEST)

class SimGripper(RmGripper):
    def __init__(self, rm):
        super().__init__(rm, rm.cell_cfg)
        self.close_calls = self.open_calls = 0
        self.last_call_t = 0.0

    def close(self, timeout=None):
        self.close_calls += 1
        self.last_call_t = time.monotonic()
        super().close(timeout)

    def open(self, timeout=None):
        self.open_calls += 1
        self.last_call_t = time.monotonic()
        super().open(timeout)

def build_sim_cell(cfg, scale=0.05):
    """仅仿真允许 synthetic home；不修改真机配置的全局默认值。"""
    cfg._simulation_only = True
    if cfg.arm.home_pose is None:
        cfg.arm.home_pose = (0.0, 0.6, -1.2, 0.0, 0.6, 0.0)
    rm = SimRm(cfg, scale)
    rm.start()
    return rm, SimGripper(rm), SimArm(cfg.arm.speed, scale)
