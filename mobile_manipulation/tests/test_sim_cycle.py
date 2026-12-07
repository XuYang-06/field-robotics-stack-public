"""搬运周期：初始化→取件→带件保持→卸件；所有设备为离线仿真。"""
import threading
import time
import unittest
from gripper_cell import config as cfgmod
from gripper_cell.config import CellConfig
from gripper_cell.coordinator import CellCoordinator, CellPhase
from gripper_cell.errors import CellError
from gripper_cell.interfaces import RmCommand, RmSignal
from gripper_cell.sim import build_sim_cell
from gripper_cell.rm_board import build_frame


def make_config():
    cfg = CellConfig()
    # 较短的离线回归场景；最新620 mm全行程另有专项测试。
    cfg.rm.lift_height_mm = 120.0
    cfg.arm.p1_z_mm = 250.0
    cfg.arm.home_pose = CellCoordinator.HOME_SEED  # 仅仿真
    cfg.timing.t1 = cfg.timing.t2 = cfg.timing.t3 = cfg.timing.t4 = cfg.timing.t5 = 0.005
    cfg.rm.success_timeout_s = cfg.rm.gripper_timeout_s = 0.2
    cfg.rm.unload_request_timeout_s = 0.2
    return cfg


def place_with_rm_request(co, rm):
    """仅仿真：模拟 RM 在卸件点停稳后发送请求，再执行卸件。"""
    rm.issue_unload_request()
    return co.place()


class TestDefaults(unittest.TestCase):
    def test_rad_values(self):
        self.assertEqual((cfgmod.S_RAD,cfgmod.D_RAD),(6.0,5.7))
    def test_rack_kinematics(self):
        self.assertAlmostEqual(cfgmod.RACK_PINION_DIAMETER_MM,45)
        self.assertAlmostEqual(cfgmod.S_MM,135)
        self.assertAlmostEqual(cfgmod.r,3.141592653589793*45)
    def test_lift_pulse_scale(self):
        self.assertEqual(cfgmod.LIFT_PULSES_PER_MM,400)
        self.assertEqual(cfgmod.RM_LIFT_POS_SCALE,0.0025)
    def test_arm_sdk(self):
        self.assertEqual(CellConfig().arm.sdk_module,'unitree_arm_interface')

    def test_latest_site_dimensions_and_follow_tolerance(self):
        cfg = CellConfig()
        self.assertEqual(cfg.rm.lift_height_mm, 620.0)
        self.assertEqual(cfgmod.ARM_BASE_GROUND_POSITION_MM, (0.0, 0.0, 520.0))
        self.assertEqual(cfgmod.P1_GROUND_POSITION_MM, (300.0, 0.0, 620.0))
        self.assertEqual(cfg.arm.p1(), (300.0, 0.0, 100.0))
        self.assertEqual(cfg.arm.p1_z_mm + cfg.rm.lift_height_mm, 720.0)
        self.assertIsNone(cfg.arm.follow_tolerance_mm())
        cfg.arm.motion_precision_mm = 0.3  # 仅测试公式，不是现场精度。
        self.assertEqual(cfg.arm.follow_tolerance_mm(), 2.3)

    def test_latest_fixed_base_path_is_reachable(self):
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        self.assertEqual(cfg.check(), [])

    def test_ground_height_cannot_be_used_as_base_relative_height(self):
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        cfg.arm.p1_z_mm = cfgmod.P1_GROUND_HEIGHT_MM  # 故意漏掉减底座高度。
        self.assertTrue(any('不可达' in message for message in cfg.check()))

    def test_lift_cannot_exceed_mechanical_travel(self):
        cfg = make_config()
        cfg.rm.lift_height_mm = 621
        self.assertTrue(any('最大行程' in message for message in cfg.check()))


class TestKinematics(unittest.TestCase):
    def test_fk_zero_pose(self):
        p = make_config().kinematics().forward_mm([0]*6)
        for actual, expected in zip(p,(-12.8,0,160.5)):
            self.assertAlmostEqual(actual,expected,places=1)
    def test_ik_round_trip(self):
        kin=make_config().kinematics()
        q,error=kin.inverse((300,0,250),CellCoordinator.HOME_SEED)
        self.assertLess(error,0.5)
        for actual,expected in zip(kin.forward_mm(q),(300,0,250)):
            self.assertAlmostEqual(actual,expected,delta=0.5)
    def test_vertical_line_keeps_xy(self):
        kin=make_config().kinematics(); seed=CellCoordinator.HOME_SEED
        for z in (250,280,310,340,370):
            seed,error=kin.inverse((300,0,z),seed)
            self.assertLess(error,0.5)


class TestSimCycle(unittest.TestCase):
    def test_latest_620mm_site_path_pick_and_place(self):
        cfg = CellConfig()
        cfg.timing.t1 = cfg.timing.t2 = cfg.timing.t3 = cfg.timing.t4 = cfg.timing.t5 = 0.005
        rm, grip, arm = build_sim_cell(cfg, scale=0.05)
        self.addCleanup(rm.stop)
        co = CellCoordinator(cfg, rm, grip, arm)
        self.assertTrue(co.initialize().ok)
        picked = co.pick()
        self.assertTrue(picked.ok, picked.error)
        self.assertAlmostEqual(rm._lift_pos, 620)
        tip = co.kin.forward_mm(arm.current_q())
        self.assertLess(sum((a-b)**2 for a,b in zip(tip, (300,0,720)))**0.5, cfg.arm.ik_tol_mm)
        placed = place_with_rm_request(co, rm)
        self.assertTrue(placed.ok, placed.error)
        self.assertAlmostEqual(rm._lift_pos, 0)
        self.assertEqual(arm.current_q(), list(cfg.arm.home_pose))
        self.assertTrue(placed.next_pick_requested)

    def build(self):
        cfg=make_config()
        rm,grip,arm=build_sim_cell(cfg,scale=0.02)
        self.addCleanup(rm.stop)
        return CellCoordinator(cfg,rm,grip,arm),rm,grip,arm

    def loaded(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        result=co.pick()
        self.assertTrue(result.ok,result.error)
        return co,rm,g,a

    def test_full_sequence_with_two_success_boundaries(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        picked=co.pick()
        self.assertTrue(picked.ok,picked.error)
        self.assertEqual(picked.phase,CellPhase.READY_LOADED)
        self.assertTrue(picked.load_may_be_held)
        self.assertFalse(picked.arm_home)
        self.assertTrue(rm.gripper_closed)
        self.assertAlmostEqual(rm._lift_pos,120)
        self.assertAlmostEqual(rm.rack_pos_rad,6)
        placed=place_with_rm_request(co,rm)
        self.assertTrue(placed.ok,placed.error)
        self.assertEqual(placed.phase,CellPhase.READY_EMPTY)
        self.assertTrue(placed.arm_home)
        self.assertFalse(placed.load_may_be_held)
        self.assertTrue(placed.next_pick_requested)
        self.assertEqual(rm.next_pick_preparations,1)
        self.assertFalse(rm.gripper_closed)
        self.assertAlmostEqual(rm._lift_pos,0)
        self.assertAlmostEqual(rm.rack_pos_rad,0)
        self.assertEqual(g.close_calls,1)
        self.assertEqual(g.open_calls,1)

    def test_pick_never_resets_or_unloads(self):
        co,rm,g,a=self.loaded()
        for code in (RmCommand.LIFT_DOWN,RmCommand.GRIPPER_OPEN,RmCommand.RACK_HOME):
            self.assertNotIn(code,rm.sent)
        self.assertEqual(rm.sent.count(RmCommand.HOME_ALL),1)
        self.assertEqual(g.open_calls,0)
        self.assertNotIn(RmCommand.NEXT_PICK,rm.sent)
        p=co.kin.forward_mm(a.current_q())
        self.assertAlmostEqual(p[2],370,delta=0.5)

    def test_loaded_navigation_interval_does_not_trigger_lower(self):
        co,rm,g,a=self.loaded()
        q=a.current_q()
        time.sleep(0.08)
        self.assertEqual(a.current_q(),q)
        self.assertTrue(rm.gripper_closed)
        self.assertEqual(rm._lift_pos,120)
        rm._feed(build_frame(0x04))  # 请求可缓存，但自身不能绕过停稳/卸件接口
        self.assertEqual(rm.pending().get(0x04,0),1)
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)

    def test_release_rack_then_arm_home_order(self):
        co,rm,g,a=self.loaded()
        result=place_with_rm_request(co,rm)
        self.assertTrue(result.ok,result.error)
        states=[state for _,state,_ in result.timeline]
        self.assertLess(states.index('7_RELEASE'),states.index('8_RACK_HOME'))
        self.assertLess(states.index('8_RACK_HOME'),states.index('9_ARM_HOME'))
        self.assertLess(g.last_call_t,a.last_move_t)

    def test_two_trips_initialize_only_once(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        for _ in range(2):
            self.assertTrue(co.pick().ok)
            self.assertTrue(place_with_rm_request(co,rm).ok)
        self.assertEqual(rm.sent.count(RmCommand.HOME_ALL),1)
        self.assertEqual(rm.sent.count(RmCommand.LIFT_UP),2)
        self.assertEqual(rm.sent.count(RmCommand.LIFT_DOWN),2)
        self.assertEqual(rm.sent.count(RmCommand.NEXT_PICK),2)

    def test_cannot_pick_before_initialization(self):
        co,rm,_,_=self.build()
        with self.assertRaises(CellError): co.pick()
        self.assertNotIn(RmCommand.RACK_MOVE,rm.sent)

    def test_cannot_place_empty(self):
        co,rm,_,_=self.build()
        self.assertTrue(co.initialize().ok)
        with self.assertRaises(CellError): co.place()
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)

    def test_cannot_pick_twice_while_loaded(self):
        co,rm,g,_=self.loaded()
        with self.assertRaises(CellError): co.pick()
        self.assertEqual(g.close_calls,1)

    def test_missing_pick_success_holds_load_without_reset(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        rm.auto_pick_success=False
        result=co.pick()
        self.assertFalse(result.ok)
        self.assertIn('0x08',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertTrue(result.holding)
        self.assertEqual(co.phase,CellPhase.FAULT)
        self.assertTrue(rm.gripper_closed)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)
        self.assertNotIn(RmCommand.RACK_HOME,rm.sent)
        self.assertNotEqual(a.current_q(),list(co.cfg.arm.home_pose))
        with self.assertRaises(CellError): co.initialize()

    def test_missing_place_success_rejects_old_pick_success(self):
        co,rm,g,a=self.loaded()
        rm._emit(RmSignal.PICK_SUCCESS)  # 旧取件成功，不能当作卸件成功
        rm.auto_place_success=False
        result=place_with_rm_request(co,rm)
        self.assertFalse(result.ok)
        self.assertIn('卸件成功',result.error)
        self.assertIn('0x09',result.error)
        self.assertNotIn(RmCommand.NEXT_PICK,rm.sent)
        self.assertEqual(co.phase,CellPhase.FAULT)

    def test_telemetry_fault_after_grasp_never_returns_home(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        original=rm.lift_snapshot
        def snapshot(**kw):
            if any(state=='4_LIFT_UP' for _,state,_ in co._timeline):
                return None,0,0
            return original(**kw)
        rm.lift_snapshot=snapshot
        result=co.pick()
        self.assertFalse(result.ok)
        self.assertIn('位置上报',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertTrue(rm.gripper_closed)
        self.assertNotEqual(a.current_q(),list(co.cfg.arm.home_pose))
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_missing_grasp_ack_is_treated_as_possible_load(self):
        co,rm,g,a=self.build()
        self.assertTrue(co.initialize().ok)
        emit=rm._emit
        rm._emit=lambda code: None if code==RmSignal.GRIPPER_CLOSED else emit(code)
        result=co.pick()
        self.assertFalse(result.ok)
        self.assertTrue(result.load_may_be_held)
        self.assertTrue(rm.gripper_closed)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_loaded_drift_prevents_lower(self):
        co,rm,g,a=self.loaded()
        rm._lift_pos=125
        rm._publish_position()
        result=place_with_rm_request(co,rm)
        self.assertFalse(result.ok)
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertTrue(rm.gripper_closed)

    def test_unload_wait_detects_stale_position_without_a_request(self):
        co,rm,_,_=self.loaded()
        co.cfg.rm.lift_pos_stale_s=0.05
        co.cfg.rm.unload_request_timeout_s=0.5
        rm.telemetry_enabled=False
        result=co.place()
        self.assertFalse(result.ok)
        self.assertIn('位置上报',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertTrue(rm.gripper_closed)
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_unload_wait_detects_lift_drift_without_a_request(self):
        co,rm,_,_=self.loaded()
        rm._lift_pos=125
        rm._publish_position()
        result=co.place()
        self.assertFalse(result.ok)
        self.assertIn('保持位置',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_t_zero(self):
        co,rm,_,_=self.build()
        co.cfg.timing.t1=co.cfg.timing.t2=co.cfg.timing.t3=co.cfg.timing.t4=co.cfg.timing.t5=0
        self.assertTrue(co.initialize().ok)
        self.assertTrue(co.pick().ok)
        self.assertTrue(place_with_rm_request(co,rm).ok)

    def test_t1_pause_respected(self):
        co,rm,_,_=self.build()
        co.cfg.timing.t1=0.1
        self.assertTrue(co.initialize().ok)
        result=co.pick()
        self.assertTrue(result.ok,result.error)
        stamps={state:stamp for stamp,state,_ in result.timeline}
        self.assertGreaterEqual(stamps['3_ARM_P1']-stamps['2_GRIPPER_CLOSE'],0.1)

    def test_place_t3_delays_actual_lower_command_after_0x04(self):
        co,rm,_,_=self.loaded()
        co.cfg.timing.t3=0.12
        send=rm.link.write
        lower_times=[]
        def write(frame):
            if frame[2]==RmCommand.LIFT_DOWN:
                lower_times.append(co._elapsed())
            send(frame)
        rm.link.write=write
        result=place_with_rm_request(co,rm)
        self.assertTrue(result.ok,result.error)
        delay_start=next(t for t,state,_ in result.timeline if state=='5_PLACE_DELAY')
        self.assertEqual(len(lower_times),1)
        self.assertGreaterEqual(lower_times[0]-delay_start,0.12)

    def test_cancel_during_place_delay_does_not_lower_or_release(self):
        co,rm,_,a=self.loaded()
        co.cfg.timing.t3=2
        q=a.current_q()
        rm.issue_unload_request()
        results=[]
        worker=threading.Thread(target=lambda: results.append(co.place()))
        worker.start()
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if any(state=='5_PLACE_DELAY' for _,state,_ in co._timeline):
                break
            time.sleep(0.005)
        co.abort()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(results[0].ok)
        self.assertTrue(results[0].load_may_be_held)
        self.assertEqual(a.current_q(),q)
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_no_unload_request_keeps_load_and_does_not_start_delay(self):
        co,rm,_,a=self.loaded()
        result=co.place()
        self.assertFalse(result.ok)
        self.assertIn('0x04',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertNotIn('5_PLACE_DELAY',[state for _,state,_ in result.timeline])
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,rm.sent)

    def test_request_received_while_waiting_then_delays_and_unloads(self):
        co,rm,_,a=self.loaded()
        co.cfg.rm.unload_request_timeout_s=None
        co.cfg.timing.t3=0.1
        q=a.current_q()
        results=[]
        worker=threading.Thread(target=lambda: results.append(co.place()))
        worker.start()
        deadline=time.monotonic()+2
        while time.monotonic()<deadline:
            if any(state=='5_WAIT_UNLOAD_REQUEST' for _,state,_ in co._timeline):
                break
            time.sleep(0.005)
        self.assertTrue(any(state=='5_WAIT_UNLOAD_REQUEST' for _,state,_ in co._timeline))
        self.assertNotIn(RmCommand.LIFT_DOWN,rm.sent)
        self.assertEqual(a.current_q(),q)
        rm.issue_unload_request()
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertTrue(results[0].ok,results[0].error)
        stamps={state:t for t,state,_ in results[0].timeline}
        self.assertGreaterEqual(stamps['6_LOWER']-stamps['5_PLACE_DELAY'],0.1)

    def test_wrong_0x08_in_place_phase_cannot_replace_0x09(self):
        co,rm,_,_=self.loaded()
        emit=rm._emit
        rm._emit=lambda code: emit(RmSignal.PICK_SUCCESS if code==RmSignal.PLACE_SUCCESS else code)
        result=place_with_rm_request(co,rm)
        self.assertFalse(result.ok)
        self.assertIn('0x09',result.error)
        self.assertFalse(result.next_pick_requested)
        self.assertNotIn(RmCommand.NEXT_PICK,rm.sent)

    def test_wrong_0x09_in_pick_phase_cannot_replace_0x08(self):
        co,rm,_,_=self.build()
        self.assertTrue(co.initialize().ok)
        emit=rm._emit
        rm._emit=lambda code: emit(RmSignal.PLACE_SUCCESS if code==RmSignal.PICK_SUCCESS else code)
        result=co.pick()
        self.assertFalse(result.ok)
        self.assertIn('0x08',result.error)
        self.assertTrue(result.load_may_be_held)
        self.assertNotIn(RmCommand.NEXT_PICK,rm.sent)

    def test_next_pick_request_is_after_0x09_and_arm_home_without_motion(self):
        co,rm,_,arm=self.loaded()
        emitted=[]
        emit=rm._emit
        def emit_and_record(code):
            emitted.append(code)
            emit(code)
        rm._emit=emit_and_record
        write=rm.link.write
        snapshots=[]
        def write_and_record(frame):
            if frame[2]==RmCommand.NEXT_PICK:
                snapshots.append((list(emitted),arm.current_q(),rm.gripper_closed,
                                  rm.rack_pos_rad,rm._lift_pos))
            write(frame)
        rm.link.write=write_and_record
        result=place_with_rm_request(co,rm)
        self.assertTrue(result.ok,result.error)
        self.assertTrue(result.next_pick_requested)
        self.assertEqual(len(snapshots),1)
        codes,q,closed,rack,lift=snapshots[0]
        self.assertIn(RmSignal.PLACE_SUCCESS,codes)
        self.assertEqual(q,list(co.cfg.arm.home_pose))
        self.assertEqual((closed,rack,lift),(False,0,0))
        self.assertEqual((rm.gripper_closed,rm.rack_pos_rad,rm._lift_pos),(False,0,0))
        states=[state for _,state,_ in result.timeline]
        self.assertLess(states.index('9_ARM_HOME'),states.index('PLACE_SUCCESS'))
        self.assertLess(states.index('PLACE_SUCCESS'),states.index('NEXT_PICK_REQUEST'))

    def test_next_pick_send_failure_prevents_ready_state(self):
        co,rm,_,_=self.loaded()
        write=rm.link.write
        def fail_next(frame):
            if frame[2]==RmCommand.NEXT_PICK:
                raise OSError('next pick transmission failed')
            write(frame)
        rm.link.write=fail_next
        result=place_with_rm_request(co,rm)
        self.assertFalse(result.ok)
        self.assertFalse(result.next_pick_requested)
        self.assertEqual(result.phase,CellPhase.FAULT)
        self.assertEqual(rm.next_pick_preparations,0)

if __name__=='__main__':
    unittest.main(verbosity=2)
