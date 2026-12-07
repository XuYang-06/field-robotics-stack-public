"""共享 USB、模式互锁、保持、取消及完成帧顺序的离线回归。"""
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from gripper_cell.cell_api import CellController
from gripper_cell import config as cfgmod
from gripper_cell.config import CellConfig
from gripper_cell.coordinator import CellCoordinator, CellPhase, CycleResult
from gripper_cell.errors import CellError, CycleCancelled, DeviceFault
from gripper_cell.gripper import RmGripper
from gripper_cell.interfaces import RmCommand, RmSignal
from gripper_cell.real_cell import RealCell
from gripper_cell.rm_board import RmBoardLink, build_frame
from gripper_cell.serial_link import SerialLink
from gripper_cell.sim import build_sim_cell
from gripper_cell.z1_arm import UnitreeZ1Arm
from tools.patch_z1_sdk import ANCHOR, patch_binding


class TestSharedUsb(unittest.TestCase):
    def test_both_parsers_receive_identical_bytes(self):
        transport = SerialLink("offline")
        port = Mock()
        port.in_waiting = 0
        transport._serial = port
        rm = RmBoardLink(transport, CellConfig().rm)
        navigation = Mock()
        transport.add_receiver(navigation)
        transport.set_receiver(rm._feed)
        frame = build_frame(RmSignal.HOME_DONE)

        def read(_):
            transport._running.clear()
            return frame

        port.read.side_effect = read
        transport._running.set()
        transport._rx_loop()
        navigation.assert_called_once_with(frame)
        self.assertTrue(rm.wait_for(RmSignal.HOME_DONE, 0))

    def test_concurrent_writes_are_serialized(self):
        transport = SerialLink("offline")
        active, peak = 0, 0
        count_lock = threading.Lock()

        def write(data):
            nonlocal active, peak
            with count_lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.005)
            with count_lock:
                active -= 1
            return len(data)

        transport._serial = Mock()
        transport._serial.write.side_effect = write
        threads = [threading.Thread(target=transport.write, args=(bytes([i]),)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(1)
        self.assertEqual(peak, 1)
        self.assertEqual(transport._serial.write.call_count, 6)

    def test_borrowed_usb_is_neither_opened_nor_closed(self):
        cfg = CellConfig()
        cfg.validate_hardware = Mock()
        transport = Mock()
        with patch("gripper_cell.rm_board.RmBoardLink"), patch("gripper_cell.z1_arm.UnitreeZ1Arm"):
            cell = RealCell(cfg, transport)
            cell.start()
            cell.close()
        transport.open.assert_not_called()
        transport.close.assert_not_called()

    def test_frame_parses_at_every_byte_boundary(self):
        frame = build_frame(RmSignal.LIFT_POS, struct.pack("<i", -400))
        for cut in range(1, len(frame)):
            rm = RmBoardLink(Mock(), CellConfig().rm)
            rm._feed(frame[:cut])
            rm._feed(frame[cut:])
            self.assertEqual(rm.lift_position_mm(), -1.0)

    def test_wheel_control_is_not_part_of_cell_api(self):
        self.assertFalse(hasattr(CellController, "send_car_command"))
        with self.assertRaises(ValueError):
            RmCommand(0x50)


class TestModes(unittest.TestCase):
    def cell(self):
        cell = CellController()
        cell._open = True
        cell.arm = Mock()
        cell.rm = Mock()
        cell._coordinator = Mock()
        cell._coordinator.phase = CellPhase.READY_EMPTY
        cell._coordinator._load_may_be_held = False
        # 特意不是放平位：导航入口必须保持任意已完成状态，不额外复位。
        cell.arm.current_q.return_value = [0.2, 0.8, -1.0, -0.1, 0.3, 0.0]
        cell.arm.wait_idle.return_value = True
        cell.rm.lift_position_mm.return_value = 73.5
        cell._last_result = CycleResult(True, 0, arm_home=False, holding=True)
        return cell

    def test_navigation_keeps_last_state_without_reset(self):
        cell = self.cell()
        cell.begin_navigation()
        self.assertEqual(cell._navigation_lift, 73.5)
        cell.check_health()
        cell.arm.move_joints.assert_not_called()
        cell.arm.stream_joints.assert_not_called()
        cell.rm.send.assert_not_called()
        cell.end_navigation(vehicle_stationary=True)

    def test_initial_navigation_does_not_force_a_pick_cycle_or_reset(self):
        cell = self.cell()
        cell._last_result = None
        cell.begin_navigation()
        self.assertTrue(cell._navigation_active)
        cell.arm.move_joints.assert_not_called()
        cell.rm.send.assert_not_called()

    def test_navigation_blocks_new_cycle(self):
        cell = self.cell()
        cell.begin_navigation()
        with self.assertRaises(CellError):
            cell.pick(vehicle_stationary=True)

    def test_stationary_confirmation_required(self):
        cell = self.cell()
        with self.assertRaises(CellError):
            cell.pick()

    def test_cannot_end_navigation_before_stationary(self):
        cell = self.cell()
        cell.begin_navigation()
        with self.assertRaises(CellError):
            cell.end_navigation()
        self.assertTrue(cell._navigation_active)

    def test_holding_lift_drift_is_reported(self):
        cell = self.cell()
        cell.begin_navigation()
        cell.rm.lift_position_mm.return_value = 75
        with self.assertRaises(CellError):
            cell.check_health()

    def test_holding_arm_drift_is_reported(self):
        cell = self.cell()
        cell.begin_navigation()
        cell.arm.current_q.return_value = [0.4, 0.8, -1, -0.1, 0.3, 0]
        with self.assertRaises(CellError):
            cell.check_health()

    def test_navigation_end_rechecks_hold_before_discarding_snapshot(self):
        cell = self.cell()
        cell.begin_navigation()
        cell.rm.lift_position_mm.return_value = 80
        with self.assertRaises(CellError):
            cell.end_navigation(vehicle_stationary=True)
        self.assertTrue(cell._navigation_active)
        self.assertEqual(cell._navigation_lift, 73.5)

    def test_all_success_observers_get_cycle_result(self):
        cell = self.cell()
        cell.cfg.validate_hardware = Mock()
        cell._last_result = None
        gate, started = threading.Event(), threading.Event()
        outcomes = []

        def run():
            started.set()
            if not gate.wait(2):
                raise RuntimeError("test gate timed out")
            return CycleResult(True, 0)

        cell._coordinator.pick.side_effect = run
        worker = threading.Thread(target=cell.pick, kwargs={"vehicle_stationary": True})
        worker.start()
        self.assertTrue(started.wait(1))
        waiters = [threading.Thread(target=lambda: outcomes.append(cell.wait_success(1))) for _ in range(3)]
        for waiter in waiters:
            waiter.start()
        gate.set()
        worker.join(2)
        for waiter in waiters:
            waiter.join(2)
        self.assertEqual(outcomes, [True, True, True])
        cell.rm.wait_for.assert_not_called()

    def test_navigation_before_initialization_is_blocked(self):
        cell = self.cell()
        cell._coordinator.phase = CellPhase.UNINITIALIZED
        with self.assertRaises(CellError):
            cell.begin_navigation()

    def test_loaded_navigation_blocks_close_without_releasing(self):
        cell = self.cell()
        cell._coordinator.phase = CellPhase.READY_LOADED
        cell._coordinator._load_may_be_held = True
        with self.assertRaises(CellError):
            cell.close()
        cell.arm.move_joints.assert_not_called()
        cell.rm.send.assert_not_called()


class TestRecoveryAndOrdering(unittest.TestCase):
    def test_unmeasured_precision_blocks_hardware_even_if_parameters_confirmed(self):
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        cfg.arm.p1_z_mm = 250.0
        cfg.rm.lift_height_mm = 120.0
        with patch.object(cfgmod, 'PARAMS_CONFIRMED', True):
            with self.assertRaisesRegex(CellError, 'motion_precision_mm 尚未实测'):
                cfg.validate_hardware()

    def test_tracked_lift_checks_actual_tip_error_before_next_target(self):
        cfg = CellConfig()
        cfg.arm.motion_precision_mm = 0.1  # 仅测试阈值公式。
        rm, arm = Mock(), Mock()
        co = CellCoordinator(cfg, rm, Mock(), arm)
        q, residual = co.kin.inverse(cfg.arm.p1(), co.HOME_SEED)
        self.assertLess(residual, cfg.arm.ik_tol_mm)
        arm.current_q.return_value = q
        rm.lift_snapshot.side_effect = [(0, time.monotonic(), 1), (5, time.monotonic(), 2)]
        rm.wait_for.return_value = False
        with self.assertRaisesRegex(CellError, '实际跟随误差'):
            co._run_tracked_lift(RmCommand.LIFT_UP, 120, cfg.arm.p1_z_mm, 'offline')
        arm.stream_joints.assert_not_called()

    def test_idle_joint_tolerance_does_not_replace_tip_error_check(self):
        cfg = CellConfig()
        cfg.arm.motion_precision_mm = 0.1
        rm, arm = Mock(), Mock()
        co = CellCoordinator(cfg, rm, Mock(), arm)
        x, y, z = cfg.arm.p1()
        q0, _ = co.kin.inverse((x, y, z), co.HOME_SEED)
        q1, _ = co.kin.inverse((x, y, z+120), q0)
        q_bad, _ = co.kin.inverse((x, y, z+115), q1)
        arm.current_q.side_effect = [q0, q1, q_bad]
        arm.wait_idle.return_value = True
        rm.lift_snapshot.side_effect = [(0, time.monotonic(), 1), (120, time.monotonic(), 2)]
        rm.lift_position_mm.return_value = 120
        rm.wait_for.return_value = True
        with self.assertRaisesRegex(CellError, '实际跟随误差'):
            co._run_tracked_lift(RmCommand.LIFT_UP, 120, z, 'offline')
        arm.wait_idle.assert_called_once()

    def guarded_arm(self):
        import numpy as np
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        arm = UnitreeZ1Arm(cfg.arm)
        arm._np = np
        arm._arm = Mock()
        home = np.array(cfg.arm.home_pose)
        arm._target = home.copy()
        arm._read_q = Mock(return_value=home)
        arm._running.set()
        arm._last_exchange_t = time.monotonic()
        rm = Mock()
        CellCoordinator(cfg, rm, Mock(), arm)
        return arm, rm

    def test_arm_interpolation_checks_rm_fault_during_motion(self):
        arm, rm = self.guarded_arm()
        errors = []
        target = list(arm.cfg.home_pose)
        target[0] = 0.4
        def move():
            try:
                arm.move_joints(target)
            except CellError as exc:
                errors.append(exc)
        worker = threading.Thread(target=move)
        worker.start()
        deadline = time.monotonic() + 0.2
        while arm._target[0] < 0.01 and time.monotonic() < deadline:
            time.sleep(0.002)
        rm.check_health.side_effect = DeviceFault('RM USB disconnected')
        worker.join(0.2)
        finished_promptly = not worker.is_alive()
        if worker.is_alive():
            arm.stop()
            worker.join(1)
        self.assertTrue(finished_promptly, 'RM 失联后不能继续完整的 Z1 插值运动')
        self.assertTrue(errors)
        self.assertIn('RM USB disconnected', str(errors[0]))

    def test_arm_idle_wait_checks_rm_fault_before_timeout(self):
        arm, rm = self.guarded_arm()
        arm._target[0] = 0.4
        rm.check_health.side_effect = DeviceFault('RM USB disconnected')
        with self.assertRaisesRegex(DeviceFault, 'RM USB disconnected'):
            arm.wait_idle(0.1)

    def test_simulation_configuration_cannot_enable_real_devices(self):
        cfg = CellConfig()
        rm, _, _ = build_sim_cell(cfg)
        self.addCleanup(rm.stop)
        with patch.object(cfgmod, "PARAMS_CONFIRMED", True):
            with self.assertRaisesRegex(CellError, "仿真配置"):
                cfg.validate_hardware()

    def test_arm_fault_is_checked_while_waiting_for_gripper(self):
        cfg = CellConfig()
        rm, arm = Mock(), Mock()
        gripper = RmGripper(rm, cfg)
        CellCoordinator(cfg, rm, gripper, arm)

        def fail_after_first_wait(*args):
            arm.check_health.side_effect = DeviceFault("arm feedback lost")
            return False

        rm.wait_for.side_effect = fail_after_first_wait
        with self.assertRaisesRegex(DeviceFault, "arm feedback lost"):
            gripper.close()
        self.assertEqual(rm.wait_for.call_count, 1)

    def test_cancel_unblocks_pending_pick_success_wait(self):
        cfg = CellConfig()
        rm, grip, arm = build_sim_cell(cfg)
        self.addCleanup(rm.stop)
        co = CellCoordinator(cfg, rm, grip, arm)
        errors = []

        def wait():
            try:
                co._step_wait_pick_success()
            except CellError as exc:
                errors.append(exc)

        worker = threading.Thread(target=wait)
        worker.start()
        time.sleep(0.02)
        co.abort()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIsInstance(errors[0], CycleCancelled)
        self.assertIn(RmCommand.FAULT, rm.sent)

    def test_no_recovery_motion_without_arm_feedback(self):
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        rm, arm = Mock(), Mock()
        arm.check_health.side_effect = DeviceFault("no feedback")
        co = CellCoordinator(cfg, rm, Mock(), arm)
        self.assertIn("no feedback", co.recover_to_home())
        rm.request_fault.assert_called_once()
        arm.move_joints.assert_not_called()

    def test_empty_recovery_ignores_rm_fault_but_restores_operation_guard(self):
        cfg = CellConfig()
        rm, grip, arm = build_sim_cell(cfg, scale=0.01)
        self.addCleanup(rm.stop)
        co = CellCoordinator(cfg, rm, grip, arm)
        arm._joints = [0.1, 0.6, -1.2, 0.0, 0.6, 0.0]
        rm.link.closed = True
        co._cancel.set()
        self.assertIsNone(co.recover_to_home())
        self.assertEqual(arm.current_q(), list(cfg.arm.home_pose))
        with self.assertRaises(CycleCancelled):
            arm.move_joints(cfg.arm.home_pose)

    def test_done_cannot_use_position_delivered_after_done(self):
        cfg = CellConfig()
        cfg.arm.home_pose = CellCoordinator.HOME_SEED
        wire = Mock()
        rm = RmBoardLink(wire, cfg.rm)
        rm._feed(build_frame(RmSignal.LIFT_POS, struct.pack("<i", 0)))

        def wrong_order(_):
            rm._feed(build_frame(RmSignal.LIFT_DONE))
            rm._feed(build_frame(RmSignal.LIFT_POS, struct.pack("<i", 48000)))

        wire.write.side_effect = wrong_order
        co = CellCoordinator(cfg, rm, Mock(), Mock())
        co._command_z = Mock()
        with self.assertRaises(CellError):
            co._run_tracked_lift(RmCommand.LIFT_UP, 120, 250, "offline")
        co._command_z.assert_not_called()

    def test_stop_cancels_existing_joint_interpolation(self):
        import numpy as np
        arm = UnitreeZ1Arm(CellConfig().arm)
        arm._np = np
        arm._arm = Mock()
        arm._target = np.zeros(6)
        arm._read_q = Mock(return_value=np.zeros(6))
        arm._running.set()
        arm._last_exchange_t = time.monotonic()
        errors = []

        def move():
            try:
                arm.move_joints([0.4, 0, 0, 0, 0, 0])
            except CellError as exc:
                errors.append(exc)

        worker = threading.Thread(target=move)
        worker.start()
        deadline = time.monotonic() + 0.5
        while arm._target[0] < 0.01 and time.monotonic() < deadline:
            time.sleep(0.002)
        arm.stop()
        worker.join(1)
        self.assertFalse(worker.is_alive())
        self.assertIsInstance(errors[0], CycleCancelled)
        self.assertEqual(float(arm._target[0]), 0.0)

    def test_sdk_binding_patch_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "examples_py").mkdir()
            source = root / "examples_py" / "arm_python_interface.cpp"
            source.write_text(ANCHOR, encoding="utf-8")
            self.assertTrue(patch_binding(root))
            self.assertIn('communication_ok', source.read_text(encoding="utf-8"))
            self.assertFalse(patch_binding(root))
