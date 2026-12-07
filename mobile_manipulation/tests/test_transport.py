"""完整搬运调度与 RM 卸件请求交接，导航仅由测试回调模拟。"""
import unittest
from gripper_cell import CellController, CellPhase, run_transport_loop
from gripper_cell.config import CellConfig
from gripper_cell.errors import CellError
from gripper_cell.interfaces import RmCommand


class TestTransport(unittest.TestCase):
    def cell(self):
        cfg = CellConfig()
        # 测试状态机使用较短120 mm场景；最新620 mm路径另有全行程测试。
        cfg.rm.lift_height_mm = 120.0
        cfg.arm.p1_z_mm = 250.0
        cfg.timing.t1 = cfg.timing.t2 = cfg.timing.t3 = cfg.timing.t4 = cfg.timing.t5 = 0.005
        cfg.rm.success_timeout_s = cfg.rm.gripper_timeout_s = 0.2
        cfg.rm.unload_request_timeout_s = 0.1
        cell = CellController.simulated(cfg, scale=0.02)
        self.addCleanup(cell.rm.stop)
        return cell

    def loaded(self):
        cell = self.cell()
        self.assertTrue(cell.initialize(vehicle_stationary=True).ok)
        result = cell.pick(vehicle_stationary=True)
        self.assertTrue(result.ok, result.error)
        return cell

    def test_complete_two_trips_with_adjustment_and_request(self):
        cell = self.cell()
        vehicle = {"stationary": True}
        legs = []

        def empty_navigation(check):
            vehicle["stationary"] = False
            self.assertEqual(cell.phase, CellPhase.READY_EMPTY)
            self.assertFalse(cell.rm.gripper_closed)
            # 首轮由初始化准备；后续空载导航前已发 0x23。
            self.assertEqual(cell.rm.next_pick_preparations,legs.count('loaded-adjusted'))
            check()
            vehicle["stationary"] = True
            legs.append("empty")

        def loaded_navigation(check):
            vehicle["stationary"] = False
            self.assertEqual(cell.phase, CellPhase.READY_LOADED)
            self.assertTrue(cell.rm.gripper_closed)
            self.assertEqual(cell.rm._lift_pos, 120)
            self.assertEqual(cell.rm.rack_pos_rad, 6)
            check()
            # 外部导航负责精调和实际停稳，随后由模拟 RM 发请求。
            vehicle["stationary"] = True
            cell.rm.issue_unload_request()
            legs.append("loaded-adjusted")

        trips = run_transport_loop(cell, navigate_to_pickup=empty_navigation,
            navigate_to_dropoff=loaded_navigation,
            vehicle_is_stationary=lambda: vehicle["stationary"],
            stop_vehicle=lambda: vehicle.update(stationary=True),
            should_stop=lambda: False, max_trips=2)
        self.assertEqual(trips, 2)
        self.assertEqual(legs, ["empty", "loaded-adjusted"] * 2)
        self.assertEqual(cell.phase, CellPhase.READY_EMPTY)
        self.assertEqual(cell.rm.sent.count(RmCommand.HOME_ALL), 1)
        self.assertEqual(cell.rm.sent.count(RmCommand.LIFT_UP), 2)
        self.assertEqual(cell.rm.sent.count(RmCommand.LIFT_DOWN), 2)
        self.assertEqual(cell.rm.sent.count(RmCommand.NEXT_PICK), 2)
        self.assertTrue(cell.last_result.next_pick_requested)
        self.assertFalse(cell.rm.gripper_closed)
        self.assertTrue(cell.last_result.arm_home)

    def test_request_arrives_before_place_call_is_preserved(self):
        cell = self.loaded()
        cell.begin_navigation()
        cell.rm.issue_unload_request()  # 模拟最终调整停稳后，导航回调返回前到达
        cell.end_navigation(vehicle_stationary=True)
        result = cell.place(vehicle_stationary=True)
        self.assertTrue(result.ok, result.error)
        self.assertEqual(cell.phase, CellPhase.READY_EMPTY)

    def test_request_from_pickup_site_cannot_authorize_unloading(self):
        cell = self.loaded()
        cell.rm.issue_unload_request()
        cell.begin_navigation()  # 此处清理取件点旧请求
        cell.end_navigation(vehicle_stationary=True)
        result = cell.place(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertIn("0x04", result.error)
        self.assertNotIn(RmCommand.LIFT_DOWN, cell.rm.sent)
        self.assertTrue(cell.rm.gripper_closed)

    def test_place_requires_stationary_confirmation(self):
        cell = self.loaded()
        cell.rm.issue_unload_request()
        with self.assertRaises(CellError):
            cell.place(vehicle_stationary=False)
        self.assertNotIn(RmCommand.LIFT_DOWN, cell.rm.sent)

    def test_unfinished_final_adjustment_stops_without_releasing_load(self):
        cell = self.cell()
        vehicle = {"stationary": True}
        stops = []
        def pickup(check):
            check()
        def dropoff(check):
            vehicle["stationary"] = False
            check()
            # 精调未完成，不能伪造停稳或开始卸件。
        def stop():
            stops.append(True)
            vehicle["stationary"] = True
        with self.assertRaisesRegex(CellError, "停稳"):
            run_transport_loop(cell, navigate_to_pickup=pickup,
                navigate_to_dropoff=dropoff,
                vehicle_is_stationary=lambda: vehicle["stationary"],
                stop_vehicle=stop, should_stop=lambda: False, max_trips=1)
        self.assertEqual(stops, [True])
        self.assertEqual(cell.phase, CellPhase.FAULT)
        self.assertTrue(cell.rm.gripper_closed)
        self.assertNotIn(RmCommand.LIFT_DOWN, cell.rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_OPEN, cell.rm.sent)

    def test_cancel_before_coordinator_entry_is_not_lost(self):
        cell = self.cell()
        self.assertTrue(cell.initialize(vehicle_stationary=True).ok)
        original = cell._coordinator.pick
        def cancel_before_start():
            cell.abort()
            return original()
        cell._coordinator.pick = cancel_before_start
        result = cell.pick(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertNotIn(RmCommand.RACK_MOVE, cell.rm.sent)
        self.assertNotIn(RmCommand.GRIPPER_CLOSE, cell.rm.sent)
        # 仅在明确空载并再次停稳确认后，才允许显式重新初始化。
        self.assertTrue(cell.initialize(vehicle_stationary=True).ok)

