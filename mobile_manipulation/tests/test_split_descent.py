"""Two-stage mechanism execution with real host coordinator and simulated RM/Z1."""
import unittest
from unittest.mock import Mock
from gripper_cell import CellController,CellConfig,CellPhase
from gripper_cell.interfaces import RmCommand,RmSignal,LiftDownStage
from gripper_cell.errors import DeviceFault,MotionTimeout


class TestSplitDescent(unittest.TestCase):
    def loaded(self):
        cfg=CellConfig()
        cfg.timing.t1=cfg.timing.t2=cfg.timing.t3=cfg.timing.t4=cfg.timing.t5=0.001
        cfg.rm.signal_timeout_s=cfg.rm.success_timeout_s=0.15
        cfg.rm.lift_timeout_s=0.3
        cfg.rm.unload_request_timeout_s=0.15
        cell=CellController.simulated(cfg,scale=0.005)
        self.addCleanup(cell.rm.stop)
        self.assertTrue(cell.initialize(vehicle_stationary=True).ok)
        self.assertTrue(cell.pick(vehicle_stationary=True).ok)
        cell.rm.issue_unload_request()
        return cell

    def stages(self,cell):
        return [payload for code,payload in cell.rm.sent_frames if code==RmCommand.LIFT_DOWN]

    def test_second_layer_order_and_no_arm_follow_in_empty_return(self):
        cell=self.loaded()
        stream=cell.arm.stream_joints=Mock(wraps=cell.arm.stream_joints)
        original=cell.rm.link.write
        evidence=[]
        def write(frame):
            code,payload=frame[2],frame[4:-2]
            if code in (RmCommand.LIFT_DOWN,RmCommand.GRIPPER_OPEN,RmCommand.RACK_HOME):
                evidence.append((code,payload,cell.rm._lift_pos,cell._coordinator._arm_home,stream.call_count))
            return original(frame)
        cell.rm.link.write=write
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertTrue(result.ok,result.error)
        self.assertEqual(result.operation,'place_stacked')
        self.assertEqual(self.stages(cell),[b'\x01',b'\x02'])
        self.assertEqual([e[0] for e in evidence],[0x34,0x22,0x32,0x34])
        self.assertAlmostEqual(evidence[1][2],558)
        self.assertTrue(evidence[1][3]) # arm home before opening
        self.assertTrue(evidence[2][3])
        self.assertTrue(evidence[3][3])
        self.assertEqual(stream.call_count,evidence[3][4])
        self.assertAlmostEqual(cell.rm._lift_pos,0)
        self.assertTrue(result.arm_home)
        self.assertTrue(result.next_pick_requested)
        self.assertEqual(cell.phase,CellPhase.READY_EMPTY)

    def test_first_layer_uses_full_descent_stage_zero(self):
        cell=self.loaded()
        result=cell.place(vehicle_stationary=True)
        self.assertTrue(result.ok,result.error)
        self.assertEqual(self.stages(cell),[b'\x00'])

    def test_stale_reset_report_cannot_replace_new_zero_a(self):
        cell=self.loaded()
        cell.rm._emit(RmSignal.GRIPPER_RACK_RESET)
        cell.rm.auto_reset_success=False
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertIn('0x0A',result.error)
        self.assertEqual(self.stages(cell),[b'\x01'])
        self.assertTrue(result.load_may_be_held)
        self.assertNotIn(RmCommand.NEXT_PICK,cell.rm.sent)

    def test_missing_first_stage_completion_blocks_home_and_release(self):
        cell=self.loaded()
        emit=cell.rm._emit
        cell.rm._emit=lambda code:None if code==RmSignal.LIFT_DONE else emit(code)
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,cell.rm.sent)
        self.assertEqual(self.stages(cell),[b'\x01'])

    def test_wrong_first_stage_endpoint_blocks_release(self):
        cell=self.loaded()
        lift=cell.rm._do_lift
        cell.rm._do_lift=lambda delta,**kw:lift(delta-5,**kw)
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,cell.rm.sent)
        self.assertEqual(self.stages(cell),[b'\x01'])

    def test_arm_home_failure_blocks_open_and_rack_commands(self):
        cell=self.loaded()
        cell.arm.move_joints=Mock(side_effect=MotionTimeout('synthetic home failure'))
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertIn('synthetic home failure',result.error)
        self.assertNotIn(RmCommand.GRIPPER_OPEN,cell.rm.sent)
        self.assertNotIn(RmCommand.RACK_HOME,cell.rm.sent)
        self.assertEqual(self.stages(cell),[b'\x01'])

    def test_failed_final_return_cannot_prepare_next_pick(self):
        cell=self.loaded()
        lift=cell.rm._do_lift
        def wrong_return(delta,**kwargs):
            if kwargs.get('emit_place'):delta+=10
            return lift(delta,**kwargs)
        cell.rm._do_lift=wrong_return
        result=cell.place_stacked(vehicle_stationary=True)
        self.assertFalse(result.ok)
        self.assertNotIn(RmCommand.NEXT_PICK,cell.rm.sent)

    def test_rm_rejects_missing_unknown_or_premature_stage(self):
        cell=self.loaded()
        for payload in (b'',b'\x03',b'\x02'):
            with self.assertRaises(DeviceFault):cell.rm.send(RmCommand.LIFT_DOWN,payload)


if __name__=='__main__':
    unittest.main(verbosity=2)
