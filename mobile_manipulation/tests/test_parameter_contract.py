"""Parameter semantics, final-home telemetry ordering and current offline flow."""
import copy
import math
import struct
import time
import unittest
from unittest.mock import Mock

from gripper_cell import CellConfig, CellController
from gripper_cell.coordinator import CellCoordinator
from gripper_cell.errors import CellError
from gripper_cell.interfaces import RmCommand, RmSignal
from gripper_cell.rm_board import RmBoardLink, build_frame
from integration_core.config import read, validate
from integration_core.ros_runtime import arm_config
from integration_core.upstream import ROOT


class TestParameterContract(unittest.TestCase):
    def test_independent_lift_tolerance_is_loaded_and_validated(self):
        config = read(ROOT/'config/integration.json')
        config['rm']['lift_position_tolerance_mm'] = .125
        cfg = arm_config(config)
        self.assertEqual(cfg.rm.lift_position_tolerance_mm, .125)
        self.assertEqual(cfg.arm.ik_tol_mm, .5)
        for bad in (None, True, 0, -1, math.nan):
            config['rm']['lift_position_tolerance_mm'] = bad
            self.assertTrue(any('rm.lift_position_tolerance_mm' in e for e in validate(config)))
            cfg.rm.lift_position_tolerance_mm = bad
            self.assertTrue(any('rm.lift_position_tolerance_mm' in e for e in cfg.check(include_arm=False)))

    def test_invalid_sections_fail_with_configuration_error(self):
        for name in ('arm','rm','stations'):
            config = read(ROOT/'config/integration.json')
            config[name] = None
            self.assertTrue(any(name in e for e in validate(config)))
            with self.assertRaises(ValueError):
                arm_config(config)

    def test_missing_home_still_reports_independent_path_failure(self):
        cfg = CellConfig()
        cfg.kinematics = Mock(return_value=Mock(inverse=Mock(return_value=([0.]*6, 5.))))
        problems = cfg.check()
        self.assertTrue(any('ARM_HOME_POSE 尚未提供' in e for e in problems))
        self.assertTrue(any('不可达' in e for e in problems))
        cfg.kinematics.return_value.inverse.assert_called_once()
        self.assertIsNone(cfg.arm.home_pose)

    def test_stage_and_policy_edits_cannot_silently_change_protocol(self):
        original = read(ROOT/'config/integration.json')
        edits = {'reset_complete_signal': 9, 'first_layer_mode': 'visual',
                 'after_two_layers': 'continue', 'max_layers': 3,
                 'first_descent_mm': 0, 'arm_descent_policy': 'release_first',
                 'lift_down_stage_encoding': {'first_layer_to_base':False,
                    'second_layer_preseat':1,'second_layer_to_base':2}}
        for key, bad in edits.items():
            with self.subTest(key=key):
                config = copy.deepcopy(original)
                config['stations']['dropoff']['placement'][key] = bad
                self.assertTrue(any(key in e or key=='max_layers' and '两层' in e
                                    for e in validate(config)))

    def test_unconfirmed_second_segment_blocks_hardware_preflight(self):
        errors = validate(read(ROOT/'config/integration.json'), require_hardware=True)
        self.assertIn('第二层首段下降量尚未现场确认，禁止启动真机搬运', errors)

    def test_lift_endpoint_does_not_use_large_ik_tolerance(self):
        cfg = CellConfig()
        cfg.arm.ik_tol_mm = 10
        cfg.rm.lift_position_tolerance_mm = .5
        rm, arm = Mock(), Mock()
        rm.lift_snapshot.side_effect = [(0.,time.monotonic(),1),(2.,time.monotonic(),2)]
        rm.wait_for.return_value = True
        co = CellCoordinator(cfg,rm,Mock(),arm)
        co._check_home_hold = Mock()
        with self.assertRaisesRegex(CellError,'行程与预期不符'):
            co._track_lift(RmCommand.LIFT_DOWN,1.,0.,'test',follow_arm=False)
        arm.wait_idle.assert_not_called()

    def test_navigation_hold_does_not_use_large_ik_tolerance(self):
        cfg = CellConfig()
        cfg.rm.lift_height_mm = 120
        cfg.arm.p1_z_mm = 250
        cell = CellController.simulated(cfg,scale=.005)
        self.addCleanup(cell.rm.stop)
        self.assertTrue(cell.initialize(vehicle_stationary=True).ok)
        cell.begin_navigation()
        cell.cfg.arm.ik_tol_mm = 10
        cell.rm._lift_pos += 1
        cell.rm._publish_position()
        with self.assertRaisesRegex(CellError,'导航保持期间提升位置发生变化'):
            cell.check_health()


class TestHomePositionBoundary(unittest.TestCase):
    def test_home_uses_position_at_ack_and_requires_post_command_sample(self):
        for position_order, succeeds in [('before',True),('after',False),('missing',False),('nonzero',False)]:
            with self.subTest(order=position_order):
                cfg = CellConfig()
                cfg.rm.heartbeat_s = 0
                transport = Mock()
                rm = RmBoardLink(transport,cfg.rm)
                rm.start()
                self.addCleanup(rm.stop)
                zero = build_frame(RmSignal.LIFT_POS,struct.pack('<i',0))
                rm._feed(zero)  # A recent zero from before HOME_ALL is insufficient.
                def send(frame):
                    if frame[2] == RmCommand.HOME_ALL:
                        if position_order=='before':
                            rm._feed(zero)
                        if position_order=='nonzero':
                            rm._feed(build_frame(RmSignal.LIFT_POS,struct.pack('<i',400)))
                        rm._feed(build_frame(RmSignal.HOME_DONE))
                        if position_order=='after':
                            rm._feed(zero)
                transport.write.side_effect = send
                co = CellCoordinator(cfg,rm,Mock(),Mock())
                co._home_q = [0.]*6
                co._move_arm = Mock()
                if succeeds:
                    co._step_home_prepare()
                    self.assertEqual(co._lift_bottom_pos,0)
                else:
                    with self.assertRaisesRegex(CellError,'已归零'):
                        co._step_home_prepare()


if __name__=='__main__':
    unittest.main(verbosity=2)
