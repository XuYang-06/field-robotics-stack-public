"""Tests for BUNKER MINI chassis adapter — offline, no ROS or hardware required."""
import math
import sys
import os
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from integration_core.bunker_adapter import BunkerAdapter, BunkerConfig


class TestBunkerConfig(unittest.TestCase):
    """BunkerConfig dataclass defaults and construction."""

    def test_defaults(self):
        cfg = BunkerConfig()
        self.assertEqual(cfg.can_interface, 'can0')
        self.assertEqual(cfg.cmd_vel_topic, '/cmd_vel')
        self.assertTrue(cfg.real_output)
        self.assertGreater(cfg.max_linear_x, 0)
        self.assertGreater(cfg.max_angular_z, 0)

    def test_custom(self):
        cfg = BunkerConfig(can_interface='can1', max_linear_x=0.5)
        self.assertEqual(cfg.can_interface, 'can1')
        self.assertAlmostEqual(cfg.max_linear_x, 0.5)


class TestBunkerAdapterOffline(unittest.TestCase):
    """Adapter without ROS attachment — simulation mode."""

    def setUp(self):
        self.cfg = BunkerConfig(real_output=False)
        self.adapter = BunkerAdapter(self.cfg)

    def test_send_velocity_counts_frames(self):
        self.adapter.send_velocity(0.5, 0.1)
        self.assertEqual(self.adapter.tx_frames, 1)
        self.assertAlmostEqual(self.adapter.last_linear, 0.5)
        self.assertAlmostEqual(self.adapter.last_angular, 0.1)

    def test_send_velocity_clamps(self):
        self.adapter.send_velocity(999.0, -999.0)
        self.assertAlmostEqual(self.adapter.last_linear, self.cfg.max_linear_x)
        self.assertAlmostEqual(self.adapter.last_angular, -self.cfg.max_angular_z)

    def test_send_velocity_rejects_nan(self):
        with self.assertRaises(ValueError):
            self.adapter.send_velocity(float('nan'), 0.0)

    def test_send_velocity_rejects_inf(self):
        with self.assertRaises(ValueError):
            self.adapter.send_velocity(0.0, float('inf'))

    def test_stop(self):
        self.adapter.send_velocity(1.0, 0.5)
        self.adapter.stop()
        self.assertAlmostEqual(self.adapter.last_linear, 0.0)
        self.assertAlmostEqual(self.adapter.last_angular, 0.0)

    def test_close_idempotent(self):
        self.adapter.close()
        self.adapter.close()  # no error

    def test_check_health_no_fault(self):
        self.adapter.check_health()  # should not raise

    def test_check_health_with_fault(self):
        self.adapter.fault = 'test fault'
        with self.assertRaises(RuntimeError):
            self.adapter.check_health()

    def test_status_dict(self):
        self.adapter.send_velocity(0.3, 0.2)
        status = self.adapter.status_dict()
        self.assertEqual(status['adapter'], 'bunker_can')
        self.assertAlmostEqual(status['linear_x'], 0.3)
        self.assertAlmostEqual(status['angular_z'], 0.2)
        self.assertFalse(status['real_output'])
        self.assertEqual(status['tx_frames'], 1)

    def test_simulation_mode_does_not_publish(self):
        """In simulation mode (real_output=False, no ROS), frames are counted
        but no actual topic publish happens."""
        for _ in range(10):
            self.adapter.send_velocity(0.1, 0.0)
        self.assertEqual(self.adapter.tx_frames, 10)
        # _pub is None since no attach() was called
        self.assertIsNone(self.adapter._pub)

    def test_bunker_does_not_send_a6_frames(self):
        """Verify BUNKER adapter has no A6 frame building capability."""
        self.assertFalse(hasattr(self.adapter, 'build_velocity_frame'))
        self.assertFalse(hasattr(self.adapter, 'map_ros_command'))
        self.assertFalse(hasattr(self.adapter, 'calibrated_mapping'))


class TestProtocolSelection(unittest.TestCase):
    """Verify config.py accepts bunker_can protocol."""

    def test_bunker_protocol_accepted(self):
        from integration_core.config import validate
        # Minimal config with bunker_can — should not fail on protocol check
        config = {
            'control_protocol': 'bunker_can',
            'bunker': {
                'can_interface': 'can0',
                'max_linear_x': 1.0,
                'max_angular_z': 1.0,
            },
            'mapping_mode': 'manual',
            'navigation_planner': 'astar2d',
            'map_path': '/tmp/test_map.pcd',
            'wheel_profile': '/tmp/test.yaml',
            'docking': {
                'position_tolerance_m': 0.02, 'yaw_tolerance_rad': 0.05,
                'max_speed_m_s': 0.3, 'max_yaw_rate_rad_s': 0.3,
                'position_gain': 1.0, 'heading_gain': 1.0, 'final_yaw_gain': 1.0,
                'observation_max_age_s': 0.5, 'max_reprojection_error_px': 3.0,
                'settle_time_s': 0.5, 'stationary_linear_m_s': 0.01,
                'stationary_angular_rad_s': 0.02, 'observation_timeout_s': 5.0,
                'collision_horizon_s': 1.0, 'pose_ambiguity_margin_px': 2.0,
                'allow_reverse': True,
            },
            'camera': {
                'base_from_camera_xyzrpy': [0, 0, 0.5, 0, 0, 0],
                'image_topic': '/cam/image', 'camera_info_topic': '/cam/info',
                'optical_frame': 'camera_optical',
            },
            'stations': {
                'pickup': {
                    'docking_method': 'fixed_marker_model',
                    'approach_map_xyyaw': [1.0, 2.0, 0.0],
                },
                'dropoff': {
                    'docking_method': 'navigation_then_known_first',
                    'approach_map_xyyaw': [3.0, 4.0, 1.57],
                    'placement': {
                        'max_layers': 2,
                        'first_layer_mode': 'navigation_only',
                        'assembly_method': 'four_corner_insertion',
                        'descent_stop_policy': 'two_stage_0x34_with_gripper_rack_reset_between_stages',
                        'reset_complete_signal': 0x0A,
                        'gripper_rack_reset_control': 'jetson_0x22_then_0x32',
                        'arm_descent_policy': 'follow_preseat_then_home_before_gripper_rack_reset',
                        'lift_down_stage_encoding': {
                            'first_layer_to_base': 0,
                            'second_layer_preseat': 1,
                            'second_layer_to_base': 2,
                        },
                        'unload_start_condition': 'vehicle_docked_and_stationary_then_rm_0x04',
                        'second_layer_vehicle_reference': 'preconfigured_first_workpiece_fixed_ids',
                        'first_descent_mm': 620.0,
                        'first_descent_distance_confirmed': False,
                        'pre_descent_alignment': 'none',
                        'after_two_layers': None,
                    },
                },
            },
            'arm': {},
            'rm': {'lift_position_tolerance_mm': 0.5},
            'unload_arrival_command': 0x24,
            'rm_firmware': {'lift_pulse_frequency_hz': 100.0},
            'navigation_envelope': {
                'loaded_outline_xy_m': [[0, 0], [1, 0], [0, 1]],
                'clearance_margin_m': 0.1,
            },
            'marker_search': {
                'timeout_s': 30, 'max_yaw_rad': 6.28, 'yaw_rate_rad_s': 0.2,
            },
            'fixed_marker_map_path': '',
        }
        errors = validate(config)
        # Should not contain protocol or usb_port errors
        protocol_errors = [e for e in errors if 'control_protocol' in e or 'usb_port' in e]
        self.assertEqual(protocol_errors, [],
                         f'Unexpected protocol errors: {protocol_errors}')

    def test_a6_protocol_still_works(self):
        """Legacy dual_a6_aa55 must still be accepted."""
        from integration_core.config import validate
        config = {
            'usb_protocol': 'dual_a6_aa55',
            'usb_port': '/dev/ttyUSB0',
            'docking': {}, 'camera': {}, 'stations': {}, 'arm': {}, 'rm': {},
        }
        errors = validate(config)
        protocol_errors = [e for e in errors if 'control_protocol' in e]
        self.assertEqual(protocol_errors, [],
                         f'Legacy protocol rejected: {protocol_errors}')

    def test_invalid_protocol_rejected(self):
        from integration_core.config import validate
        config = {
            'control_protocol': 'ros2_twist',
            'docking': {}, 'camera': {}, 'stations': {}, 'arm': {}, 'rm': {},
        }
        errors = validate(config)
        protocol_errors = [e for e in errors if 'control_protocol' in e]
        self.assertTrue(len(protocol_errors) > 0)


class TestBunkerNotSendA6(unittest.TestCase):
    """BUNKER mode must never produce A6 32-byte frames."""

    def test_no_a6_in_bunker_mode(self):
        """The adapter's send_velocity produces a standard Twist, not a 32-byte
        A6 frame.  Verify by checking there is no bytes output."""
        adapter = BunkerAdapter(BunkerConfig(real_output=False))
        adapter.send_velocity(0.5, 0.3)
        # The adapter stores float values, not byte frames
        self.assertIsInstance(adapter.last_linear, float)
        self.assertIsInstance(adapter.last_angular, float)
        # No bus attribute
        self.assertFalse(hasattr(adapter, 'bus'))


class TestRmIndependence(unittest.TestCase):
    """RM mechanism communication must be independent of chassis adapter."""

    def test_bunker_adapter_has_no_serial(self):
        """BunkerAdapter does not own or reference any serial port."""
        adapter = BunkerAdapter(BunkerConfig(real_output=False))
        self.assertFalse(hasattr(adapter, 'serial'))
        self.assertFalse(hasattr(adapter, 'rm_channel'))


if __name__ == '__main__':
    unittest.main()
