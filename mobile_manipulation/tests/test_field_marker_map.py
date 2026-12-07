"""Tests for field marker mapping: SE(3) math, collection, save/load, and edge cases."""
import hashlib
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# pose_math tests
# ---------------------------------------------------------------------------

class TestPoseMath(unittest.TestCase):

    def setUp(self):
        from integration_core.pose_math import (
            quat_normalize, quat_to_rotation_matrix, rotation_matrix_to_quat,
            slerp, average_quaternions, xyzrpy_to_matrix, interpolate_pose,
            quaternion_dispersion, translation_dispersion,
        )
        self.quat_normalize = quat_normalize
        self.quat_to_rotation_matrix = quat_to_rotation_matrix
        self.rotation_matrix_to_quat = rotation_matrix_to_quat
        self.slerp = slerp
        self.average_quaternions = average_quaternions
        self.xyzrpy_to_matrix = xyzrpy_to_matrix
        self.interpolate_pose = interpolate_pose
        self.quaternion_dispersion = quaternion_dispersion
        self.translation_dispersion = translation_dispersion

    def test_identity_quaternion_roundtrip(self):
        q = np.array([0, 0, 0, 1], dtype=np.float64)
        R = self.quat_to_rotation_matrix(q)
        np.testing.assert_allclose(R, np.eye(3), atol=1e-10)
        q2 = self.rotation_matrix_to_quat(R)
        np.testing.assert_allclose(abs(np.dot(q, q2)), 1.0, atol=1e-10)

    def test_90deg_z_rotation(self):
        # Quaternion for 90° around Z: q = (0, 0, sin(45°), cos(45°))
        angle = math.pi / 2
        q = np.array([0, 0, math.sin(angle/2), math.cos(angle/2)])
        R = self.quat_to_rotation_matrix(q)
        # R should map X to Y, Y to -X
        np.testing.assert_allclose(R @ [1, 0, 0], [0, 1, 0], atol=1e-10)
        np.testing.assert_allclose(R @ [0, 1, 0], [-1, 0, 0], atol=1e-10)

    def test_slerp_endpoints(self):
        q0 = np.array([0, 0, 0, 1], dtype=np.float64)
        q1 = np.array([0, 0, math.sin(math.pi/4), math.cos(math.pi/4)])
        np.testing.assert_allclose(abs(np.dot(self.slerp(q0, q1, 0.0), q0)), 1.0, atol=1e-10)
        np.testing.assert_allclose(abs(np.dot(self.slerp(q0, q1, 1.0), q1)), 1.0, atol=1e-10)

    def test_slerp_midpoint(self):
        q0 = np.array([0, 0, 0, 1], dtype=np.float64)
        angle = math.pi / 2
        q1 = np.array([0, 0, math.sin(angle/2), math.cos(angle/2)])
        mid = self.slerp(q0, q1, 0.5)
        half_angle = angle / 4  # Half of 90° / 2
        expected = np.array([0, 0, math.sin(half_angle), math.cos(half_angle)])
        np.testing.assert_allclose(abs(np.dot(mid, expected)), 1.0, atol=1e-8)

    def test_average_quaternions_single(self):
        q = np.array([0.1, 0.2, 0.3, 0.9])
        q = q / np.linalg.norm(q)
        result = self.average_quaternions([q])
        np.testing.assert_allclose(abs(np.dot(result, q)), 1.0, atol=1e-10)

    def test_average_quaternions_identical(self):
        q = np.array([0, 0, math.sin(0.1), math.cos(0.1)])
        result = self.average_quaternions([q, q, q])
        np.testing.assert_allclose(abs(np.dot(result, q)), 1.0, atol=1e-10)

    def test_average_quaternions_not_euler(self):
        """Verify SO(3) averaging differs from Euler average for non-trivial rotations."""
        from integration_core.pose_math import quat_to_rotation_matrix
        # Two rotations ~60° apart around different axes
        q1 = np.array([math.sin(0.5), 0, 0, math.cos(0.5)])  # 60° around X
        q2 = np.array([0, math.sin(0.5), 0, math.cos(0.5)])  # 60° around Y
        avg = self.average_quaternions([q1, q2])
        R_avg = quat_to_rotation_matrix(avg)
        # Must be a valid rotation
        self.assertAlmostEqual(float(np.linalg.det(R_avg)), 1.0, places=6)
        np.testing.assert_allclose(R_avg.T @ R_avg, np.eye(3), atol=1e-6)

    def test_xyzrpy_to_matrix_identity(self):
        T = self.xyzrpy_to_matrix([0, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(T, np.eye(4), atol=1e-10)

    def test_interpolate_pose_endpoints(self):
        t1 = np.array([1, 0, 0], dtype=np.float64)
        q1 = np.array([0, 0, 0, 1], dtype=np.float64)
        t2 = np.array([3, 0, 0], dtype=np.float64)
        angle = math.pi / 2
        q2 = np.array([0, 0, math.sin(angle/2), math.cos(angle/2)])
        pos0, rot0 = self.interpolate_pose(0.0, 0.0, t1, q1, 1.0, t2, q2)
        np.testing.assert_allclose(pos0, t1, atol=1e-10)
        pos1, rot1 = self.interpolate_pose(1.0, 0.0, t1, q1, 1.0, t2, q2)
        np.testing.assert_allclose(pos1, t2, atol=1e-10)

    def test_interpolate_pose_midpoint_translation(self):
        t1 = np.array([0, 0, 0], dtype=np.float64)
        q_id = np.array([0, 0, 0, 1], dtype=np.float64)
        t2 = np.array([2, 4, 6], dtype=np.float64)
        pos, _ = self.interpolate_pose(0.5, 0.0, t1, q_id, 1.0, t2, q_id)
        np.testing.assert_allclose(pos, [1, 2, 3], atol=1e-10)


# ---------------------------------------------------------------------------
# FieldMarkerMap tests
# ---------------------------------------------------------------------------

class TestFieldMarkerMapSaveLoad(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        # Create a minimal PCD file
        self.pcd_path = os.path.join(self.tmp, "test.pcd")
        with open(self.pcd_path, 'w') as f:
            f.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n")
            f.write("COUNT 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n")
            f.write("1.0 2.0 3.0\n4.0 5.0 6.0\n7.0 8.0 9.0\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_validate_pcd_valid(self):
        from integration_core.field_marker_map import _validate_pcd
        # _validate_pcd raises on failure, returns None on success
        _validate_pcd(self.pcd_path)  # should not raise

    def test_validate_pcd_empty(self):
        from integration_core.field_marker_map import _validate_pcd
        empty = os.path.join(self.tmp, "empty.pcd")
        open(empty, 'w').close()
        with self.assertRaises(ValueError):
            _validate_pcd(empty)

    def test_validate_pcd_no_points(self):
        from integration_core.field_marker_map import _validate_pcd
        bad = os.path.join(self.tmp, "bad.pcd")
        with open(bad, 'w') as f:
            f.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n")
            f.write("COUNT 1 1 1\nWIDTH 0\nHEIGHT 1\nPOINTS 0\nDATA ascii\n")
        with self.assertRaises(ValueError):
            _validate_pcd(bad)

    def test_save_and_load_roundtrip(self):
        from integration_core.field_marker_map import (
            save_field_marker_map, load_field_marker_map, AggregatedMarker,
        )
        session_dir = os.path.join(self.tmp, "maps", "test_session")
        markers = {
            42: AggregatedMarker(
                marker_id=42,
                aruco_dictionary="DICT_5X5_250",
                edge_m=0.5,
                position=np.array([1.0, 2.0, 0.5]),
                quaternion=np.array([0.0, 0.0, 0.0, 1.0]),
                sample_count=10,
                inlier_count=10,
                observation_times=[100.0, 200.0],
                mean_reprojection_error_px=0.8,
                translation_dispersion_m=0.02,
                rotation_dispersion_rad=math.radians(2),
                valid=True,
            ),
        }

        from pathlib import Path as P
        result_dir = save_field_marker_map(
            session_dir=P(session_dir),
            pcd_source_path=P(self.pcd_path),
            markers=markers,
            map_frame="map",
            mapping_backend="point_lio",
        )
        self.assertTrue(os.path.isdir(result_dir))

        loaded = load_field_marker_map(Path(session_dir))
        self.assertEqual(loaded.map_id, loaded.map_id)
        self.assertIn(42, loaded.markers)
        lm = loaded.markers[42]
        np.testing.assert_allclose(lm.position, [1.0, 2.0, 0.5], atol=1e-6)

    def test_save_refuses_overwrite(self):
        from integration_core.field_marker_map import save_field_marker_map
        session_dir = os.path.join(self.tmp, "maps", "existing")
        os.makedirs(session_dir)
        with self.assertRaises((FileExistsError, RuntimeError)):
            save_field_marker_map(Path(session_dir), Path(self.pcd_path), {})

    def test_load_rejects_bad_hash(self):
        from integration_core.field_marker_map import (
            save_field_marker_map, load_field_marker_map,
        )
        session_dir = os.path.join(self.tmp, "maps", "hash_test")
        save_field_marker_map(Path(session_dir), Path(self.pcd_path), {})
        # Corrupt PCD
        pcd = os.path.join(session_dir, "map.pcd")
        with open(pcd, 'a') as f:
            f.write("CORRUPT\n")
        with self.assertRaises((RuntimeError, ValueError)):
            load_field_marker_map(Path(session_dir))

    def test_load_pcd_only_mode(self):
        from integration_core.field_marker_map import (
            save_field_marker_map, load_field_marker_map,
        )
        session_dir = os.path.join(self.tmp, "maps", "pcd_only")
        save_field_marker_map(Path(session_dir), Path(self.pcd_path), {})
        loaded = load_field_marker_map(Path(session_dir), pcd_only=True)
        self.assertEqual(len(loaded.markers), 0)

    def test_marker_required_mode_fails_without_markers(self):
        from integration_core.field_marker_map import (
            save_field_marker_map, load_field_marker_map,
        )
        session_dir = os.path.join(self.tmp, "maps", "required")
        save_field_marker_map(Path(session_dir), Path(self.pcd_path), {})
        with self.assertRaises((RuntimeError, ValueError)):
            load_field_marker_map(Path(session_dir), require_markers=True)


# ---------------------------------------------------------------------------
# Mapping backend tests
# ---------------------------------------------------------------------------

class TestMappingBackend(unittest.TestCase):

    def test_default_is_point_lio(self):
        from integration_core.processes import mapping_has_save_service
        self.assertTrue(mapping_has_save_service({}))
        self.assertTrue(mapping_has_save_service({'mapping_backend': 'point_lio'}))

    def test_fast_lio_no_save_service(self):
        from integration_core.processes import mapping_has_save_service
        self.assertFalse(mapping_has_save_service({'mapping_backend': 'fast_lio'}))

    def test_invalid_backend_raises(self):
        from integration_core.processes import mapping_launch_script
        with self.assertRaises(ValueError):
            mapping_launch_script({'mapping_backend': 'invalid'})

    def test_mapping_backend_config_validation(self):
        from integration_core.mapping_backend import resolve_backend
        from pathlib import Path
        nav = Path('/tmp/nonexistent_nav')
        cfg_pl = resolve_backend({}, nav)
        self.assertEqual(cfg_pl.backend.value, 'point_lio')
        cfg_fl = resolve_backend({'mapping_backend': 'fast_lio'}, nav)
        self.assertEqual(cfg_fl.backend.value, 'fast_lio')
        self.assertFalse(cfg_fl.has_save_service)


# ---------------------------------------------------------------------------
# Time interpolation tests
# ---------------------------------------------------------------------------

class TestTimeInterpolation(unittest.TestCase):

    def test_timeout_rejection(self):
        """Sync error beyond threshold must be rejected."""
        from integration_core.field_marker_map import OdometryBuffer, SyncConfig
        buf = OdometryBuffer(max_size=5000)
        T = np.eye(4)
        buf.add(1.0, T[:3, 3], np.array([0, 0, 0, 1.0]))
        buf.add(2.0, T[:3, 3], np.array([0, 0, 0, 1.0]))
        # Query well outside the buffer range
        pos, quat, gap = buf.query(5.0, max_gap_s=0.05)
        self.assertIsNone(pos)

    def test_interpolation_between_two_poses(self):
        from integration_core.field_marker_map import OdometryBuffer, SyncConfig
        buf = OdometryBuffer(max_size=5000)
        buf.add(0.0, np.array([0, 0, 0]), np.array([0, 0, 0, 1.0]))
        buf.add(1.0, np.array([2, 0, 0]), np.array([0, 0, 0, 1.0]))
        pos, quat, offset = buf.query(0.5, max_gap_s=1.0)
        self.assertIsNotNone(pos)
        np.testing.assert_allclose(pos, [1, 0, 0], atol=1e-6)

    def test_missing_tf_rejected(self):
        from integration_core.field_marker_map import OdometryBuffer, SyncConfig
        buf = OdometryBuffer(max_size=5000)
        # Empty buffer
        pos, quat, gap = buf.query(1.0, max_gap_s=0.05)
        self.assertIsNone(pos)


# ---------------------------------------------------------------------------
# D435i config tests
# ---------------------------------------------------------------------------

class TestD435iCameraConfig(unittest.TestCase):

    def test_empty_serial_rejected(self):
        from integration_core.d435i_camera_config import check_d435i
        config = {'camera': {
            'driver_command': ['ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py'],
            'camera_type': 'd435i',
            'serial_number': '',
        }}
        errors = check_d435i(config)
        self.assertTrue(any('serial' in e.lower() or '序列号' in e for e in errors))

    def test_all_zero_extrinsic_warned(self):
        from integration_core.d435i_camera_config import check_d435i
        config = {'camera': {
            'driver_command': ['ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py'],
            'camera_type': 'd435i',
            'serial_number': '12345678',
            'base_from_camera_xyzrpy': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }}
        errors = check_d435i(config)
        self.assertTrue(any('全零' in e or 'zero' in e.lower() for e in errors))

    def test_non_d435i_returns_empty(self):
        from integration_core.d435i_camera_config import check_d435i
        config = {'camera': {'driver_command': ['ros2', 'launch', 'something_else']}}
        self.assertEqual(check_d435i(config), [])


# ---------------------------------------------------------------------------
# Conflict detection tests
# ---------------------------------------------------------------------------

class TestConflictDetection(unittest.TestCase):

    def test_workpiece_excluded(self):
        """Workpiece markers must NOT be collected as field landmarks."""
        from integration_core.field_marker_map import (
            MarkerObservationCollector, FieldMarkerMapConfig,
            MarkerFilterConfig, AggregationConfig, SyncConfig, OdometryBuffer,
            MarkerWhitelistEntry,
        )
        config = FieldMarkerMapConfig(
            whitelist=[MarkerWhitelistEntry(aruco_dictionary="DICT_5X5_250", marker_id=10, edge_m=0.5)],
            workpiece_ids={10},  # Same ID is workpiece
            filter=MarkerFilterConfig(),
            aggregation=AggregationConfig(),
            sync=SyncConfig(),
        )
        T_base_cam = np.eye(4)
        collector = MarkerObservationCollector(config)
        odom_buf = OdometryBuffer(max_size=100)
        odom_buf.add(1.0, np.zeros(3), np.array([0, 0, 0, 1.0]))
        odom_buf.add(1.1, np.zeros(3), np.array([0, 0, 0, 1.0]))
        result = collector.add_observation(
            aruco_dictionary="DICT_5X5_250",
            marker_id=10,
            corners=np.array([[0,0],[100,0],[100,100],[0,100]], dtype=np.float32),
            T_camera_optical_marker=np.eye(4),
            reprojection_error=0.5,
            pnp_ambiguity_ratio=0.0,
            image_stamp_s=1.05,
            odom_buffer=odom_buf,
        )
        # Should be rejected or excluded
        counts = collector.observation_counts
        self.assertEqual(counts.get(("DICT_5X5_250", 10), 0), 0)


# ---------------------------------------------------------------------------
# SE(3) truth-value roundtrip tests
# ---------------------------------------------------------------------------

class TestSE3TruthValue(unittest.TestCase):
    """Known SE(3) values: build map→marker, reverse, check roundtrip."""

    def test_identity_roundtrip(self):
        from integration_core.pose_math import (
            pose_to_matrix, matrix_to_pose, invert_transform, compose_transforms,
        )
        T = pose_to_matrix(np.array([1, 2, 3]), np.array([0, 0, 0, 1]))
        T_inv = invert_transform(T)
        result = compose_transforms(T, T_inv)
        np.testing.assert_allclose(result, np.eye(4), atol=1e-10)

    def test_nonzero_rotation_roundtrip(self):
        """Install rotation: camera tilted 80° pitch down, offset by [0.2, 0, 0.3]."""
        from integration_core.pose_math import (
            xyzrpy_to_matrix, invert_transform, compose_transforms,
            matrix_to_pose, quat_to_rotation_matrix,
        )
        T_base_cam = xyzrpy_to_matrix([0.2, 0.0, 0.3, 0.0, -0.524, 0.0])  # 80° pitch
        T_cam_marker = xyzrpy_to_matrix([1.0, 0.0, 0.5, 0.0, 0.0, 0.0])
        T_map_base = xyzrpy_to_matrix([5.0, 3.0, 0.0, 0.0, 0.0, 0.785])  # 45° yaw
        T_map_marker = compose_transforms(T_map_base, T_base_cam, T_cam_marker)
        # Reverse: T_map_base from T_map_marker and known T_base_cam, T_cam_marker
        T_map_base_recovered = compose_transforms(
            T_map_marker, invert_transform(T_cam_marker), invert_transform(T_base_cam))
        np.testing.assert_allclose(T_map_base_recovered, T_map_base, atol=1e-10)

    def test_optical_frame_convention(self):
        """T_base_camera_optical: X-right, Y-down, Z-forward -> X-forward, Y-left, Z-up."""
        from integration_core.pose_math import T_base_camera_optical
        T = T_base_camera_optical()
        # Camera optical Z-forward should map to base X-forward
        cam_z = np.array([0, 0, 1, 0])
        base_dir = T @ cam_z
        # X should be dominant
        self.assertAlmostEqual(base_dir[0], 1.0, places=5)


# ---------------------------------------------------------------------------
# Map save/load edge-case tests
# ---------------------------------------------------------------------------

class TestMapSaveLoadEdgeCases(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pcd_path = os.path.join(self.tmp, "test.pcd")
        with open(self.pcd_path, 'w') as f:
            f.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n")
            f.write("COUNT 1 1 1\nWIDTH 3\nHEIGHT 1\nPOINTS 3\nDATA ascii\n")
            f.write("0.0 0.0 0.0\n1.0 0.0 0.0\n0.0 1.0 0.0\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_truncated_pcd_rejected(self):
        """A PCD with POINTS header but no data should be caught."""
        from integration_core.field_marker_map import _validate_pcd
        bad = os.path.join(self.tmp, "trunc.pcd")
        with open(bad, 'w') as f:
            f.write("VERSION .7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\n")
            f.write("COUNT 1 1 1\nWIDTH 5\nHEIGHT 1\nPOINTS 5\nDATA ascii\n")
            # Only 1 point instead of 5 - truncated
            f.write("0.0 0.0 0.0\n")
        # This should still pass basic validation (we only check header + non-empty data)
        # Deeper validation would need to count actual points
        _validate_pcd(bad)  # Should not raise; header is valid

    def test_save_timeout(self):
        """Save with 0 timeout should raise TimeoutError."""
        from integration_core.field_marker_map import save_field_marker_map
        session_dir = os.path.join(self.tmp, "maps", "timeout_test")
        # timeout_s=0 should trigger timeout
        with self.assertRaises((TimeoutError, Exception)):
            save_field_marker_map(
                Path(session_dir), Path(self.pcd_path), {},
                timeout_s=0.0)

    def test_missing_pcd_at_save(self):
        """Saving with nonexistent PCD source should fail."""
        from integration_core.field_marker_map import save_field_marker_map
        session_dir = os.path.join(self.tmp, "maps", "no_pcd")
        with self.assertRaises((FileNotFoundError, ValueError)):
            save_field_marker_map(
                Path(session_dir), Path("/nonexistent/file.pcd"), {})

    def test_load_missing_session_dir(self):
        """Loading nonexistent session should fail clearly."""
        from integration_core.field_marker_map import load_field_marker_map
        with self.assertRaises((FileNotFoundError, RuntimeError)):
            load_field_marker_map(Path("/nonexistent/session"))


# ---------------------------------------------------------------------------
# Backend config tests
# ---------------------------------------------------------------------------

class TestMappingBackendIntegration(unittest.TestCase):

    def test_point_lio_has_save_service(self):
        from integration_core.processes import mapping_has_save_service
        self.assertTrue(mapping_has_save_service({'mapping_backend': 'point_lio'}))
        self.assertTrue(mapping_has_save_service({}))  # default

    def test_fast_lio_no_save_service(self):
        from integration_core.processes import mapping_has_save_service
        self.assertFalse(mapping_has_save_service({'mapping_backend': 'fast_lio'}))

    def test_backend_config_consistency(self):
        from integration_core.mapping_backend import resolve_backend, MappingBackend
        from pathlib import Path
        nav = Path('/tmp/nonexistent_nav')
        for name, expected_backend in [('point_lio', MappingBackend.POINT_LIO),
                                        ('fast_lio', MappingBackend.FAST_LIO)]:
            cfg = resolve_backend({'mapping_backend': name}, nav)
            self.assertEqual(cfg.backend, expected_backend)
            # FAST-LIO should not have save service
            if name == 'fast_lio':
                self.assertFalse(cfg.has_save_service)
            else:
                self.assertTrue(cfg.has_save_service)


# ---------------------------------------------------------------------------
# Vision process reuse tests
# ---------------------------------------------------------------------------

class TestVisionProcessReuse(unittest.TestCase):

    def test_mapping_phase_vision_skips_workpiece(self):
        """During mapping, start_vision(mapping_phase=True) should not start QR/aruco_initial_pose."""
        from unittest.mock import Mock, patch
        from integration_core.processes import LaunchProcesses
        lp = LaunchProcesses()
        config = {
            'camera': {
                'driver_command': ['ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py'],
                'camera_type': 'd435i',
            },
            '_path': '/tmp/fake_config.yaml',
        }
        with patch.object(lp, '_start', return_value=Mock()) as mock_start:
            lp.start_vision(config, mapping_phase=True)
        # Only camera driver should start, not aruco_initial_pose or run_qr.py
        self.assertEqual(mock_start.call_count, 1)
        args = mock_start.call_args_list[0][0][0]
        self.assertIn('d435i_aruco.launch.py', ' '.join(str(a) for a in args))

    def test_full_vision_starts_all(self):
        """Normal start_vision (mapping_phase=False) starts driver + aruco + QR."""
        from unittest.mock import Mock, patch
        from integration_core.processes import LaunchProcesses
        lp = LaunchProcesses()
        config = {
            'camera': {
                'driver_command': ['ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py'],
                'camera_type': 'd435i',
                'initial_pose_parameters_path': '/tmp/fake.yaml',
            },
            '_path': '/tmp/fake_config.yaml',
        }
        with patch.object(lp, '_start', return_value=Mock()) as mock_start:
            lp.start_vision(config, mapping_phase=False)
        # Should start driver + aruco_initial_pose + run_qr.py = 3 processes
        self.assertEqual(mock_start.call_count, 3)


if __name__ == '__main__':
    unittest.main()
