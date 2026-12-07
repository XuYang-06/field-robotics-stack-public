import copy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from integration_core.config_files import write_document
from integration_core.marker_navigation import (InitialLocalization, PointFollower, Survey,
    plane_matrix, planar, read_config, read_map, robust_pose, solve_marker)
from integration_core.motion import xyzrpy_matrix
from integration_core.pose_math import invert_transform
from integration_core.qr_model import square_points


def config():
    c = yaml.safe_load((Path(__file__).parents[1]/'config/marker_navigation.yaml').read_text())
    c['base_from_camera_xyzrpy'] = [0.2, -0.1, 1.0, math.pi, 0, 0]
    return c


class MarkerNavigationTests(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.camera = xyzrpy_matrix(self.c['base_from_camera_xyzrpy'])

    def observe(self, odom_base, map_marker, map_odom=None):
        if map_odom is None:
            map_odom = np.eye(4)
        return invert_transform(self.camera) @ invert_transform(map_odom @ odom_base) @ map_marker

    def test_survey_rigid_camera_offset_and_turns(self):
        survey = Survey(self.c)
        marker = xyzrpy_matrix([2, 1, .05, 0, 0, .7])
        for i in range(12):
            base = plane_matrix([i*.05, -.1, i*.03])
            self.assertTrue(survey.add(72, 1+i*.2, base, self.observe(base, marker)))
        record = survey.document()['markers'][0]
        self.assertTrue(record['valid'])
        np.testing.assert_allclose(record['position'], marker[:3, 3], atol=1e-10)
        self.assertFalse(survey.document()['corner_order_known'])
        self.assertNotIn('pcd', str(survey.document()))

    def test_samples_are_bounded_duplicates_ignored_and_parking_not_guessed(self):
        c = copy.deepcopy(self.c)
        c['sampling']['max_samples_per_marker'] = 10
        survey = Survey(c)
        for i in range(20):
            survey.add(74, i*.2, np.eye(4), np.eye(4))
            self.assertFalse(survey.add(74, i*.2, np.eye(4), np.eye(4)))
        self.assertEqual(len(survey.samples[74]), 10)
        self.assertEqual(survey.document()['goals'], {})
        survey.record_goal('storage', plane_matrix([4, 5, .8]))
        np.testing.assert_allclose(survey.document()['goals']['storage']['pose'], [4, 5, .8])
        self.assertFalse(survey.add(74, float('nan'), np.eye(4), np.eye(4)))

    def test_outlier_does_not_shift_robust_position(self):
        normal = plane_matrix([1, 2, .3])
        outlier = plane_matrix([100, 200, .3])
        mean, count, spread = robust_pose([normal]*10+[outlier], .15, .18)
        self.assertEqual(count, 10)
        np.testing.assert_allclose(mean, normal, atol=1e-10)
        self.assertLess(spread, 1e-8)

    def test_restart_localizes_from_start_and_then_ignores_camera_loss(self):
        marker = xyzrpy_matrix([2, 1, .05, 0, 0, .7])
        actual_map_odom = plane_matrix([5, -3, .6])
        localization = InitialLocalization(self.c, {72: marker})
        for i in range(10):
            base = plane_matrix([i*.02, .1, i*.01])
            localization.observe(i*.2, base, [(72, self.observe(base, marker, actual_map_odom))])
        np.testing.assert_allclose(localization.transform, actual_map_odom, atol=1e-10)
        unchanged = localization.transform.copy()
        localization.observe(99, np.eye(4), [])
        np.testing.assert_array_equal(localization.transform, unchanged)

    def test_non_start_markers_cannot_initialize(self):
        localization = InitialLocalization(self.c, {74: np.eye(4)})
        for i in range(10):
            localization.observe(i*.2, np.eye(4), [(74, np.eye(4))])
        self.assertIsNone(localization.transform)

    def test_conflicting_start_pair_cannot_initialize(self):
        localization = InitialLocalization(self.c, {72: plane_matrix([0, 0, 0]), 73: plane_matrix([5, 0, 0])})
        for i in range(10):
            localization.observe(i*.2, np.eye(4), [(72, np.eye(4)), (73, np.eye(4))])
        self.assertIsNone(localization.transform)

    def test_map_roundtrip_and_no_fake_start_pose(self):
        survey = Survey(self.c)
        for i in range(10):
            survey.add(72, i*.2, np.eye(4), np.eye(4))
        survey.record_goal('assembly', plane_matrix([2, 3, .4]))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.yaml'
            write_document(path, survey.document())
            doc, poses = read_map(path, self.c)
            self.assertEqual(set(poses), {72})
            self.assertEqual(doc['goals']['assembly']['source'], 'manual_parking_pose')
            doc['fault'] = 'ODOMETRY_ORIGIN_JUMP'
            write_document(path, doc)
            with self.assertRaises(ValueError): read_map(path, self.c)

    def test_invalid_map_geometry_rejected(self):
        survey = Survey(self.c)
        for i in range(10):survey.add(72, i*.2, np.eye(4), np.eye(4))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)/'map.yaml'
            for mutation in ('duplicate', 'nan', 'size', 'record_size'):
                doc = survey.document()
                if mutation == 'duplicate':doc['markers'].append(copy.deepcopy(doc['markers'][0]))
                if mutation == 'nan':doc['markers'][0]['position'][0] = float('nan')
                if mutation == 'size':doc['marker_edges_m'][72] = .2
                if mutation == 'record_size':doc['markers'][0]['edge_m'] = .5
                write_document(p, doc)
                with self.assertRaises(ValueError):read_map(p, self.c)

    def test_closed_loop_goes_directly_to_goal_and_stays_arrived(self):
        controller = PointFollower([3, 2, .8], self.c['navigation'])
        pose = np.array([0., 0., math.pi])
        for i in range(2000):
            v, w, state = controller.command(pose, .02)
            self.assertGreaterEqual(v, 0)
            self.assertLessEqual(v, .8)
            self.assertLessEqual(abs(w), .8)
            if state == 'TURNING':self.assertGreaterEqual(abs(w), .25)
            pose += np.array([v*math.cos(pose[2]), v*math.sin(pose[2]), w])*.02
            if state == 'ARRIVED':break
        self.assertEqual(state, 'ARRIVED')
        self.assertLess(np.linalg.norm(pose[:2]-[3, 2]), .21)
        self.assertEqual(controller.command([3.3, 2, .8], .02), (0., 0., 'ARRIVED'))

    def test_displaced_robot_aims_at_destination_not_old_path(self):
        controller = PointFollower([4, 0, 0], self.c['navigation'])
        for _ in range(20):controller.command([1, 0, 0], .02)
        v, w, _ = controller.command([2, 1, 0], .02)
        self.assertGreater(v, 0)
        self.assertLess(w, 0)
        controller.stop()
        self.assertLessEqual(controller.command([2, 1, 0], .02)[0], .0121)

    def test_config_requires_real_extrinsics_and_valid_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            c = config()
            c['extrinsics_file'] = 'extrinsics.yaml'
            write_document(p/'config.yaml', c)
            write_document(p/'extrinsics.yaml', {'base_from_camera_xyzrpy': None})
            with self.assertRaises(ValueError):read_config(p/'config.yaml')
            write_document(p/'extrinsics.yaml', {'base_from_camera_xyzrpy': c['base_from_camera_xyzrpy']})
            self.assertEqual(read_config(p/'config.yaml')['marker_edges_m'][72], .3)
            self.assertEqual(read_config(p/'config.yaml')['marker_edges_m'][78], .5)
            c['regions']['storage'] = [72, 75]
            write_document(p/'config.yaml', c)
            with self.assertRaises(ValueError):read_config(p/'config.yaml')

    def test_horizontal_marker_pnp_with_real_opencv(self):
        import cv2
        K = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1.]])
        marker = xyzrpy_matrix([.3, .15, .05, 0, 0, .2])
        actual = self.observe(np.eye(4), marker)
        for marker_id, edge_m in ((72, .3), (78, .5), (81, .5)):
            with self.subTest(marker_id=marker_id):
                corners = cv2.projectPoints(square_points(edge_m), cv2.Rodrigues(actual[:3, :3])[0], actual[:3, 3], K, np.zeros(5))[0].reshape(4, 2)
                found = solve_marker(marker_id, corners, K, np.zeros(5), self.c, cv2)
                self.assertIsNotNone(found)
                np.testing.assert_allclose(found[0], actual, atol=1e-6)
                self.assertLess(found[1], 1e-6)

    def test_config_rejects_missing_invalid_or_global_marker_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            write_document(p/'extrinsics.yaml', {'base_from_camera_xyzrpy': self.c['base_from_camera_xyzrpy']})
            for mutation in ('missing', 'extra', 'negative', 'nan', 'bool', 'string', 'global'):
                c = copy.deepcopy(self.c)
                c['extrinsics_file'] = 'extrinsics.yaml'
                if mutation == 'missing':del c['marker_edges_m'][78]
                if mutation == 'extra':c['marker_edges_m'][32] = .5
                if mutation == 'negative':c['marker_edges_m'][78] = -.5
                if mutation == 'nan':c['marker_edges_m'][78] = float('nan')
                if mutation == 'bool':c['marker_edges_m'][78] = True
                if mutation == 'string':c['marker_edges_m'][78] = '0.5'
                if mutation == 'global':c['marker_edge_m'] = .3
                write_document(p/'config.yaml', c)
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    read_config(p/'config.yaml')

    def test_mixed_size_map_roundtrip_rejects_old_uniform_map(self):
        survey = Survey(self.c)
        for marker_id in (72, 78):
            for i in range(10):
                survey.add(marker_id, i*.2, np.eye(4), np.eye(4))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'map.yaml'
            write_document(path, survey.document())
            doc, poses = read_map(path, self.c)
            self.assertEqual(set(poses), {72, 78})
            self.assertEqual({m['id']: m['edge_m'] for m in doc['markers']}, {72: .3, 78: .5})
            doc['version'] = 1
            doc['edge_m'] = .3
            doc.pop('marker_edges_m')
            write_document(path, doc)
            with self.assertRaisesRegex(ValueError, '重新采集'):
                read_map(path, self.c)


if __name__ == '__main__':unittest.main()
