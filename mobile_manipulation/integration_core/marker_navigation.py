"""Marker-only survey, initial localization and direct differential-drive travel."""
from collections import deque
import math
from pathlib import Path

import numpy as np

from .aruco_detection import dictionary_size
from .config_files import read_document
from .motion import wrap, xyzrpy_matrix
from .pose_math import (average_quaternions, invert_transform, matrix_to_pose,
                        pose_to_matrix, quat_angular_distance)
from .qr_model import square_points


def finite_vector(value, length, label):
    if (not isinstance(value, (list, tuple, np.ndarray)) or len(value) != length
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.number))
                   or not math.isfinite(float(v)) for v in value)):
        raise ValueError(label + '必须为%d个有限数值' % length)
    return np.asarray(value, dtype=float)


def read_config(path):
    path = Path(path).resolve()
    c = read_document(path)
    if not isinstance(c, dict):
        raise ValueError('配置必须为YAML对象')
    count = dictionary_size(c['dictionary'])
    ids = [i for pair in c['regions'].values() for i in pair] + c['corner_ids']
    if (set(c['regions']) != {'start', 'storage', 'assembly'}
            or any(len(pair) != 2 for pair in c['regions'].values())
            or len(c['corner_ids']) != 4 or len(set(ids)) != len(ids)
            or any(type(i) is not int or not 0 <= i < count for i in ids)):
        raise ValueError('三区域各需两个ID，四个角点ID不能重复或超出字典')
    edges = c.get('marker_edges_m')
    if ('marker_edge_m' in c or not isinstance(edges, dict) or set(edges) != set(ids)
            or any(type(i) is not int for i in edges)
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(v) or v <= 0 for v in edges.values())):
        raise ValueError('marker_edges_m必须为每个Marker ID明确配置正数边长；不能使用统一marker_edge_m')
    for group in (c['sampling'], c['navigation']):
        for key, value in group.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(key + '必须为正数')
    for key in ('max_sync_error_s', 'max_odom_age_s', 'max_image_age_s'):
        if isinstance(c[key], bool) or not isinstance(c[key], (int, float)) or not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(key + '必须为正数')
    finite_vector([c['marker_height_m'], c['image_time_offset_s']], 2, '高度/时差')
    if np.any(finite_vector(c['arena_size_m'], 2, '场地尺寸') <= 0):
        raise ValueError('场地尺寸必须为正数')
    for key in ('image_topic', 'camera_info_topic', 'odom_topic', 'cmd_vel_topic',
                'camera_optical_frame', 'odom_frame', 'base_frame', 'map_frame'):
        if not isinstance(c[key], str) or not c[key].strip():
            raise ValueError(key + '不能为空')
    s, n = c['sampling'], c['navigation']
    if any(type(s[k]) is not int for k in ('min_samples', 'max_samples_per_marker')) or not 3 <= s['min_samples'] <= s['max_samples_per_marker']:
        raise ValueError('采样数量必须为整数，且3<=min_samples<=max_samples_per_marker')
    if not (n['min_speed_m_s'] <= n['max_speed_m_s'] and
            n['min_turn_rate_rad_s'] <= n['max_yaw_rate_rad_s'] and
            0 < n['turn_exit_rad'] < n['turn_enter_rad'] < math.pi):
        raise ValueError('速度上下限或转向迟滞参数不正确')
    ext = read_document(path.parent / c['extrinsics_file'])
    if not isinstance(ext, dict):
        raise ValueError('相机外参文件必须为YAML对象')
    c['base_from_camera_xyzrpy'] = finite_vector(
        ext.get('base_from_camera_xyzrpy'), 6, '相机到底盘外参base_from_camera_xyzrpy').tolist()
    c['output_dir'] = str((path.parent / c['output_dir']).resolve())
    return c


def planar(T):
    return float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0])


def plane_matrix(pose):
    x, y, yaw = finite_vector(pose, 3, '平面位姿')
    return xyzrpy_matrix([x, y, 0, 0, 0, yaw])


def robust_pose(transforms, translation_limit, rotation_limit):
    """Median translation tolerates an isolated bad PnP solution."""
    pairs = [matrix_to_pose(T) for T in transforms]
    translations = np.array([p[0] for p in pairs])
    quaternions = [p[1] for p in pairs]
    center = np.median(translations, axis=0)
    rotation = average_quaternions(quaternions)
    keep = [i for i, (t, q) in enumerate(pairs)
            if np.linalg.norm(t-center) <= translation_limit
            and quat_angular_distance(rotation, q) <= rotation_limit]
    if not keep:
        return None, 0, float('inf')
    position = np.mean(translations[keep], axis=0)
    rotation = average_quaternions([quaternions[i] for i in keep])
    spread = float(np.max(np.linalg.norm(translations[keep]-position, axis=1)))
    return pose_to_matrix(position, rotation), len(keep), spread


def solve_marker(marker_id, corners, K, D, c, cv):
    """IPPE square candidates; never silently select a distinct near-equal pose."""
    points = square_points(c['marker_edges_m'][marker_id])
    corners = np.asarray(corners, dtype=float).reshape(4, 2)
    area = abs(float(cv.contourArea(corners.astype(np.float32))))
    s = c['sampling']
    if area < s['min_area_px']:
        return None
    result = cv.solvePnPGeneric(points, corners, K, D, flags=cv.SOLVEPNP_IPPE_SQUARE)
    candidates = []
    if not result[0]:
        return None
    base_camera = xyzrpy_matrix(c['base_from_camera_xyzrpy'])
    for rotation, translation in zip(result[1], result[2]):
        success, rotation, translation = cv.solvePnP(points, corners, K, D,
            rotation.copy(), translation.copy(), True, flags=cv.SOLVEPNP_ITERATIVE)
        if not success:
            continue
        T = np.eye(4)
        T[:3, :3] = cv.Rodrigues(rotation)[0]
        T[:3, 3] = np.asarray(translation).reshape(3)
        if not np.all(np.isfinite(T)) or np.linalg.norm(T[:3, 3]) > s['max_distance_m']:
            continue
        camera_points = (T[:3, :3] @ points.T).T + T[:3, 3]
        if np.any(camera_points[:, 2] <= 0) or np.dot(T[:3, 2], T[:3, 3]) >= 0:
            continue
        if (base_camera @ T)[2, 2] < math.cos(s['max_normal_tilt_rad']):
            continue
        projected = cv.projectPoints(points, rotation, translation, K, D)[0].reshape(4, 2)
        error = float(np.sqrt(np.mean(np.sum((projected-corners)**2, axis=1))))
        if math.isfinite(error) and error <= s['max_reprojection_error_px']:
            candidates.append((error, T))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    error, best = candidates[0]
    for other_error, other in candidates[1:]:
        if other_error-error > s['ambiguity_margin_px']:
            continue
        if (np.linalg.norm(best[:3, 3]-other[:3, 3]) > s['translation_inlier_m']
                or quat_angular_distance(matrix_to_pose(best)[1], matrix_to_pose(other)[1]) > s['rotation_inlier_rad']):
            return None
    return best, error


class Survey:
    def __init__(self, config):
        self.c = config
        self.ids = sorted(set(config['corner_ids'] + [i for pair in config['regions'].values() for i in pair]))
        self.samples = {i: deque(maxlen=config['sampling']['max_samples_per_marker']) for i in self.ids}
        self.last_stamp = {}
        self.goals = {}

    def add(self, marker_id, stamp, odom_base, camera_marker):
        if not math.isfinite(stamp) or marker_id not in self.samples or stamp-self.last_stamp.get(marker_id, -math.inf) < self.c['sampling']['interval_s']:
            return False
        transform = odom_base @ xyzrpy_matrix(self.c['base_from_camera_xyzrpy']) @ camera_marker
        if not np.all(np.isfinite(transform)):
            return False
        self.samples[marker_id].append(transform.copy())
        self.last_stamp[marker_id] = stamp
        return True

    def record_goal(self, region, odom_base):
        if region not in self.c['regions']:
            raise ValueError('未知区域: '+region)
        self.goals[region] = {'pose': list(planar(odom_base)), 'source': 'manual_parking_pose'}

    def document(self):
        s, markers = self.c['sampling'], []
        for marker_id, samples in self.samples.items():
            if not samples:
                continue
            T, n, spread = robust_pose(list(samples), s['translation_inlier_m'], s['rotation_inlier_rad'])
            if T is None:
                continue
            position, quaternion = matrix_to_pose(T)
            markers.append(dict(id=marker_id, edge_m=self.c['marker_edges_m'][marker_id],
                                position=position.tolist(), quaternion=quaternion.tolist(),
                                valid=n >= s['min_samples'], samples=len(samples), inliers=n, spread_m=spread))
        valid = {m['id'] for m in markers if m['valid']}
        return dict(kind='marker_only_map', version=2, frame_id=self.c['map_frame'],
                    frame_basis='capture_odometry', dictionary=self.c['dictionary'],
                    marker_edges_m=self.c['marker_edges_m'].copy(),
                    arena_size_m=self.c['arena_size_m'], marker_height_reference_m=self.c['marker_height_m'],
                    corner_ids=self.c['corner_ids'], corner_order_known=False,
                    regions=self.c['regions'], markers=markers, goals=self.goals.copy(),
                    missing_ids=sorted(set(self.ids)-valid), complete=set(self.ids)==valid,
                    capture_base_from_camera_xyzrpy=self.c['base_from_camera_xyzrpy'])


def read_map(path, config):
    doc = read_document(path)
    if not isinstance(doc, dict) or doc.get('kind') != 'marker_only_map':
        raise ValueError('不是Marker独立地图')
    if doc.get('version') != 2:
        raise ValueError('需要记录逐码尺寸的v2地图；旧统一尺寸地图请按新尺寸重新采集')
    if doc.get('fault'):
        raise ValueError('该采集会话发生里程计中断/重置，请检查或重新采集: '+str(doc['fault']))
    if (doc.get('dictionary') != config['dictionary'] or doc.get('marker_edges_m') != config['marker_edges_m']
            or doc.get('corner_ids') != config['corner_ids']
            or doc.get('regions') != config['regions'] or doc.get('frame_id') != config['map_frame']):
        raise ValueError('地图的字典/码尺寸/区域ID/地图坐标系与配置不一致')
    poses, seen = {}, set()
    allowed = set(config['corner_ids'] + [i for pair in config['regions'].values() for i in pair])
    for m in doc['markers']:
        marker_id = m['id']
        if type(marker_id) is not int or marker_id not in allowed or marker_id in seen:
            raise ValueError('地图含重复或未知ID')
        if m.get('edge_m') != config['marker_edges_m'][marker_id]:
            raise ValueError('地图中的Marker边长与当前配置不一致: '+str(marker_id))
        seen.add(marker_id)
        p = finite_vector(m['position'], 3, 'Marker位置')
        q = finite_vector(m['quaternion'], 4, 'Marker四元数')
        if abs(np.linalg.norm(q)-1) > 1e-3:
            raise ValueError('Marker四元数未归一化')
        if m.get('valid') is True:
            poses[marker_id] = pose_to_matrix(p, q)
    if not any(i in poses for i in config['regions']['start']):
        raise ValueError('地图尚未采集有效的出发区标记')
    for region, goal in doc['goals'].items():
        if region not in config['regions']:
            raise ValueError('地图包含未知区域停车点')
        finite_vector(goal['pose'], 3, '区域停车点')
    return doc, poses


class InitialLocalization:
    """Estimate map->odom once from start-area markers; then keep it fixed."""
    def __init__(self, config, marker_poses):
        self.c, self.marker_poses = config, marker_poses
        self.candidates = deque(maxlen=40)
        self.transform = None
        self.last_stamp = -math.inf

    def observe(self, stamp, odom_base, observations):
        if self.transform is not None or stamp-self.last_stamp < self.c['sampling']['interval_s']:
            return self.transform
        estimates = []
        for marker_id, camera_marker in observations:
            if marker_id not in self.c['regions']['start'] or marker_id not in self.marker_poses:
                continue
            odom_marker = odom_base @ xyzrpy_matrix(self.c['base_from_camera_xyzrpy']) @ camera_marker
            estimates.append(plane_matrix(planar(self.marker_poses[marker_id] @ invert_transform(odom_marker))))
        if not estimates:
            return None
        s = self.c['sampling']
        T, n, _ = robust_pose(estimates, s['translation_inlier_m'], s['rotation_inlier_rad'])
        if T is None or n != len(estimates):
            return None
        self.last_stamp = stamp
        self.candidates.append((stamp, T))
        recent = [pose for t, pose in self.candidates if 0 <= stamp-t <= 5.0]
        T, n, _ = robust_pose(recent, s['translation_inlier_m'], s['rotation_inlier_rad'])
        if T is not None and n >= s['min_samples']:
            self.transform = plane_matrix(planar(T))
        return self.transform


class PointFollower:
    """Aim at the destination from the current pose, without returning to an old path."""
    def __init__(self, goal, settings):
        self.goal = finite_vector(goal, 3, '目标位姿')
        self.s = settings
        self.turning, self.done, self.v = True, False, 0.0

    def stop(self):
        self.v = 0.0

    def command(self, pose, dt):
        x, y, yaw = finite_vector(pose, 3, '车辆位姿')
        if self.done:
            return 0.0, 0.0, 'ARRIVED'
        dx, dy = self.goal[0]-x, self.goal[1]-y
        distance = math.hypot(dx, dy)
        s = self.s
        error = wrap(math.atan2(dy, dx)-yaw)
        if distance <= s['position_tolerance_m']:
            self.v = 0.0
            error = wrap(self.goal[2]-yaw)
            if abs(error) <= s['yaw_tolerance_rad']:
                self.done = True
                return 0.0, 0.0, 'ARRIVED'
            turning = True
        else:
            if self.turning and abs(error) < s['turn_exit_rad']:
                self.turning = False
            elif abs(error) > s['turn_enter_rad']:
                self.turning = True
            turning = self.turning
        angular = min(s['max_yaw_rate_rad_s'], abs(error)*s['heading_gain'])
        if turning:
            self.v = 0.0
            angular = max(s['min_turn_rate_rad_s'], angular)
            return 0.0, math.copysign(angular, error), 'TURNING'
        desired = min(s['max_speed_m_s'], max(s['min_speed_m_s'], s['position_gain']*distance))
        desired *= max(0.0, math.cos(error))
        self.v = min(desired, self.v+s['acceleration_m_s2']*max(0.0, min(dt, 0.2)))
        return self.v, math.copysign(angular, error), 'DRIVING'
