"""SE(3) math utilities: SLERP, SO(3) averaging, quaternion helpers.

All quaternions are stored as (x, y, z, w).
All transforms use the convention T_A_B: converts B-frame coords into A-frame.
Units: meters, radians.
"""
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Quaternion helpers  (x, y, z, w)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit quaternion; raises on zero norm."""
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise ValueError("Cannot normalize zero-length quaternion")
    return q / n


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternions), (x,y,z,w) convention."""
    q = np.asarray(q, dtype=float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2, (x,y,z,w) convention."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
    ])


def quat_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Unit quaternion (x,y,z,w) -> 3x3 rotation matrix."""
    q = quat_normalize(q)
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z),     2*(x*y - z*w),     2*(x*z + y*w)],
        [    2*(x*y + z*w), 1 - 2*(x*x + z*z),     2*(y*z - x*w)],
        [    2*(x*z - y*w),     2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def rotation_matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix -> unit quaternion (x,y,z,w).

    Uses Shepperd's method for numerical stability.
    """
    R = np.asarray(R, dtype=float)
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return quat_normalize(q)


def quat_angle(q: np.ndarray) -> float:
    """Total rotation angle in radians [0, pi]."""
    q = quat_normalize(q)
    w_clamped = max(-1.0, min(1.0, abs(q[3])))
    return 2.0 * math.acos(w_clamped)


def quat_angular_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angular distance between two orientations in radians [0, pi]."""
    q_diff = quat_multiply(quat_conjugate(q1), q2)
    return quat_angle(q_diff)


# ---------------------------------------------------------------------------
# SLERP
# ---------------------------------------------------------------------------

def slerp(q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions.

    Parameters
    ----------
    q1, q2 : (x, y, z, w) unit quaternions
    t : interpolation parameter in [0, 1]

    Returns
    -------
    Interpolated unit quaternion (x, y, z, w).
    """
    q1 = quat_normalize(np.asarray(q1, dtype=float))
    q2 = quat_normalize(np.asarray(q2, dtype=float))

    dot = float(np.dot(q1, q2))
    # Ensure shortest path
    if dot < 0.0:
        q2 = -q2
        dot = -dot

    dot = min(dot, 1.0)

    if dot > 0.9995:
        # Very close: linear interpolation + renormalize
        result = q1 + t * (q2 - q1)
        return quat_normalize(result)

    theta_0 = math.acos(dot)
    theta = theta_0 * t
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)

    s1 = math.cos(theta) - dot * sin_theta / sin_theta_0
    s2 = sin_theta / sin_theta_0

    return quat_normalize(s1 * q1 + s2 * q2)


# ---------------------------------------------------------------------------
# SE(3) pose representation
# ---------------------------------------------------------------------------

def pose_to_matrix(translation: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    """Build 4x4 homogeneous transform from translation + quaternion (x,y,z,w)."""
    T = np.eye(4)
    T[:3, :3] = quat_to_rotation_matrix(quaternion)
    T[:3, 3] = np.asarray(translation, dtype=float)
    return T


def matrix_to_pose(T: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (translation, quaternion_xyzw) from 4x4 homogeneous transform."""
    T = np.asarray(T, dtype=float)
    translation = T[:3, 3].copy()
    quaternion = rotation_matrix_to_quat(T[:3, :3])
    return translation, quaternion


def invert_transform(T: np.ndarray) -> np.ndarray:
    """Invert a 4x4 homogeneous rigid-body transform."""
    T = np.asarray(T, dtype=float)
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def compose_transforms(*transforms: np.ndarray) -> np.ndarray:
    """Chain 4x4 transforms left to right: T_result = T1 @ T2 @ ... @ Tn."""
    result = np.eye(4)
    for T in transforms:
        result = result @ np.asarray(T, dtype=float)
    return result


# ---------------------------------------------------------------------------
# Pose interpolation (for time-sync)
# ---------------------------------------------------------------------------

def interpolate_pose(
    t_query: float,
    t1: float, translation1: np.ndarray, quaternion1: np.ndarray,
    t2: float, translation2: np.ndarray, quaternion2: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate SE(3) pose: linear for translation, SLERP for rotation.

    Parameters
    ----------
    t_query : query timestamp (same units as t1, t2)
    t1, t2 : bracket timestamps, t1 <= t_query <= t2
    translation1/2 : (3,) position vectors
    quaternion1/2 : (x,y,z,w) unit quaternions

    Returns
    -------
    (translation, quaternion) at t_query.
    """
    dt = t2 - t1
    if dt < 1e-12:
        return np.asarray(translation1, dtype=float).copy(), quat_normalize(quaternion1)

    alpha = (t_query - t1) / dt
    alpha = max(0.0, min(1.0, alpha))

    t1_arr = np.asarray(translation1, dtype=float)
    t2_arr = np.asarray(translation2, dtype=float)
    trans = t1_arr + alpha * (t2_arr - t1_arr)

    quat = slerp(quaternion1, quaternion2, alpha)
    return trans, quat


# ---------------------------------------------------------------------------
# SO(3) averaging  (proper rotation averaging, NOT Euler averaging)
# ---------------------------------------------------------------------------

def _ensure_hemisphere(quaternions: np.ndarray) -> np.ndarray:
    """Flip quaternions to the same hemisphere as the first one."""
    q0 = quaternions[0]
    signs = np.sign(np.dot(quaternions, q0))
    signs[signs == 0] = 1.0
    return quaternions * signs[:, np.newaxis]


def average_quaternions(quaternions: Sequence[np.ndarray],
                        weights: Optional[Sequence[float]] = None) -> np.ndarray:
    """Compute the weighted average quaternion via the eigenvalue method.

    Uses the approach of Markley et al. (2007): form the weighted outer-product
    matrix M = sum(w_i * q_i * q_i^T), then the average is the eigenvector
    corresponding to the largest eigenvalue.

    Parameters
    ----------
    quaternions : sequence of (x,y,z,w) quaternions
    weights : optional weights (default: uniform)

    Returns
    -------
    Average unit quaternion (x,y,z,w).
    """
    Q = np.array([quat_normalize(q) for q in quaternions], dtype=float)
    if len(Q) == 0:
        raise ValueError("Cannot average zero quaternions")
    if len(Q) == 1:
        return Q[0].copy()

    Q = _ensure_hemisphere(Q)

    if weights is None:
        w = np.ones(len(Q))
    else:
        w = np.asarray(weights, dtype=float)
        if len(w) != len(Q):
            raise ValueError("Weight count must match quaternion count")

    # Weighted outer-product accumulation matrix (4x4)
    M = np.zeros((4, 4))
    for qi, wi in zip(Q, w):
        M += wi * np.outer(qi, qi)

    eigenvalues, eigenvectors = np.linalg.eigh(M)
    # Largest eigenvalue is the last one from eigh (ascending order)
    avg = eigenvectors[:, -1]
    return quat_normalize(avg)


def quaternion_dispersion(quaternions: Sequence[np.ndarray],
                          mean_q: Optional[np.ndarray] = None) -> float:
    """Compute angular dispersion (max angular distance from mean) in radians."""
    Q = np.array([quat_normalize(q) for q in quaternions], dtype=float)
    if mean_q is None:
        mean_q = average_quaternions(Q)
    else:
        mean_q = quat_normalize(mean_q)

    max_angle = 0.0
    for qi in Q:
        angle = quat_angular_distance(mean_q, qi)
        if angle > max_angle:
            max_angle = angle
    return max_angle


def translation_dispersion(translations: Sequence[np.ndarray],
                           mean_t: Optional[np.ndarray] = None) -> float:
    """Compute max Euclidean distance from the mean translation in meters."""
    T = np.array(translations, dtype=float)
    if mean_t is None:
        mean_t = T.mean(axis=0)
    else:
        mean_t = np.asarray(mean_t, dtype=float)

    distances = np.linalg.norm(T - mean_t, axis=1)
    return float(np.max(distances))


def reject_outlier_poses(
    translations: List[np.ndarray],
    quaternions: List[np.ndarray],
    max_translation_dev_m: float,
    max_rotation_dev_rad: float,
) -> Tuple[List[int], List[int]]:
    """Separate inlier and outlier indices based on deviation from mean pose.

    Returns
    -------
    (inlier_indices, outlier_indices)
    """
    if not translations or not quaternions:
        return [], []

    mean_t = np.mean(translations, axis=0)
    mean_q = average_quaternions(quaternions)

    inliers = []
    outliers = []
    for i, (ti, qi) in enumerate(zip(translations, quaternions)):
        t_dev = float(np.linalg.norm(np.asarray(ti) - mean_t))
        r_dev = quat_angular_distance(mean_q, qi)
        if t_dev <= max_translation_dev_m and r_dev <= max_rotation_dev_rad:
            inliers.append(i)
        else:
            outliers.append(i)
    return inliers, outliers


# ---------------------------------------------------------------------------
# Frame conversions
# ---------------------------------------------------------------------------

def T_base_camera_optical() -> np.ndarray:
    """Static transform from camera optical frame to robot base frame.

    Camera optical: X-right, Y-down, Z-forward.
    Robot base:     X-forward, Y-left, Z-up.

    Returns the 4x4 T_base_optical that converts optical-frame coords
    into base-frame coords.
    """
    # optical Z -> base X  (forward)
    # optical -X -> base Y (left)
    # optical -Y -> base Z (up)
    R = np.array([
        [0,  0,  1],   # base X = optical Z
        [-1, 0,  0],   # base Y = -optical X
        [0, -1,  0],   # base Z = -optical Y
    ], dtype=float)
    T = np.eye(4)
    T[:3, :3] = R
    # No translation component: mount offset is a separate extrinsic calibration
    return T


def xyzrpy_to_matrix(xyzrpy: Sequence[float]) -> np.ndarray:
    """Convert [x, y, z, roll, pitch, yaw] to 4x4 homogeneous transform.

    Extrinsic X-Y-Z (RPY) convention, matching ROS tf2.
    """
    x, y, z, roll, pitch, yaw = xyzrpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [  -sp,           cp*sr,           cp*cr],
    ])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [x, y, z]
    return T
