"""Field marker mapping layer for FAST-LIO2 integration.

Collects ArUco marker observations during mapping, aggregates them with
proper SE(3) statistics, and saves/loads marker maps alongside PCD files.

Coordinate chain:
    T_map_marker(t) = T_map_base(t) * T_base_camera_optical * T_camera_optical_marker(t)

Convention:
    T_A_B means "transform that converts B-frame coordinates into A-frame coordinates."
    Quaternion order: (x, y, z, w).
    Units: meters, radians.
"""
import bisect
import copy
import hashlib
import logging
import math
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import yaml

from .pose_math import (
    T_base_camera_optical,
    average_quaternions,
    compose_transforms,
    interpolate_pose,
    invert_transform,
    matrix_to_pose,
    pose_to_matrix,
    quat_angular_distance,
    quat_normalize,
    quaternion_dispersion,
    reject_outlier_poses,
    translation_dispersion,
    xyzrpy_to_matrix,
)

logger = logging.getLogger(__name__)

_MARKERS_SCHEMA_VERSION = 1
_METADATA_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MarkerFilterConfig:
    """Thresholds for rejecting individual marker observations."""
    min_marker_area_px: float = 400.0          # minimum pixel area of detected quad
    max_marker_distance_m: float = 5.0         # maximum range to marker center
    max_viewing_angle_rad: float = math.radians(65)  # max angle between view ray and marker normal
    max_reprojection_error_px: float = 1.5     # PnP reprojection residual threshold
    max_pnp_ambiguity_ratio: float = 0.25      # ratio of alternative / primary PnP error


@dataclass
class AggregationConfig:
    """Thresholds for multi-frame marker aggregation."""
    min_observations: int = 5
    max_translation_dev_m: float = 0.05        # outlier rejection: translation
    max_rotation_dev_rad: float = math.radians(5)  # outlier rejection: rotation
    max_final_translation_dispersion_m: float = 0.03
    max_final_rotation_dispersion_rad: float = math.radians(3)


@dataclass
class SyncConfig:
    """Time synchronization parameters."""
    max_sync_error_s: float = 0.05             # maximum allowed interpolation gap


@dataclass
class MarkerWhitelistEntry:
    """A single marker that the mapping session should look for."""
    aruco_dictionary: str
    marker_id: int
    edge_m: float


@dataclass
class FieldMarkerMapConfig:
    """Top-level configuration for field marker mapping."""
    map_frame: str = "map"
    whitelist: List[MarkerWhitelistEntry] = field(default_factory=list)
    workpiece_ids: Set[int] = field(default_factory=set)  # excluded by default
    filter: MarkerFilterConfig = field(default_factory=MarkerFilterConfig)
    aggregation: AggregationConfig = field(default_factory=AggregationConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    T_base_camera_mount_xyzrpy: Optional[List[float]] = None  # extrinsic calibration
    save_timeout_s: float = 30.0


# ---------------------------------------------------------------------------
# Single-frame observation record
# ---------------------------------------------------------------------------

@dataclass
class MarkerObservation:
    """One marker seen in one image frame, fully resolved to the map frame."""
    marker_id: int
    aruco_dictionary: str
    edge_m: float
    stamp_s: float                     # image capture time (seconds)
    T_map_marker: np.ndarray           # 4x4 homogeneous transform
    translation_map: np.ndarray        # (3,) position in map frame
    quaternion_map: np.ndarray         # (x,y,z,w) orientation in map frame
    reprojection_error_px: float
    viewing_angle_rad: float
    marker_area_px: float
    sync_offset_s: float               # actual time-sync offset applied


# ---------------------------------------------------------------------------
# Aggregated marker result
# ---------------------------------------------------------------------------

@dataclass
class AggregatedMarker:
    """Multi-frame aggregation result for one fixed marker ID."""
    marker_id: int
    aruco_dictionary: str
    edge_m: float
    position: np.ndarray               # (3,) mean position in map frame
    quaternion: np.ndarray             # (x,y,z,w) mean orientation
    sample_count: int
    inlier_count: int
    observation_times: List[float]
    translation_dispersion_m: float
    rotation_dispersion_rad: float
    mean_reprojection_error_px: float
    valid: bool
    audit_notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Odometry buffer for time-sync interpolation
# ---------------------------------------------------------------------------

class OdometryBuffer:
    """Ring buffer of stamped robot poses for interpolation.

    Stores T_map_base (or T_map_imu converted to base) at each odometry tick.
    """

    def __init__(self, max_size: int = 5000):
        self._max_size = max_size
        self._stamps: List[float] = []       # sorted ascending
        self._translations: List[np.ndarray] = []
        self._quaternions: List[np.ndarray] = []

    def __len__(self) -> int:
        return len(self._stamps)

    @property
    def empty(self) -> bool:
        return len(self._stamps) == 0

    def add(self, stamp_s: float, translation: np.ndarray,
            quaternion: np.ndarray) -> None:
        """Insert a new odometry sample (must be roughly time-ordered)."""
        translation = np.asarray(translation, dtype=float)
        quaternion = quat_normalize(quaternion)

        if self._stamps and stamp_s < self._stamps[-1] - 1.0:
            logger.warning("Odometry stamp %.3f is >1s before latest %.3f; "
                           "clearing buffer (session restart?)",
                           stamp_s, self._stamps[-1])
            self._stamps.clear()
            self._translations.clear()
            self._quaternions.clear()

        self._stamps.append(stamp_s)
        self._translations.append(translation.copy())
        self._quaternions.append(quaternion.copy())

        # Evict oldest if over capacity
        while len(self._stamps) > self._max_size:
            self._stamps.pop(0)
            self._translations.pop(0)
            self._quaternions.pop(0)

    def query(self, stamp_s: float, max_gap_s: float
              ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """Interpolate pose at *stamp_s*.

        Returns
        -------
        (translation, quaternion, actual_offset_s)
        or (None, None, inf) if the query falls outside the buffer range
        or the gap exceeds *max_gap_s*.
        """
        if len(self._stamps) < 2:
            if len(self._stamps) == 1 and abs(stamp_s - self._stamps[0]) <= max_gap_s:
                return (self._translations[0].copy(),
                        self._quaternions[0].copy(),
                        abs(stamp_s - self._stamps[0]))
            return None, None, float('inf')

        idx = bisect.bisect_right(self._stamps, stamp_s)

        if idx == 0:
            gap = self._stamps[0] - stamp_s
            if gap <= max_gap_s:
                return (self._translations[0].copy(),
                        self._quaternions[0].copy(), gap)
            return None, None, float('inf')

        if idx >= len(self._stamps):
            gap = stamp_s - self._stamps[-1]
            if gap <= max_gap_s:
                return (self._translations[-1].copy(),
                        self._quaternions[-1].copy(), gap)
            return None, None, float('inf')

        i1 = idx - 1
        i2 = idx
        t1 = self._stamps[i1]
        t2 = self._stamps[i2]
        gap = t2 - t1
        if gap > max_gap_s:
            return None, None, gap

        trans, quat = interpolate_pose(
            stamp_s,
            t1, self._translations[i1], self._quaternions[i1],
            t2, self._translations[i2], self._quaternions[i2],
        )
        # Actual offset is the max distance to either bracket
        actual_offset = max(abs(stamp_s - t1), abs(stamp_s - t2))
        return trans, quat, actual_offset


# ---------------------------------------------------------------------------
# Marker observation collector
# ---------------------------------------------------------------------------

class MarkerObservationCollector:
    """Accumulates per-marker observations during a mapping session.

    Thread-safety: callers must serialise access externally (e.g. ROS callback
    already serialises by default in single-threaded executors).
    """

    def __init__(self, config: FieldMarkerMapConfig):
        self._config = config
        self._whitelist: Dict[Tuple[str, int], MarkerWhitelistEntry] = {}
        for entry in config.whitelist:
            key = (entry.aruco_dictionary, entry.marker_id)
            if entry.marker_id in config.workpiece_ids:
                logger.info("Marker %s/%d is a workpiece marker; excluded from "
                            "field mapping whitelist", entry.aruco_dictionary,
                            entry.marker_id)
                continue
            self._whitelist[key] = entry

        # Per-marker observation accumulator: key = (dictionary, id)
        self._observations: Dict[Tuple[str, int], List[MarkerObservation]] = {}
        self._sync_offsets: List[float] = []

        # Pre-compute static transforms
        self._T_base_optical = T_base_camera_optical()
        if config.T_base_camera_mount_xyzrpy is not None:
            T_base_mount = xyzrpy_to_matrix(config.T_base_camera_mount_xyzrpy)
            # T_base_optical = T_base_mount * T_mount_optical
            # For a camera rigidly mounted, mount==optical parent.
            # The static T_base_camera_optical() gives the rotation-only
            # optical->base convention; the mount extrinsic adds the offset.
            self._T_base_optical = T_base_mount @ self._T_base_optical

    # ---- marker filtering --------------------------------------------------

    def _is_whitelisted(self, aruco_dictionary: str, marker_id: int) -> bool:
        return (aruco_dictionary, marker_id) in self._whitelist

    @staticmethod
    def _quad_area(corners: np.ndarray) -> float:
        """Shoelace area of a 4-point polygon (pixel units)."""
        pts = np.asarray(corners, dtype=float).reshape(4, 2)
        x = pts[:, 0]
        y = pts[:, 1]
        return 0.5 * abs(float(
            np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
        ))

    @staticmethod
    def _viewing_angle(T_camera_marker: np.ndarray) -> float:
        """Angle between camera optical axis (Z) and marker normal."""
        # Marker normal in camera frame is the Z column of the marker's rotation
        marker_z_in_cam = T_camera_marker[:3, 2]
        # Camera optical axis is [0, 0, 1]
        cos_angle = abs(float(marker_z_in_cam[2]))
        cos_angle = min(1.0, max(0.0, cos_angle))
        return math.acos(cos_angle)

    @staticmethod
    def _marker_distance(T_camera_marker: np.ndarray) -> float:
        """Euclidean distance from camera to marker center."""
        return float(np.linalg.norm(T_camera_marker[:3, 3]))

    def _passes_filter(self, corners: np.ndarray,
                       T_camera_marker: np.ndarray,
                       reprojection_error: float,
                       pnp_ambiguity_ratio: float) -> Tuple[bool, str]:
        """Check all single-frame quality gates.

        Returns (passed, reason_if_rejected).
        """
        fc = self._config.filter

        area = self._quad_area(corners)
        if area < fc.min_marker_area_px:
            return False, f"area {area:.0f}px < {fc.min_marker_area_px:.0f}px"

        dist = self._marker_distance(T_camera_marker)
        if dist > fc.max_marker_distance_m:
            return False, f"distance {dist:.2f}m > {fc.max_marker_distance_m:.2f}m"

        angle = self._viewing_angle(T_camera_marker)
        if angle > fc.max_viewing_angle_rad:
            return False, (f"viewing angle {math.degrees(angle):.1f}° > "
                           f"{math.degrees(fc.max_viewing_angle_rad):.1f}°")

        if reprojection_error > fc.max_reprojection_error_px:
            return False, (f"reprojection {reprojection_error:.2f}px > "
                           f"{fc.max_reprojection_error_px:.2f}px")

        if pnp_ambiguity_ratio > fc.max_pnp_ambiguity_ratio:
            return False, (f"PnP ambiguity {pnp_ambiguity_ratio:.3f} > "
                           f"{fc.max_pnp_ambiguity_ratio:.3f}")

        return True, ""

    # ---- coordinate chain ---------------------------------------------------

    def _compute_T_map_marker(
        self,
        T_map_base: np.ndarray,
        T_camera_optical_marker: np.ndarray,
    ) -> np.ndarray:
        """T_map_marker = T_map_base * T_base_camera_optical * T_camera_optical_marker."""
        return compose_transforms(
            T_map_base,
            self._T_base_optical,
            T_camera_optical_marker,
        )

    # ---- public API ---------------------------------------------------------

    def add_observation(
        self,
        aruco_dictionary: str,
        marker_id: int,
        corners: np.ndarray,
        T_camera_optical_marker: np.ndarray,
        reprojection_error: float,
        pnp_ambiguity_ratio: float,
        image_stamp_s: float,
        odom_buffer: OdometryBuffer,
    ) -> Optional[MarkerObservation]:
        """Process one detected marker from one image frame.

        Returns the MarkerObservation if accepted, None if rejected.
        """
        # 1. Whitelist check
        if not self._is_whitelisted(aruco_dictionary, marker_id):
            return None

        entry = self._whitelist[(aruco_dictionary, marker_id)]

        # 2. Single-frame quality filter
        passed, reason = self._passes_filter(
            corners, T_camera_optical_marker,
            reprojection_error, pnp_ambiguity_ratio)
        if not passed:
            logger.debug("Marker %s/%d rejected: %s",
                         aruco_dictionary, marker_id, reason)
            return None

        # 3. Time-sync: query odometry at image capture time
        trans_base, quat_base, sync_offset = odom_buffer.query(
            image_stamp_s, self._config.sync.max_sync_error_s)
        if trans_base is None:
            logger.debug("Marker %s/%d rejected: no odom at t=%.3f "
                         "(sync gap=%.3fs)",
                         aruco_dictionary, marker_id, image_stamp_s,
                         sync_offset)
            return None

        self._sync_offsets.append(sync_offset)

        # 4. Compute full coordinate chain
        T_map_base = pose_to_matrix(trans_base, quat_base)
        T_map_marker = self._compute_T_map_marker(T_map_base,
                                                   T_camera_optical_marker)
        trans_map, quat_map = matrix_to_pose(T_map_marker)

        viewing_angle = self._viewing_angle(T_camera_optical_marker)
        marker_area = self._quad_area(corners)

        obs = MarkerObservation(
            marker_id=marker_id,
            aruco_dictionary=aruco_dictionary,
            edge_m=entry.edge_m,
            stamp_s=image_stamp_s,
            T_map_marker=T_map_marker,
            translation_map=trans_map,
            quaternion_map=quat_map,
            reprojection_error_px=reprojection_error,
            viewing_angle_rad=viewing_angle,
            marker_area_px=marker_area,
            sync_offset_s=sync_offset,
        )

        key = (aruco_dictionary, marker_id)
        self._observations.setdefault(key, []).append(obs)
        return obs

    @property
    def observation_counts(self) -> Dict[Tuple[str, int], int]:
        return {k: len(v) for k, v in self._observations.items()}

    @property
    def sync_offset_stats(self) -> Dict[str, float]:
        """Statistics on actual time-sync offsets applied."""
        if not self._sync_offsets:
            return {"count": 0, "mean_s": 0.0, "max_s": 0.0, "std_s": 0.0}
        arr = np.array(self._sync_offsets)
        return {
            "count": len(arr),
            "mean_s": float(np.mean(arr)),
            "max_s": float(np.max(arr)),
            "std_s": float(np.std(arr)),
        }

    # ---- aggregation --------------------------------------------------------

    def aggregate(self) -> Tuple[Dict[int, AggregatedMarker], List[str]]:
        """Aggregate all collected observations per marker ID.

        Returns
        -------
        (markers_by_id, conflict_warnings)
        """
        ac = self._config.aggregation
        results: Dict[int, AggregatedMarker] = {}
        conflicts: List[str] = []

        for (dictionary, mid), obs_list in self._observations.items():
            translations = [o.translation_map for o in obs_list]
            quaternions = [o.quaternion_map for o in obs_list]
            times = [o.stamp_s for o in obs_list]
            reproj_errors = [o.reprojection_error_px for o in obs_list]

            notes: List[str] = []
            sample_count = len(obs_list)

            # Outlier rejection
            inliers, outliers = reject_outlier_poses(
                translations, quaternions,
                ac.max_translation_dev_m, ac.max_rotation_dev_rad)

            if outliers:
                notes.append(f"{len(outliers)}/{sample_count} outliers removed")

            inlier_translations = [translations[i] for i in inliers]
            inlier_quaternions = [quaternions[i] for i in inliers]
            inlier_times = [times[i] for i in inliers]
            inlier_reproj = [reproj_errors[i] for i in inliers]

            valid = True

            if len(inliers) < ac.min_observations:
                notes.append(f"only {len(inliers)} inliers "
                             f"(need {ac.min_observations})")
                valid = False

            if not inlier_translations:
                notes.append("no inlier observations remain")
                valid = False
                # Still create record with raw mean for diagnostics
                mean_t = np.mean(translations, axis=0)
                mean_q = average_quaternions(quaternions)
                t_disp = translation_dispersion(translations, mean_t)
                r_disp = quaternion_dispersion(quaternions, mean_q)
            else:
                mean_t = np.mean(inlier_translations, axis=0)
                mean_q = average_quaternions(inlier_quaternions)
                t_disp = translation_dispersion(inlier_translations, mean_t)
                r_disp = quaternion_dispersion(inlier_quaternions, mean_q)

            if t_disp > ac.max_final_translation_dispersion_m:
                notes.append(f"translation dispersion {t_disp:.4f}m > "
                             f"{ac.max_final_translation_dispersion_m:.4f}m")
                valid = False

            if r_disp > ac.max_final_rotation_dispersion_rad:
                notes.append(f"rotation dispersion "
                             f"{math.degrees(r_disp):.2f}° > "
                             f"{math.degrees(ac.max_final_rotation_dispersion_rad):.2f}°")
                valid = False

            # Conflict detection: same ID at different locations?
            if mid in results:
                existing = results[mid]
                dist = float(np.linalg.norm(mean_t - existing.position))
                angle = quat_angular_distance(mean_q, existing.quaternion)
                msg = (f"Conflict: marker {mid} (dict={dictionary}) appears "
                       f"at two locations (distance={dist:.3f}m, "
                       f"angle={math.degrees(angle):.1f}°). "
                       f"Marker may have moved; both flagged invalid.")
                conflicts.append(msg)
                logger.warning(msg)
                existing.valid = False
                existing.audit_notes.append("conflict: duplicate location")
                valid = False
                notes.append("conflict: duplicate location")

            agg = AggregatedMarker(
                marker_id=mid,
                aruco_dictionary=dictionary,
                edge_m=obs_list[0].edge_m,
                position=mean_t,
                quaternion=mean_q,
                sample_count=sample_count,
                inlier_count=len(inliers),
                observation_times=sorted(inlier_times if inlier_times else times),
                translation_dispersion_m=t_disp,
                rotation_dispersion_rad=r_disp,
                mean_reprojection_error_px=(
                    float(np.mean(inlier_reproj)) if inlier_reproj
                    else float(np.mean(reproj_errors))
                ),
                valid=valid,
                audit_notes=notes,
            )
            results[mid] = agg

        return results, conflicts


# ---------------------------------------------------------------------------
# YAML serialization helpers
# ---------------------------------------------------------------------------

def _marker_to_dict(m: AggregatedMarker, calibration_version: str) -> dict:
    """Serialize one AggregatedMarker to a YAML-safe dict."""
    return {
        "id": m.marker_id,
        "aruco_dictionary": m.aruco_dictionary,
        "edge_m": float(m.edge_m),
        "position": {
            "x": float(m.position[0]),
            "y": float(m.position[1]),
            "z": float(m.position[2]),
        },
        "quaternion": {
            "x": float(m.quaternion[0]),
            "y": float(m.quaternion[1]),
            "z": float(m.quaternion[2]),
            "w": float(m.quaternion[3]),
        },
        "quality": {
            "sample_count": m.sample_count,
            "inlier_count": m.inlier_count,
            "translation_dispersion_m": float(m.translation_dispersion_m),
            "rotation_dispersion_rad": float(m.rotation_dispersion_rad),
            "mean_reprojection_error_px": float(m.mean_reprojection_error_px),
            "observation_time_range_s": [
                float(m.observation_times[0]) if m.observation_times else 0.0,
                float(m.observation_times[-1]) if m.observation_times else 0.0,
            ],
        },
        "valid": m.valid,
        "audit_notes": m.audit_notes,
        "calibration_version": calibration_version,
    }


def _dict_to_aggregated_marker(d: dict) -> AggregatedMarker:
    """Deserialize a YAML dict back to AggregatedMarker."""
    pos = d["position"]
    quat = d["quaternion"]
    qual = d["quality"]
    return AggregatedMarker(
        marker_id=d["id"],
        aruco_dictionary=d.get("aruco_dictionary", "DICT_4X4_50"),
        edge_m=d["edge_m"],
        position=np.array([pos["x"], pos["y"], pos["z"]]),
        quaternion=np.array([quat["x"], quat["y"], quat["z"], quat["w"]]),
        sample_count=qual["sample_count"],
        inlier_count=qual["inlier_count"],
        observation_times=qual.get("observation_time_range_s", []),
        translation_dispersion_m=qual["translation_dispersion_m"],
        rotation_dispersion_rad=qual["rotation_dispersion_rad"],
        mean_reprojection_error_px=qual["mean_reprojection_error_px"],
        valid=d["valid"],
        audit_notes=d.get("audit_notes", []),
    )


# ---------------------------------------------------------------------------
# PCD validation helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_pcd(path) -> None:
    path = Path(path)
    """Basic PCD file validation: non-empty, parseable header, finite points."""
    if not path.is_file():
        raise FileNotFoundError(f"PCD file not found: {path}")
    size = path.stat().st_size
    if size == 0:
        raise ValueError(f"PCD file is empty: {path}")

    # Read header to check it is parseable
    header_lines = []
    with open(path, "rb") as f:
        for raw_line in f:
            line = raw_line.decode("ascii", errors="replace").strip()
            header_lines.append(line)
            if line.startswith("DATA"):
                break
            if len(header_lines) > 50:
                raise ValueError(f"PCD header too long (>50 lines): {path}")

    if not header_lines:
        raise ValueError(f"PCD file has no header: {path}")

    # Check VERSION line
    if not header_lines[0].startswith("VERSION"):
        raise ValueError(f"PCD file missing VERSION header: {path}")

    # Look for POINTS count
    points_count = None
    for line in header_lines:
        if line.startswith("POINTS"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    points_count = int(parts[1])
                except ValueError:
                    raise ValueError(f"PCD POINTS field not an integer: {path}")
    if points_count is not None and points_count <= 0:
        raise ValueError(f"PCD file has {points_count} points: {path}")


# ---------------------------------------------------------------------------
# Save / Load procedures
# ---------------------------------------------------------------------------

def save_field_marker_map(
    session_dir: Path,
    pcd_source_path: Path,
    markers: Dict[int, AggregatedMarker],
    *,
    map_id: Optional[str] = None,
    map_frame: str = "map",
    aruco_dictionary: str = "DICT_4X4_50",
    mapping_backend: str = "fast_lio2",
    mapping_backend_version: str = "",
    capture_start_time: Optional[float] = None,
    capture_end_time: Optional[float] = None,
    sensor_serial_numbers: Optional[Dict[str, str]] = None,
    config_hash: str = "",
    calibration_hash: str = "",
    calibration_version: str = "",
    timeout_s: float = 30.0,
) -> Path:
    """Save a complete field marker map to the session directory.

    Atomic: uses temp directory + rename. Any step failure = no partial map.
    Refuses to overwrite an existing map at session_dir.

    Directory structure after save:
        session_dir/
            map.pcd
            markers.yaml
            metadata.yaml
            calibration/  (empty snapshot placeholder)

    Returns the session_dir on success.
    """
    session_dir = Path(session_dir)

    if map_id is None:
        map_id = str(uuid.uuid4())

    # Refuse to overwrite
    if session_dir.exists():
        raise FileExistsError(
            f"Session directory already exists; refusing to "
            f"overwrite: {session_dir}")

    # Validate source PCD
    _validate_pcd(pcd_source_path)
    pcd_hash = _sha256_file(pcd_source_path)

    # Build markers.yaml content
    markers_data = {
        "schema_version": _MARKERS_SCHEMA_VERSION,
        "map_id": map_id,
        "map_frame": map_frame,
        "aruco_dictionary": aruco_dictionary,
        "markers": [
            _marker_to_dict(m, calibration_version)
            for m in sorted(markers.values(), key=lambda m: m.marker_id)
        ],
    }

    # Build metadata.yaml content
    metadata_data = {
        "schema_version": _METADATA_SCHEMA_VERSION,
        "map_id": map_id,
        "map_frame": map_frame,
        "pcd_filename": "map.pcd",
        "pcd_sha256": pcd_hash,
        "mapping_backend": mapping_backend,
        "mapping_backend_version": mapping_backend_version,
        "capture_start_time": capture_start_time,
        "capture_end_time": capture_end_time,
        "sensor_serial_numbers": sensor_serial_numbers or {},
        "config_hash": config_hash,
        "calibration_hash": calibration_hash,
        "saved_at": time.time(),
    }

    # Atomic save: write to temp, then rename
    deadline = time.monotonic() + timeout_s
    parent = session_dir.parent
    parent.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(tempfile.mkdtemp(dir=parent, prefix=".map_tmp_"))
    try:
        # Copy PCD
        pcd_dest = tmp_dir / "map.pcd"
        shutil.copy2(str(pcd_source_path), str(pcd_dest))

        if time.monotonic() > deadline:
            raise TimeoutError("Save timed out during PCD copy")

        # Verify copied PCD
        _validate_pcd(pcd_dest)
        copied_hash = _sha256_file(pcd_dest)
        if copied_hash != pcd_hash:
            raise ValueError("PCD hash mismatch after copy "
                             f"(source={pcd_hash[:16]}... "
                             f"copy={copied_hash[:16]}...)")

        # Write markers.yaml
        markers_path = tmp_dir / "markers.yaml"
        markers_text = yaml.safe_dump(
            markers_data, allow_unicode=True, sort_keys=False)
        markers_path.write_text(markers_text, encoding="utf-8")

        if time.monotonic() > deadline:
            raise TimeoutError("Save timed out during markers write")

        # Write metadata.yaml
        metadata_path = tmp_dir / "metadata.yaml"
        metadata_text = yaml.safe_dump(
            metadata_data, allow_unicode=True, sort_keys=False)
        metadata_path.write_text(metadata_text, encoding="utf-8")

        # Create calibration snapshot directory
        cal_dir = tmp_dir / "calibration"
        cal_dir.mkdir(exist_ok=True)

        if time.monotonic() > deadline:
            raise TimeoutError("Save timed out during metadata write")

        # Atomic commit: rename temp -> final
        if session_dir.exists():
            # Re-check; another process may have created it
            raise FileExistsError(
                f"Session directory appeared during save: {session_dir}")
        tmp_dir.rename(session_dir)

    except BaseException:
        # Clean up temp on any failure
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        raise

    logger.info("Saved field marker map: %s (%d markers, map_id=%s)",
                session_dir, len(markers), map_id)
    return session_dir


class LoadedFieldMarkerMap:
    """Result of loading a field marker map from disk."""

    def __init__(
        self,
        session_dir: Path,
        map_id: str,
        map_frame: str,
        pcd_path: Path,
        pcd_sha256: str,
        markers: Dict[int, AggregatedMarker],
        metadata: dict,
        markers_raw: dict,
    ):
        self.session_dir = session_dir
        self.map_id = map_id
        self.map_frame = map_frame
        self.pcd_path = pcd_path
        self.pcd_sha256 = pcd_sha256
        self.markers = markers
        self.metadata = metadata
        self.markers_raw = markers_raw

    @property
    def valid_markers(self) -> Dict[int, AggregatedMarker]:
        """Only markers with valid=True."""
        return {k: v for k, v in self.markers.items() if v.valid}

    @property
    def marker_count(self) -> int:
        return len(self.markers)

    @property
    def valid_marker_count(self) -> int:
        return len(self.valid_markers)


def load_field_marker_map(
    session_dir: Path,
    *,
    pcd_only: bool = False,
    require_markers: bool = False,
    expected_map_frame: Optional[str] = None,
    verify_pcd_hash: bool = True,
) -> LoadedFieldMarkerMap:
    """Load a field marker map from a session directory.

    Parameters
    ----------
    session_dir : path to maps/<session_id>/
    pcd_only : if True, load PCD only and skip marker loading
    require_markers : if True, raise if no valid landmarks found
    expected_map_frame : if set, verify map frame matches
    verify_pcd_hash : if True (default), verify PCD SHA-256

    Raises
    ------
    FileNotFoundError, ValueError on integrity failures.
    """
    session_dir = Path(session_dir)

    # Load metadata
    metadata_path = session_dir / "metadata.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Missing metadata.yaml in {session_dir}")
    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))

    if not isinstance(metadata, dict):
        raise ValueError(f"Invalid metadata.yaml format in {session_dir}")

    map_id = metadata.get("map_id")
    map_frame = metadata.get("map_frame", "map")
    pcd_filename = metadata.get("pcd_filename", "map.pcd")
    expected_pcd_hash = metadata.get("pcd_sha256")

    if not map_id:
        raise ValueError(f"metadata.yaml missing map_id in {session_dir}")

    if expected_map_frame and map_frame != expected_map_frame:
        raise ValueError(
            f"Map frame mismatch: expected '{expected_map_frame}', "
            f"got '{map_frame}' in {session_dir}")

    # Validate PCD
    pcd_path = session_dir / pcd_filename
    _validate_pcd(pcd_path)

    if verify_pcd_hash and expected_pcd_hash:
        actual_hash = _sha256_file(pcd_path)
        if actual_hash != expected_pcd_hash:
            raise ValueError(
                f"PCD hash mismatch in {session_dir}: "
                f"expected {expected_pcd_hash[:16]}... "
                f"got {actual_hash[:16]}...")

    # Load markers
    markers: Dict[int, AggregatedMarker] = {}
    markers_raw: dict = {}

    if not pcd_only:
        markers_path = session_dir / "markers.yaml"
        if not markers_path.is_file():
            if require_markers:
                raise FileNotFoundError(
                    f"markers.yaml not found and require_markers=True: "
                    f"{session_dir}")
            logger.warning("No markers.yaml in %s; loading PCD only",
                           session_dir)
        else:
            markers_raw = yaml.safe_load(
                markers_path.read_text(encoding="utf-8"))

            if not isinstance(markers_raw, dict):
                raise ValueError(
                    f"Invalid markers.yaml format in {session_dir}")

            schema_version = markers_raw.get("schema_version")
            if schema_version != _MARKERS_SCHEMA_VERSION:
                raise ValueError(
                    f"Unsupported markers schema version {schema_version} "
                    f"(expected {_MARKERS_SCHEMA_VERSION}) in {session_dir}")

            markers_map_id = markers_raw.get("map_id")
            if markers_map_id != map_id:
                raise ValueError(
                    f"Map ID mismatch: metadata says '{map_id}', "
                    f"markers says '{markers_map_id}'. "
                    f"Refusing to load map A markers with map B PCD.")

            markers_map_frame = markers_raw.get("map_frame", "map")
            if markers_map_frame != map_frame:
                raise ValueError(
                    f"Map frame mismatch between metadata ('{map_frame}') "
                    f"and markers ('{markers_map_frame}') in {session_dir}")

            for marker_dict in markers_raw.get("markers", []):
                try:
                    agg = _dict_to_aggregated_marker(marker_dict)
                    markers[agg.marker_id] = agg
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("Skipping malformed marker entry in %s: %s",
                                   session_dir, exc)

            if require_markers and not any(m.valid for m in markers.values()):
                raise ValueError(
                    f"No valid landmarks found in {session_dir}. "
                    f"{len(markers)} markers loaded but none are valid.")

    return LoadedFieldMarkerMap(
        session_dir=session_dir,
        map_id=map_id,
        map_frame=map_frame,
        pcd_path=pcd_path,
        pcd_sha256=expected_pcd_hash or "",
        markers=markers,
        metadata=metadata,
        markers_raw=markers_raw,
    )


# ---------------------------------------------------------------------------
# Session directory helpers
# ---------------------------------------------------------------------------

def session_dir_for(maps_root: Path, session_id: str) -> Path:
    """Return maps/<session_id>/ path, validating the session_id format."""
    if not session_id or "/" in session_id or "\\" in session_id:
        raise ValueError(f"Invalid session_id: {session_id!r}")
    return Path(maps_root) / session_id


def list_sessions(maps_root: Path) -> List[str]:
    """List session IDs under the maps root directory."""
    maps_root = Path(maps_root)
    if not maps_root.is_dir():
        return []
    return sorted(
        d.name for d in maps_root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
