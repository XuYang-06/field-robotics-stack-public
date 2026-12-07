#!/usr/bin/env python3
"""Camera-only ArUco marker preview – Section III standalone entry point.

Subscribes to RGB Image + CameraInfo, runs ArUco detection, and displays an
annotated preview with marker IDs, corner outlines, per-marker camera-relative
pose (rvec/tvec), reprojection error, and PnP ambiguity ratio.

Does NOT require motion parameters, mechanism parameters, or extrinsics.
Cannot compute map-frame or body-frame poses without extrinsics – this is
clearly stated in the overlay.

Usage:
    python3 camera_marker_preview.py \
        --image-topic /camera/color/image_raw \
        --info-topic  /camera/color/camera_info \
        --dictionary  DICT_5X5_250 \
        --marker-size 0.15 \
        [--headless --output-dir /tmp/frames]
"""

import argparse
import math
import os
import sys
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo

# ---------------------------------------------------------------------------
# Reused from integration_core/aruco_detection.py – square corner ordering
# ---------------------------------------------------------------------------


def _square_object_points(edge_m: float) -> np.ndarray:
    """3-D corners of a planar square marker (TL TR BR BL), z=0."""
    h = edge_m / 2.0
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]],
                     dtype=np.float64)


# ---------------------------------------------------------------------------
# Reused from aruco_initial_pose.py – rotation helpers
# ---------------------------------------------------------------------------


def _rpy_from_rodrigues(rvec: np.ndarray) -> tuple:
    """Extract roll, pitch, yaw from a Rodrigues rotation vector."""
    R = cv2.Rodrigues(rvec)[0]
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-8:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = 0.0
        yaw = math.atan2(-R[0, 1], R[1, 1])
    return roll, pitch, yaw


# ---------------------------------------------------------------------------
# Core preview node
# ---------------------------------------------------------------------------


class CameraMarkerPreviewNode(Node):
    """Subscribe to Image + CameraInfo, detect ArUco, show annotated preview."""

    # How long before we consider the camera disconnected
    STALE_TIMEOUT_SEC = 3.0

    def __init__(self, args):
        super().__init__("camera_marker_preview")

        self._args = args

        # --- CLI / configuration ---
        self.marker_size = args.marker_size
        self.headless = args.headless
        self.output_dir = args.output_dir
        self.max_frames = args.max_frames
        self._frame_count = 0

        # --- ArUco detector (reuses pattern from ArucoObservations) ---
        dict_name = args.dictionary.upper()
        constant = getattr(cv2.aruco, dict_name, None)
        if constant is None:
            self.get_logger().fatal(f"Unknown ArUco dictionary: {dict_name}")
            raise SystemExit(1)
        dictionary = cv2.aruco.getPredefinedDictionary(constant)
        if hasattr(cv2.aruco, "DetectorParameters"):
            params = cv2.aruco.DetectorParameters()
        else:
            params = cv2.aruco.DetectorParameters_create()
        if hasattr(cv2.aruco, "ArucoDetector"):
            self._detector_obj = cv2.aruco.ArucoDetector(dictionary, params)
            self._detect = self._detector_obj.detectMarkers
        else:
            self._detect = lambda img, d=dictionary, p=params: \
                cv2.aruco.detectMarkers(img, d, parameters=p)

        # --- Camera intrinsics (populated from CameraInfo) ---
        self._camera_matrix = None
        self._dist_coeffs = None
        self._distortion_model = None
        self._image_size = None  # (w, h)
        self._last_info_stamp = 0.0
        self._last_image_stamp = 0.0
        self._stale = True

        # --- 3-D object points for solvePnP ---
        self._obj_pts = _square_object_points(self.marker_size)

        # --- ROS subscriptions (sensor QoS, same as qr_node.py) ---
        self.create_subscription(
            CameraInfo, args.info_topic, self._on_camera_info,
            qos_profile_sensor_data)
        self.create_subscription(
            Image, args.image_topic, self._on_image,
            qos_profile_sensor_data)

        # Periodic staleness check
        self.create_timer(1.0, self._check_stale)

        if self.headless and self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)

        self.get_logger().info(
            f"Preview started – dict={dict_name} marker_size={self.marker_size}m "
            f"image={args.image_topic} info={args.info_topic} "
            f"headless={self.headless}")

    # ----- CameraInfo callback (reuses validation from qr_node.py) -----

    def _on_camera_info(self, msg: CameraInfo):
        matrix = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(msg.d, dtype=np.float64)

        if msg.distortion_model not in ("plumb_bob", "rational_polynomial"):
            self.get_logger().warning(
                f"Unsupported distortion model: {msg.distortion_model}",
                throttle_duration_sec=5.0)
            return
        if not (np.all(np.isfinite(matrix)) and np.all(np.isfinite(dist))):
            return
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            return

        self._camera_matrix = matrix
        self._dist_coeffs = dist
        self._distortion_model = msg.distortion_model
        self._image_size = (msg.width, msg.height)
        self._last_info_stamp = time.monotonic()

    # ----- Image callback -----

    def _on_image(self, msg: Image):
        self._last_image_stamp = time.monotonic()

        if self._camera_matrix is None:
            return  # no intrinsics yet

        # Validate size match
        if self._image_size and (msg.width, msg.height) != self._image_size:
            self.get_logger().warning(
                "Image size mismatch vs CameraInfo", throttle_duration_sec=5.0)
            return

        # Decode image (reuses encoding handling from qr_node.py)
        try:
            raw = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                msg.height, msg.step)
            enc = msg.encoding.lower()
            if enc in ("mono8", "8uc1"):
                bgr = cv2.cvtColor(
                    raw[:, :msg.width].copy(), cv2.COLOR_GRAY2BGR)
                gray = raw[:, :msg.width].copy()
            elif enc in ("bgr8",):
                bgr = raw[:, :msg.width * 3].reshape(
                    msg.height, msg.width, 3).copy()
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            elif enc in ("rgb8",):
                rgb = raw[:, :msg.width * 3].reshape(
                    msg.height, msg.width, 3).copy()
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            else:
                self.get_logger().warning(
                    f"Unsupported encoding: {msg.encoding}",
                    throttle_duration_sec=5.0)
                return
        except Exception as exc:
            self.get_logger().warning(f"Image decode error: {exc}",
                                      throttle_duration_sec=2.0)
            return

        self._stale = False

        # --- Detect markers ---
        corners, ids, _ = self._detect(gray)

        # --- Annotate frame ---
        display = bgr.copy()
        n_markers = 0

        if ids is not None:
            n_markers = len(ids)
            for i, (quad, mid) in enumerate(zip(corners,
                                                 ids.reshape(-1))):
                mid = int(mid)
                pts = quad.reshape(4, 2)

                # Draw outline and corner dots
                cv2.polylines(display,
                              [pts.astype(np.int32).reshape(-1, 1, 2)],
                              True, (0, 255, 0), 2)
                for ci, color in enumerate([(0, 0, 255), (0, 128, 255),
                                            (0, 255, 255), (255, 0, 0)]):
                    cv2.circle(display, tuple(pts[ci].astype(int)),
                               5, color, -1)

                # Label ID
                tl = pts[0].astype(int)
                cv2.putText(display, f"ID:{mid}",
                            (tl[0], tl[1] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 0), 2)

                # --- PnP with ambiguity (reuses pattern from qr_model.py) ---
                img_pts = pts.astype(np.float64)
                try:
                    ok, rvecs, tvecs, reproj_errors = \
                        cv2.solvePnPGeneric(
                            self._obj_pts, img_pts,
                            self._camera_matrix, self._dist_coeffs,
                            flags=cv2.SOLVEPNP_IPPE_SQUARE)
                except Exception:
                    ok = False
                    rvecs, tvecs, reproj_errors = [], [], None

                if ok and len(rvecs) >= 1:
                    rvec0 = rvecs[0]
                    tvec0 = tvecs[0]
                    err0 = float(reproj_errors[0]) if reproj_errors is not None else -1.0

                    # Ambiguity ratio (low = unambiguous, ~1 = ambiguous)
                    if len(rvecs) >= 2 and reproj_errors is not None:
                        err1 = float(reproj_errors[1])
                        ratio = err0 / max(err1, 1e-9)
                    else:
                        ratio = 0.0  # single solution

                    # Draw axes
                    axis_len = self.marker_size * 0.5
                    cv2.drawFrameAxes(display, self._camera_matrix,
                                      self._dist_coeffs,
                                      rvec0, tvec0, axis_len, 2)

                    # Camera-relative pose text
                    tx, ty, tz = tvec0.flatten()
                    dist = math.sqrt(tx * tx + ty * ty + tz * tz)
                    roll_d, pitch_d, yaw_d = [
                        math.degrees(a)
                        for a in _rpy_from_rodrigues(rvec0)]

                    y_off = tl[1] + 18
                    info_lines = [
                        f"dist={dist:.3f}m",
                        f"t=[{tx:.3f},{ty:.3f},{tz:.3f}]",
                        f"rpy=[{roll_d:.1f},{pitch_d:.1f},{yaw_d:.1f}]deg",
                        f"reproj={err0:.2f}px ambig={ratio:.3f}",
                    ]
                    for line in info_lines:
                        cv2.putText(display, line,
                                    (tl[0], y_off),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                    (255, 255, 0), 1)
                        y_off += 16

        # --- Global status overlay ---
        stale_tag = " [STALE]" if self._stale else ""
        overlay_lines = [
            f"Markers: {n_markers} | Dict: {self._args.dictionary}{stale_tag}",
            f"Intrinsics: {'OK' if self._camera_matrix is not None else 'WAITING'}"
            f" | Distortion: {self._distortion_model or 'N/A'}",
            "NO EXTRINSICS => camera-relative pose ONLY",
            "Map/body-frame pose requires extrinsics configuration",
        ]
        for idx, text in enumerate(overlay_lines):
            color = (0, 0, 255) if "NO EXTRINSICS" in text else (200, 200, 200)
            cv2.putText(display, text, (10, 22 + idx * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # --- Show or save ---
        if not self.headless:
            cv2.imshow("ArUco Preview", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                self.get_logger().info("Quit requested via key")
                raise SystemExit(0)
        elif self.output_dir:
            fname = os.path.join(
                self.output_dir, f"frame_{self._frame_count:06d}.jpg")
            cv2.imwrite(fname, display)
            self._frame_count += 1
            if self.max_frames and self._frame_count >= self.max_frames:
                self.get_logger().info(
                    f"Saved {self._frame_count} frames, exiting")
                raise SystemExit(0)

    # ----- Staleness / disconnect handling -----

    def _check_stale(self):
        now = time.monotonic()
        if self._last_image_stamp > 0 and \
                (now - self._last_image_stamp) > self.STALE_TIMEOUT_SEC:
            if not self._stale:
                self._stale = True
                self.get_logger().warning(
                    "Camera appears disconnected – observations marked stale")
        if self._last_info_stamp > 0 and \
                (now - self._last_info_stamp) > self.STALE_TIMEOUT_SEC * 2:
            self._camera_matrix = None
            self.get_logger().warning(
                "CameraInfo stale – intrinsics cleared",
                throttle_duration_sec=5.0)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Camera-only ArUco marker preview (Section III)")
    parser.add_argument("--image-topic", default="/camera/color/image_raw",
                        help="ROS2 Image topic name")
    parser.add_argument("--info-topic", default="/camera/color/camera_info",
                        help="ROS2 CameraInfo topic name")
    parser.add_argument("--dictionary", default="DICT_5X5_250",
                        help="ArUco dictionary (e.g. DICT_5X5_250, DICT_4X4_100)")
    parser.add_argument("--marker-size", type=float, default=0.15,
                        help="Physical marker edge length in meters")
    parser.add_argument("--headless", action="store_true",
                        help="No GUI window – save annotated frames to --output-dir")
    parser.add_argument("--output-dir", default=None,
                        help="Directory for headless frame output")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after saving N frames (0 = unlimited)")
    args = parser.parse_args()

    if args.headless and not args.output_dir:
        print("ERROR: --headless requires --output-dir", file=sys.stderr)
        sys.exit(1)

    rclpy.init()
    node = None
    try:
        node = CameraMarkerPreviewNode(args)
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
