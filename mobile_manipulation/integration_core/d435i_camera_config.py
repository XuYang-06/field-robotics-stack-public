"""D435i camera configuration preflight checks.

Validates D435i-specific configuration before ROS launch, similar to
check_uvc() in camera_config.py but for the RealSense SDK driver path.
"""
import json
import math
from pathlib import Path
from typing import List


def check_d435i(config: dict) -> List[str]:
    """Validate D435i RealSense camera configuration.

    Returns a list of error strings (empty if valid).
    """
    camera = config.get('camera', {})
    if not isinstance(camera, dict):
        return ['camera必须为配置对象']

    driver_command = camera.get('driver_command', [])
    if not isinstance(driver_command, list):
        return ['camera.driver_command必须为明确的argv字符串列表']

    # Only validate if this is actually a D435i configuration
    is_d435i = any('d435i' in str(item).lower() for item in driver_command)
    if not is_d435i:
        return []

    errors = []

    # Camera type
    camera_type = camera.get('camera_type', '')
    if camera_type and camera_type != 'd435i':
        errors.append('camera.camera_type与driver_command不一致')

    # Serial number
    serial = camera.get('serial_number')
    if not serial or not isinstance(serial, str) or not serial.strip():
        errors.append('D435i需要设备序列号camera.serial_number（通过rs-enumerate-devices获取）')

    # Resolution
    for key in ('image_width', 'image_height'):
        val = camera.get(key)
        if val is not None:
            if not isinstance(val, int) or val <= 0:
                errors.append(f'camera.{key}必须为正整数像素')

    # FPS
    fps = camera.get('frame_rate_fps')
    if fps is not None:
        if not isinstance(fps, (int, float)) or fps <= 0:
            errors.append('camera.frame_rate_fps必须为正数')

    # Optical frame
    optical_frame = camera.get('optical_frame')
    if optical_frame and 'optical' not in optical_frame:
        errors.append('camera.optical_frame应包含"optical"以符合REP-103')

    # Topics
    for key in ('image_topic', 'camera_info_topic'):
        val = camera.get(key)
        if val and not isinstance(val, str):
            errors.append(f'camera.{key}必须为字符串')

    # Extrinsics
    extrinsic = camera.get('base_from_camera_xyzrpy')
    if extrinsic is not None:
        if not (isinstance(extrinsic, (list, tuple)) and len(extrinsic) == 6
                and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) for v in extrinsic)):
            errors.append('camera.base_from_camera_xyzrpy必须为6个有限数[x,y,z,roll,pitch,yaw]')
        # Check for all-zero which likely means uncalibrated
        if extrinsic is not None and isinstance(extrinsic, (list, tuple)) and len(extrinsic) == 6:
            if all(v == 0.0 for v in extrinsic):
                errors.append('camera.base_from_camera_xyzrpy全零可能表示未标定；null表示待定，不要用全零代替')

    # Frame rate confirmed
    if not camera.get('frame_rate_confirmed'):
        # Warning, not blocking
        pass

    return errors


def d435i_driver_command(camera: dict) -> List[str]:
    """Build the driver_command list for D435i RealSense driver.

    This generates the ros2 launch command with all needed parameters.
    """
    cmd = [
        'ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py',
    ]

    # Pass through configuration
    serial = camera.get('serial_number', '')
    if serial:
        cmd.append(f'serial_number:={serial}')

    width = camera.get('image_width')
    if width:
        cmd.append(f'color_width:={width}')

    height = camera.get('image_height')
    if height:
        cmd.append(f'color_height:={height}')

    fps = camera.get('frame_rate_fps')
    if fps:
        cmd.append(f'color_fps:={fps}')

    optical_frame = camera.get('optical_frame')
    if optical_frame:
        cmd.append(f'optical_frame:={optical_frame}')

    return cmd
