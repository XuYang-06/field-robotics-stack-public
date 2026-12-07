"""Preflight built-in UVC/V4L2 configuration before any ROS/USB/Z1 device opens."""
import json
import math
from pathlib import Path


def check_uvc(config):
    command = config.get('camera', {}).get('driver_command') or []
    if not isinstance(command, list) or not all(isinstance(item,str) and item for item in command):
        return ['camera.driver_command必须为明确的argv字符串列表']
    if not any(item in command for item in ('hikvision_aruco.launch.py', 'hikvision_camera_bridge')):
        return []  # An explicitly supplied external UVC/V4L2 ROS driver owns its own configuration.
    path = Path(config.get('camera',{}).get('parameters_path') or
                Path(__file__).resolve().parents[1]/'navigation/src/drivers/go2_camera_bridge/config/hikvision_camera.yaml')
    try:
        import yaml
    except ImportError as exc:
        return ['海康UVC/V4L2配置无法读取（需PyYAML）：'+str(exc)]
    try:
        values = yaml.safe_load(path.read_text(encoding='utf-8'))['hikvision_camera_bridge']['ros__parameters']
        options = json.loads(values['capture_options_json'])
        if not isinstance(options, dict):
            raise ValueError('capture_options_json必须为JSON对象')
    except (yaml.YAMLError, OSError, ValueError, KeyError, TypeError) as exc:
        return ['海康UVC/V4L2配置无法读取（需PyYAML）：'+str(exc)]
    errors = []
    camera = config['camera']
    if values.get('capture_factory') != 'go2_camera_bridge.uvc_capture:open_camera':
        errors.append('海康UVC/V4L2 capture_factory与已确认驱动不一致')
    device = options.get('device')
    if not isinstance(device, str) or not device.startswith('/dev/'):
        errors.append('海康UVC/V4L2实际/dev/设备路径待提供')
    timeout = options.get('read_timeout_ms')
    if type(timeout) is not int or timeout <= 0:
        errors.append('海康UVC/V4L2 read_timeout_ms打开/取帧超时待提供')
    age = values.get('frame_max_age_s')
    if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or age <= 0:
        errors.append('海康UVC/V4L2 frame_max_age_s帧龄门限待提供')
    for dimension, key in (('width','image_width'), ('height','image_height')):
        if options.get(dimension) != camera.get(key) or values.get('output_'+dimension) != camera.get(key):
            errors.append('海康UVC/V4L2图像'+dimension+'与集成配置不一致')
        if values.get('calibration_'+dimension) != camera.get(key):
            errors.append('海康UVC/V4L2标定'+dimension+'与集成图像不一致')
    if options.get('frame_rate_fps') != camera.get('frame_rate_fps') or values.get('publish_rate') != camera.get('frame_rate_fps'):
        errors.append('海康UVC/V4L2请求帧率/发布节拍与集成配置不一致')
    for key, camera_key in (('image_topic','image_topic'), ('camera_info_topic','camera_info_topic'), ('frame_id','optical_frame')):
        if values.get(key) != camera.get(camera_key):
            errors.append('海康UVC/V4L2 '+key+'与集成配置不一致')
    if values.get('calibration_confirmed') is not True:
        errors.append('海康UVC/V4L2实际分辨率的内参/畸变尚未标定确认；集成精调不能只读ID')
    else:
        k, d = values.get('camera_matrix'), values.get('distortion_coefficients')
        def numbers(data, lengths):
            return (isinstance(data, list) and len(data) in lengths and all(
                isinstance(v, (int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in data))
        if (not numbers(k, (9,)) or not numbers(d, (4,5,8)) or
                k[0] <= 0 or k[4] <= 0 or any(abs(a-b)>1e-8 for a,b in zip(k[6:9],(0,0,1)))):
            errors.append('海康UVC/V4L2已标确认的K/D数值无效')
    return errors


def check_camera(config):
    """Unified camera config check: dispatches to UVC or D435i validator."""
    camera = config.get('camera', {})
    camera_type = camera.get('camera_type', '')
    driver_command = camera.get('driver_command', [])

    # Detect D435i configuration
    is_d435i = (camera_type == 'd435i' or
                (isinstance(driver_command, list) and
                 any('d435i' in str(item).lower() for item in driver_command)))

    if is_d435i:
        from .d435i_camera_config import check_d435i
        return check_d435i(config)
    else:
        return check_uvc(config)