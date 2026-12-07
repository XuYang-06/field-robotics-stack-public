"""Explicit station/camera settings; missing physical values never get invented."""
import math
from pathlib import Path
from .config_files import read_document


class IntegrationConfigError(ValueError):
    pass


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def vector(value, count):
    return isinstance(value, (list, tuple)) and len(value) == count and all(finite(v) for v in value)


def validate(config, *, require_hardware=False, require_stations=True):
    errors = []
    def need(condition, name):
        if not condition:
            errors.append(name)
    for section in ('docking','camera','stations','arm','rm'):
        if not isinstance(config.get(section),dict):
            errors.append(section+'必须为配置对象')
    if errors:
        return errors
    protocol = config.get('control_protocol', config.get('usb_protocol'))
    need(protocol in ('dual_a6_aa55', 'bunker_can'),
         'control_protocol必须为dual_a6_aa55或bunker_can')
    is_bunker = protocol == 'bunker_can'
    if is_bunker:
        bunker = config.get('bunker', {})
        if not isinstance(bunker, dict):
            errors.append('bunker必须为配置对象')
        else:
            can_if = bunker.get('can_interface')
            need(isinstance(can_if, str) and bool(can_if.strip()),
                 'bunker.can_interface需指定CAN接口名（如can0）')
            for key in ('max_linear_x', 'max_angular_z'):
                val = bunker.get(key)
                need(finite(val) and val > 0,
                     'bunker.' + key + '待确认（正有限数 m/s 或 rad/s）')
        # RM mechanism still needs a serial port for AA55
        rm_port = config.get('rm_serial_port')
        if rm_port is not None:
            need(isinstance(rm_port, str) and bool(rm_port.strip()),
                 'rm_serial_port需指定明确设备名')
    else:
        need(isinstance(config.get('usb_port'), str) and bool(config['usb_port'].strip()),
             'usb_port需指定auto或明确设备名')
    need(config.get('mapping_mode') == 'manual', '搬运流程仅接入人工遥控建图；自主回字建图使用独立入口')
    # Mapping backend: point_lio (default) or fast_lio
    mapping_backend = config.get('mapping_backend', 'point_lio')
    need(mapping_backend in ('point_lio', 'fast_lio'),
         'mapping_backend必须为point_lio或fast_lio')
    need(config.get('navigation_planner', 'astar2d') in ('astar2d', 'hybrid'),
         'navigation_planner必须为astar2d或hybrid')
    for key in ('map_path', 'wheel_profile'):
        need(isinstance(config.get(key), str) and bool(config[key].strip()), key+'未设置')
    docking = config.get('docking', {})
    for key in ('position_tolerance_m', 'yaw_tolerance_rad', 'max_speed_m_s', 'max_yaw_rate_rad_s',
                'position_gain', 'heading_gain', 'final_yaw_gain', 'observation_max_age_s',
                'max_reprojection_error_px', 'settle_time_s', 'stationary_linear_m_s',
                'stationary_angular_rad_s', 'observation_timeout_s', 'collision_horizon_s'):
        need(finite(docking.get(key)) and docking[key] > 0, 'docking.'+key+'待确认（正有限数）')
    need(finite(docking.get('pose_ambiguity_margin_px')) and docking['pose_ambiguity_margin_px']>0,
         'docking.pose_ambiguity_margin_px位姿歧义门限待配置')
    camera = config.get('camera', {})
    markers = None
    try:
        from .known_markers import read_fixed_marker_map,checked_fixed_marker_map,model_errors
        from .marker_template import checked_ignore_top_rows
        marker_path = config.get('fixed_marker_map_path')
        if not isinstance(marker_path,str) or not marker_path:
            raise ValueError('fixed_marker_map_path固定ID位置表路径未设置')
        markers=checked_fixed_marker_map(config['_known_markers']) if '_known_markers' in config else read_fixed_marker_map(marker_path)
        checked_ignore_top_rows(markers['image_filter']['ignore_top_rows'],camera.get('image_height'))
    except (OSError, ValueError, TypeError) as exc:
        errors.append('固定ID位置映射：'+str(exc))
    if markers is not None:
        all_ids=[]
        for key,model in markers['workpieces'].items():
            errors.extend(model_errors(model,key))
            if isinstance(model,dict) and isinstance(model.get('codes'),list):
                all_ids.extend(code['marker_id'] for code in model['codes'] if isinstance(code,dict) and type(code.get('marker_id')) is int)
        need(len(set(all_ids))==len(all_ids),'不同桁架的已知ArUco ID仍按此前约定不得重复')
    from .marker_search import search_errors
    errors.extend(search_errors(config.get('marker_search')))
    speed=config.get('marker_search',{}).get('yaw_rate_rad_s') if isinstance(config.get('marker_search'),dict) else None
    if finite(speed) and finite(docking.get('max_yaw_rate_rad_s')):
        need(abs(speed)<=docking['max_yaw_rate_rad_s'],'找码旋转速度不能超过精调角速度上限')
    need(docking.get('allow_reverse') is True,'已确认找码后允许前进/后退精调，docking.allow_reverse应为true')
    from .camera_config import check_camera
    errors.extend(check_camera(config))
    for key in ('image_width','image_height'):
        if key in camera:
            need(type(camera[key]) is int and camera[key]>0,'camera.'+key+'必须为正整数像素')
    # One pending variable contains all six extrinsic values: [x,y,z,roll,pitch,yaw].
    # null means pending, never a measured zero transform.
    need(vector(camera.get('base_from_camera_xyzrpy'), 6),
         'camera.base_from_camera_xyzrpy外参待定：[x,y,z,roll,pitch,yaw]，单位m/rad')
    for key in ('image_topic', 'camera_info_topic', 'optical_frame'):
        need(isinstance(camera.get(key), str) and bool(camera[key].strip()), 'camera.'+key+'待提供')
    for name in ('pickup', 'dropoff'):
        station = config.get('stations', {}).get(name, {})
        if not isinstance(station,dict):
            errors.append(name+'必须为配置对象')
            continue
        if require_stations:
            need(vector(station.get('approach_map_xyyaw'), 3), name+'.approach_map_xyyaw地图接近点待设置')
        method=station.get('docking_method')
        if name=='dropoff':
            need(method=='navigation_then_known_first',
                 'dropoff应首层仅导航、第二层识别第一件桁架并在正前方距离S精调停车')
            placement=station.get('placement',{})
            if not isinstance(placement,dict):
                errors.append('dropoff.placement必须为配置对象')
                continue
            need(type(placement.get('max_layers')) is int and placement.get('max_layers')==2,
                 'dropoff当前只允许两层，后续流程待定')
            need(placement.get('pre_descent_alignment')=='none','dropoff下降前不进行上下桁架位姿对齐')
            need('alignment' not in placement,'dropoff旧四角三维对齐配置已废弃，请删除alignment')
            # These fields describe the implemented protocol/workflow, not
            # programmable firmware. Reject edits that would silently do nothing.
            from gripper_cell.interfaces import RmSignal, LiftDownStage
            fixed = {
                'first_layer_mode': 'navigation_only',
                'assembly_method': 'four_corner_insertion',
                'descent_stop_policy': 'two_stage_0x34_with_gripper_rack_reset_between_stages',
                'reset_complete_signal': int(RmSignal.GRIPPER_RACK_RESET),
                'gripper_rack_reset_control': 'jetson_0x22_then_0x32',
                'arm_descent_policy': 'follow_preseat_then_home_before_gripper_rack_reset',
                'lift_down_stage_encoding': {
                    'first_layer_to_base': int(LiftDownStage.FIRST_LAYER_TO_BASE),
                    'second_layer_preseat': int(LiftDownStage.SECOND_LAYER_PRESEAT),
                    'second_layer_to_base': int(LiftDownStage.SECOND_LAYER_TO_BASE),
                },
                'unload_start_condition': 'vehicle_docked_and_stationary_then_rm_0x04',
                'second_layer_vehicle_reference': 'preconfigured_first_workpiece_fixed_ids',
            }
            for key, expected in fixed.items():
                actual = placement.get(key)
                need(type(actual) is type(expected) and actual == expected
                     and (not isinstance(actual, dict) or all(type(v) is int for v in actual.values())),
                     'dropoff.placement.'+key+'与当前已实现流程/协议不一致，不能只修改配置切换')
            distance = placement.get('first_descent_mm')
            from gripper_cell.config import LIFT_MAX_TRAVEL_MM
            need(finite(distance) and 0 < distance < LIFT_MAX_TRAVEL_MM,
                 'dropoff.placement.first_descent_mm必须大于0且小于提升行程')
            need(type(placement.get('first_descent_distance_confirmed')) is bool,
                 'dropoff.placement.first_descent_distance_confirmed必须为布尔值')
            need(placement.get('after_two_layers') is None,
                 'dropoff.placement.after_two_layers尚未实现其他策略，请保留null并在两层后等待')
            continue
        need(method=='fixed_marker_model',name+'必须按固定ID查安装位置并进行车辆停车精调')
        if method=='fixed_marker_model':
            need('qr_model' not in station,name+'请使用固定ID位置表，不再加载旧随机ID/四位置配置')
    code = config.get('unload_arrival_command')
    need(code==0x24 and not isinstance(code,bool),'unload_arrival_command必须为已确认的0x24，不能与其他协议码冲突')
    firmware=config.get('rm_firmware',{})
    pulse_hz=firmware.get('lift_pulse_frequency_hz') if isinstance(firmware,dict) else None
    need(finite(pulse_hz) and pulse_hz>0,'rm_firmware.lift_pulse_frequency_hz固件匀速提升频率待提供（只记录、不下发）')
    rm=config.get('rm',{})
    tolerance=rm.get('lift_position_tolerance_mm') if isinstance(rm,dict) else None
    need(finite(tolerance) and tolerance>0,'rm.lift_position_tolerance_mm必须为正有限数（mm）')
    envelope=config.get('navigation_envelope',{})
    if not isinstance(envelope,dict):
        errors.append('navigation_envelope必须为配置对象')
    else:
        outline=envelope.get('loaded_outline_xy_m')
        need(isinstance(outline,list) and len(outline)>=3 and all(vector(p,2) for p in outline),
             'navigation_envelope.loaded_outline_xy_m带件水平外廓待标定')
        margin=envelope.get('clearance_margin_m')
        need(finite(margin) and margin>=0,'navigation_envelope.clearance_margin_m避障余量待确认')
    if require_hardware:
        need(config.get('physical_parameters_confirmed') is True, '现场集成参数尚未确认')
        dropoff=config['stations'].get('dropoff')
        placement=dropoff.get('placement') if isinstance(dropoff,dict) else None
        need(isinstance(placement,dict) and placement.get('first_descent_distance_confirmed') is True,
             '第二层首段下降量尚未现场确认，禁止启动真机搬运')
    return errors


def read(path):
    path = Path(path).resolve()
    data = read_document(path)
    if not isinstance(data, dict):
        raise IntegrationConfigError('集成配置必须是JSON或YAML映射')
    for name in ('map_path', 'wheel_profile', 'fixed_marker_map_path', 'lidar_config', 'lio_config'):
        if isinstance(data.get(name), str) and data[name]:
            candidate = Path(data[name]).expanduser()
            data[name] = str((path.parent / candidate).resolve() if not candidate.is_absolute() else candidate)
    data['_path'] = str(path)
    camera = data.get('camera')
    if isinstance(camera, dict):
        for key in ('parameters_path', 'field_parameters_path', 'initial_pose_parameters_path'):
            if camera.get(key):
                candidate = Path(camera[key]).expanduser()
                camera[key] = str((path.parent/candidate).resolve() if not candidate.is_absolute() else candidate)
    if data.get('fixed_marker_map_path'):
        from .known_markers import read_fixed_marker_map
        data['_known_markers']=read_fixed_marker_map(data['fixed_marker_map_path'])
    return data
