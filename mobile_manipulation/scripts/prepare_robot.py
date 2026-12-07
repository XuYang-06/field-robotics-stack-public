#!/usr/bin/env python3
"""Validate a migration YAML set and export existing module configurations. No hardware I/O."""
import argparse
import copy
import ipaddress
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from integration_core.config_files import read_document, write_document
from integration_core.marker_spacing import spacing_errors
from integration_core.upstream import NAV, load

NAMES=('chassis','lidar','lio','camera','board','extrinsics','survey','field_markers',
       'workpiece_markers','truss','integration')


def bundle(filename):
    filename=Path(filename).expanduser().resolve()
    robot=read_document(filename)
    if not isinstance(robot,dict) or robot.get('format_version')!=1:
        raise ValueError('robot.yaml必须使用format_version: 1')
    if not isinstance(robot.get('config'),dict):
        raise ValueError('robot.yaml的config必须是文件路径映射')
    paths={}
    for name in NAMES:
        value=robot.get('config',{}).get(name)
        if not isinstance(value,str) or not value:
            raise ValueError('config.'+name+'需要YAML文件路径')
        paths[name]=(filename.parent/Path(value).expanduser()).resolve()
    data={key:read_document(path) for key,path in paths.items()}
    if any(not isinstance(value,dict) for value in data.values()):
        raise ValueError('模块配置必须是YAML映射')
    return robot,paths,data


def render(robot,paths,data,output):
    """Translate editable YAML to native ROS/SDK formats, keeping one calibration source."""
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    (output/'fast_calib').mkdir()
    camera=data['camera']; ext=data['extrinsics'].get('base_from_camera_xyzrpy')
    config=copy.deepcopy(data['integration'])
    # Resolve inputs relative to their source YAML, never to the shell's cwd.
    config['wheel_profile']=str(paths['chassis'])
    config['fixed_marker_map_path']=str(paths['workpiece_markers'])
    config.update(lidar_config=str(output/'livox.json'),lio_config=str(paths['lio']),
                  lidar_interface=robot.get('lidar_interface'),host_cidr=robot.get('host_cidr'),
                  lidar_ip=data['lidar']['lidar_configs'][0]['ip'])
    if robot.get('control_protocol') == 'bunker_can':
        config['control_protocol'] = 'bunker_can'
        config['bunker'] = robot.get('bunker', {})
        rm_port = robot.get('rm_serial_port')
        if rm_port:
            config['rm_serial_port'] = rm_port
        config.setdefault('rm', {})['baud'] = robot.get('rm_serial_baud', 115200)
    else:
        config['usb_protocol'] = 'dual_a6_aa55'
        config['usb_port'] = robot.get('serial_port', 'auto')
        config.setdefault('rm', {})['baud'] = robot.get('serial_baud', 115200)
    # Mapping backend
    mapping_backend = robot.get('mapping_backend', 'point_lio')
    config['mapping_backend'] = mapping_backend
    map_path=config.get('map_path')
    if isinstance(map_path,str):
        config['map_path']=str((paths['integration'].parent/Path(map_path).expanduser()).resolve())
    c=config['camera']
    c.update(image_width=camera.get('image_width'),image_height=camera.get('image_height'),
             frame_rate_fps=robot.get('camera_fps'),base_from_camera_xyzrpy=ext,
             parameters_path=str(output/'camera_driver.yaml'),
             field_parameters_path=str(output/'field_detector.yaml'),
             initial_pose_parameters_path=str(output/'field_localization.yaml'))
    # Camera driver selection
    camera_type = robot.get('camera_type', 'hikvision_uvc')
    if camera_type == 'd435i':
        # D435i RealSense SDK driver
        c['camera_type'] = 'd435i'
        c['serial_number'] = robot.get('d435i_serial_number', '')
        c['driver_command'] = ['ros2', 'launch', 'go2_camera_bridge', 'd435i_aruco.launch.py']
        if c.get('serial_number'):
            c['driver_command'].append('serial_number:=' + c['serial_number'])
        if c.get('image_width'):
            c['driver_command'].append('color_width:=' + str(c['image_width']))
        if c.get('image_height'):
            c['driver_command'].append('color_height:=' + str(c['image_height']))
        if c.get('frame_rate_fps'):
            c['driver_command'].append('color_fps:=' + str(c['frame_rate_fps']))
        c['image_topic'] = c.get('image_topic', '/d435i/color/image_raw')
        c['camera_info_topic'] = c.get('camera_info_topic', '/d435i/color/camera_info')
        c['optical_frame'] = c.get('optical_frame', 'd435i_color_optical_frame')
        # D435i SDK provides intrinsics; skip manual calibration file for driver
        # Field detector and localizer still get generated
        detector={'dictionary':field['dictionary'],'marker_size':.3,'require_known_marker_size':True,
            'marker_sizes_by_id_json':json.dumps({str(v['id']):v['edge_m'] for v in entries} if usable else {}),
            'image_topic':c['image_topic'],'camera_info_topic':c['camera_info_topic'],
            'detections_topic':'/field_aruco/detections','poses_topic':'/field_aruco/poses',
            'debug_image_topic':'/field_aruco/debug_image','tf_prefix':'field_aruco_'}
        write_document(output/'field_detector.yaml',{'/**':{'ros__parameters':detector}})
        localizer=read_document(NAV/'src/drivers/go2_camera_bridge/config/aruco_initial_pose.yaml')
        lp=localizer['aruco_initial_pose']['ros__parameters']
        lp.update(anchors_configured=bool(usable),camera_extrinsic_configured=ext is not None,
            robot_to_camera_xyzrpy=ext if ext is not None else [0.]*6,camera_frame=c['optical_frame'],
            dictionary=field['dictionary'],tag_ids=[v['id'] for v in entries] if usable else [0],
            tag_map_poses_xyzrpy=[x for v in entries for x in v['map_xyzrpy']] if usable else [0.]*6)
        write_document(output/'field_localization.yaml',localizer)
    else:
        # Hikvision UVC/V4L2 camera (original path)
        driver={'capture_factory':'go2_camera_bridge.uvc_capture:open_camera',
        'capture_options_json':json.dumps({'device':robot.get('camera_device'),'width':c['image_width'],
            'height':c['image_height'],'frame_rate_fps':c['frame_rate_fps'],
            'read_timeout_ms':robot.get('camera_read_timeout_ms')}),
        'publish_rate':c['frame_rate_fps'],'output_width':c['image_width'],'output_height':c['image_height'],
        'image_topic':c['image_topic'],'camera_info_topic':c['camera_info_topic'],'frame_id':c['optical_frame'],
        'frame_max_age_s':robot.get('camera_frame_max_age_s'),
        'calibration_confirmed':robot.get('camera_calibration_confirmed',False),
        'calibration_width':c['image_width'],'calibration_height':c['image_height'],
        'camera_matrix':camera['camera_matrix']['data'],'distortion_coefficients':camera['distortion_coefficients']['data']}
    write_document(output/'camera_driver.yaml',{'hikvision_camera_bridge':{'ros__parameters':driver}})
    field=data['field_markers']; entries=field.get('markers',[])
    usable=field.get('enabled') is True and entries and all(type(v.get('id')) is int and
        isinstance(v.get('map_xyzrpy'),list) and len(v['map_xyzrpy'])==6 for v in entries)
    detector={'dictionary':field['dictionary'],'marker_size':.3,'require_known_marker_size':True,
        'marker_sizes_by_id_json':json.dumps({str(v['id']):v['edge_m'] for v in entries} if usable else {}),
        'image_topic':c['image_topic'],'camera_info_topic':c['camera_info_topic'],
        'detections_topic':'/field_aruco/detections','poses_topic':'/field_aruco/poses',
        'debug_image_topic':'/field_aruco/debug_image','tf_prefix':'field_aruco_'}
    write_document(output/'field_detector.yaml',{'/**':{'ros__parameters':detector}})
    localizer=read_document(NAV/'src/drivers/go2_camera_bridge/config/aruco_initial_pose.yaml')
    lp=localizer['aruco_initial_pose']['ros__parameters']
    lp.update(anchors_configured=bool(usable),camera_extrinsic_configured=ext is not None,
        robot_to_camera_xyzrpy=ext if ext is not None else [0.]*6,camera_frame=c['optical_frame'],
        dictionary=field['dictionary'],tag_ids=[v['id'] for v in entries] if usable else [0],
        tag_map_poses_xyzrpy=[x for v in entries for x in v['map_xyzrpy']] if usable else [0.]*6)
    write_document(output/'field_localization.yaml',localizer)
    write_document(output/'integration.yaml',config)
    survey=copy.deepcopy(data['survey'])
    survey['camera']={'model':camera.get('camera_name'),'image_topic':c['image_topic'],
        'camera_info_topic':c['camera_info_topic'],'optical_frame':c['optical_frame'],
        'image_width':c['image_width'],'image_height':c['image_height'],
        'distortion_model':camera['distortion_model'],'intrinsic_matrix':camera['camera_matrix']['data'],
        'distortion_coefficients':camera['distortion_coefficients']['data'],'body_to_camera_optical_xyzrpy':ext}
    survey['markers']={'dictionary':field['dictionary'],'layout':entries}
    write_document(output/'survey.yaml',survey)
    truss=copy.deepcopy(data['truss']);truss['body_from_camera_xyzrpy']=ext
    write_document(output/'truss_alignment.yaml',truss)
    for name in ('camera','board'):write_document(output/'fast_calib'/(name+'.yaml'),data[name])
    write_document(output/'livox.json',data['lidar'])
    env={'WHEELED_CONFIG':paths['chassis'],'WHEELED_LIO_CONFIG':paths['lio'],
         'WHEELED_LIVOX_CONFIG':output/'livox.json','WHEELED_SURVEY_CONFIG':output/'survey.yaml',
         'WHEELED_BRIDGE_PATH':NAV/'integrations/ros2_bridge/rostoc.py',
         'INTEGRATION_CONFIG':output/'integration.yaml','TRUSS_ALIGNMENT_CONFIG':output/'truss_alignment.yaml',
         'FAST_CALIB_CONFIG':output/'fast_calib','FAST_CALIB_CAMERA_DEVICE':robot.get('camera_device'),
         'FAST_CALIB_CAMERA_FPS':robot.get('camera_fps'),
         'MID360_INTERFACE':robot.get('lidar_interface'),'MID360_HOST_CIDR':robot.get('host_cidr'),
         'MID360_LIDAR_IP':data['lidar']['lidar_configs'][0]['ip'],
         'WHEELED_ROS_DOMAIN_ID':robot.get('ros_domain_id',0),'ROS_DOMAIN_ID':robot.get('ros_domain_id',0)}
    if robot.get('control_protocol') == 'bunker_can':
        bunker = robot.get('bunker', {})
        env.update(BUNKER_CAN_INTERFACE=bunker.get('can_interface', 'can0'),
                   BUNKER_CMD_VEL_TOPIC=bunker.get('cmd_vel_topic', '/cmd_vel'))
        if robot.get('rm_serial_port'):
            env['RM_SERIAL_PORT'] = robot['rm_serial_port']
    else:
        env.update(WHEELED_USB_PORT=robot.get('serial_port','auto'),WHEELED_USB_BAUD=robot.get('serial_baud',115200))
    (output/'environment.sh').write_text('# Generated configuration paths; regenerate after moving the package.\n'+
        ''.join('export %s=%s\n' % (key,shlex.quote(str(value))) for key,value in env.items() if value is not None))
    return config


def check(robot,paths,data,output,component):
    errors=[]
    def attempt(label,operation):
        try:operation()
        except (ValueError,TypeError,KeyError,OSError,ImportError,AttributeError) as exc:errors.append(label+': '+str(exc))
    domain=robot.get('ros_domain_id')
    if type(domain) is not int or not 0<=domain<=232:errors.append('ros_domain_id需为0～232整数')
    def network():
        if not isinstance(robot.get('lidar_interface'),str) or not robot['lidar_interface'].strip():
            raise ValueError('lidar_interface网卡名称待填')
        host=ipaddress.IPv4Interface(robot['host_cidr'])
        config=data['lidar'];devices=[key for key in ('MID360','Mid360s') if key in config]
        if len(devices)!=1 or len(config['lidar_configs'])!=1:raise ValueError('当前驱动要求一台MID360/Mid360s')
        lidar=config['lidar_configs'][0];ip=ipaddress.IPv4Address(lidar['ip'])
        if ip==host.ip or ip not in host.network:raise ValueError('雷达与主机需不同IP且在同一子网')
        device=config[devices[0]]
        for key in ('cmd_data_ip','push_msg_ip','point_data_ip','imu_data_ip'):
            if ipaddress.IPv4Address(device['host_net_info'][key])!=host.ip:raise ValueError('主机IP不一致：'+key)
        for section in ('host_net_info','lidar_net_info'):
            for key,value in device[section].items():
                if key.endswith('_port') and (type(value) is not int or not 1<=value<=65535):raise ValueError('UDP端口无效：'+key)
        if any(value!=0 for value in lidar['extrinsic_parameter'].values()):
            raise ValueError('驱动外参需为零，安装外参统一配置chassis.yaml，避免重复变换')
    attempt('雷达网络',network)
    if component!='calibration':
        if robot.get('control_protocol') not in ('stm32_a6', 'bunker_can'):errors.append('control_protocol必须为stm32_a6或bunker_can')
        attempt('底盘',lambda:load('_migration_profile','src/bringup/vehicle_simulator/launch/wheeled_navigation_profile.py').load_wheeled_profile(paths['chassis']))
        if robot.get('control_protocol') == 'bunker_can':
            bunker = robot.get('bunker', {})
            if not isinstance(bunker, dict) or not isinstance(bunker.get('can_interface'), str) or not bunker['can_interface'].strip():
                errors.append('bunker.can_interface需指定CAN接口名')
        else:
            if not isinstance(robot.get('serial_port'),str) or not robot['serial_port'].strip():errors.append('serial_port待填auto或实际串口路径')
            if type(robot.get('serial_baud')) is not int or robot['serial_baud']<=0:errors.append('serial_baud需为正整数')
        def lio():
            import numpy as np
            params=data['lio']['/**']['ros__parameters']['mapping']
            rotation=np.asarray(params['extrinsic_R'],dtype=float).reshape(3,3)
            translation=np.asarray(params['extrinsic_T'],dtype=float)
            if translation.shape!=(3,) or not np.isfinite(translation).all() or not np.isfinite(rotation).all():raise ValueError('LiDAR/IMU外参数值无效')
            if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(rotation),1,atol=1e-6):raise ValueError('extrinsic_R必须为正交旋转矩阵')
        attempt('LiDAR/IMU外参',lio)
    if component=='survey':
        sys.path.insert(0,str(NAV/'src/navigation/wheeled_nav'))
        attempt('自主建图',lambda:load('_migration_survey','src/navigation/wheeled_survey/scripts/survey_core.py').validate_config(data['survey']))
    if component in ('calibration','integration'):
        def camera():
            value=data['camera'];k=value['camera_matrix']['data'];dist=value['distortion_coefficients']['data']
            for key in ('image_width','image_height'):
                if type(value[key]) is not int or value[key]<=0:raise ValueError(key+'待标定')
            if not isinstance(k,list) or len(k)!=9 or any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for x in k):raise ValueError('K需要9个有限数')
            if k[0]<=0 or k[4]<=0 or k[6:]!=[0,0,1]:raise ValueError('K无效')
            if not isinstance(dist,list) or len(dist) not in (4,5,8) or any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for x in dist):raise ValueError('畸变D无效')
            if not isinstance(robot.get('camera_device'),str) or not robot['camera_device'].startswith('/dev/'):raise ValueError('camera_device待填')
            rate=robot.get('camera_fps')
            if isinstance(rate,bool) or not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<=0:raise ValueError('camera_fps需为正有限数')
        attempt('相机',camera)
    if component=='calibration':
        scene=load('_migration_calib','scripts/fast_calib_scene.py')
        attempt('FAST-Calib内参',lambda:scene.intrinsics(data['camera']))
        attempt('FAST-Calib板',lambda:scene.target_parameters(data['board']))
    if component=='integration':
        from integration_core.config import read,validate
        from integration_core.ros_runtime import arm_config
        def integration():
            config=read(output/'integration.yaml')
            errors.extend(validate(config))
            errors.extend(arm_config(config).check())
        attempt('搬运配置',integration)
    field=data['field_markers']
    if field.get('enabled') is True:
        def field_checks():
            from integration_core.aruco_detection import dictionary_size
            count=dictionary_size(field['dictionary']);seen=set()
            if not field['markers']:raise ValueError('启用场地定位时至少配置一个场地码')
            for entry in field['markers']:
                ident=entry['id'];edge=entry['edge_m'];pose=entry['map_xyzrpy']
                if type(ident) is not int or not 0<=ident<count or ident in seen:raise ValueError('场地码ID缺失/重复/越界')
                seen.add(ident)
                if not isinstance(edge,(int,float)) or isinstance(edge,bool) or not math.isfinite(edge) or edge<=0:raise ValueError('场地码边长无效')
                if not isinstance(pose,list) or len(pose)!=6 or any(not isinstance(x,(int,float)) or isinstance(x,bool) or not math.isfinite(x) for x in pose):raise ValueError('场地码地图6D位姿待测量')
            errors.extend(spacing_errors(field['markers'],field.get('spacing_checks',[]),'label','map_xyzrpy'))
        attempt('场地码',field_checks)
    return errors


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config/migration/robot.yaml')
    parser.add_argument('--component',choices=('navigation','survey','integration','calibration'),default='navigation')
    parser.add_argument('--export-dir',type=Path,help='校验通过后生成模块配置和environment.sh，不启动任何节点')
    args=parser.parse_args(argv)
    try:
        robot,paths,data=bundle(args.config)
        with tempfile.TemporaryDirectory(prefix='robot-config-') as tmp:
            temp=Path(tmp);render(robot,paths,data,temp)
            errors=check(robot,paths,data,temp,args.component)
        if errors:
            print('配置尚未就绪；未连接设备、未导出运行配置：')
            for error in errors:print(' - '+error)
            return 2
        if args.export_dir:
            target=args.export_dir.expanduser().resolve()
            if target.exists():raise ValueError('导出目录已存在，请指定新目录，避免覆盖已有配置')
            render(robot,paths,data,target)
            print('已导出：'+str(target/'environment.sh'))
        print(args.component+'配置检查通过；仅软件配置检查，不代表实测标定或运动验证通过。')
        return 0
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,OSError,ImportError) as exc:
        print('配置错误：'+str(exc),file=sys.stderr);return 2


if __name__=='__main__':raise SystemExit(main())
