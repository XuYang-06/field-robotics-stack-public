"""Owned Linux launch process groups and explicit PCD save validation."""
import os
import json
from pathlib import Path
import signal
import subprocess
import time
from .upstream import NAV


# ---------------------------------------------------------------------------
# Mapping backend selection
# ---------------------------------------------------------------------------

def mapping_launch_script(config):
    """Return the mapping launch script path based on configured backend."""
    backend = config.get('mapping_backend', 'point_lio')
    if backend == 'fast_lio':
        return NAV / 'scripts/start_wheeled_fastlio_mapping.sh'
    elif backend == 'point_lio':
        return NAV / 'scripts/start_wheeled_mapping.sh'
    else:
        raise ValueError(f'mapping_backend must be point_lio or fast_lio, got {backend}')


def mapping_has_save_service(config):
    """Whether the mapping backend provides /save_map service."""
    backend = config.get('mapping_backend', 'point_lio')
    # Point-LIO provides /save_map via std_srvs/Trigger
    # FAST-LIO saves PCD on exit (SIGINT)
    return backend == 'point_lio'


def sensor_environment(config):
    env=dict(os.environ)
    for key,name in (('wheel_profile','WHEELED_CONFIG'),('lidar_config','WHEELED_LIVOX_CONFIG'),
                     ('lio_config','WHEELED_LIO_CONFIG'),('lidar_interface','MID360_INTERFACE'),
                     ('host_cidr','MID360_HOST_CIDR'),('lidar_ip','MID360_LIDAR_IP')):
        if config.get(key):env[name]=str(config[key])
    return env


def valid_pcd(path):
    path = Path(path)
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        points = None
        for _ in range(100):
            line = stream.readline(4096)
            if not line:
                return False
            parts = line.split()
            if parts and parts[0].upper() == b'POINTS':
                try:
                    points = int(parts[1])
                except (ValueError, IndexError):
                    return False
            if parts and parts[0].upper() == b'DATA':
                return points is not None and points > 0 and bool(stream.read(1))
    return False


class LaunchProcesses:
    def __init__(self):
        self.mapping = self.navigation = None
        self.vision = []

    def _start(self, arguments, env):
        if os.name != 'posix':
            raise RuntimeError('ROS2真实启动只支持Jetson/Linux；Windows可运行离线测试')
        return subprocess.Popen(arguments,cwd=str(NAV),env=env,start_new_session=True)

    def start_mapping(self, map_path, config=None):
        if self.mapping is not None or self.navigation is not None:
            raise RuntimeError('已有本任务启动的建图/导航进程')
        if Path(map_path).exists():
            raise RuntimeError('建图输出已存在，请选择新路径，不覆盖已有地图：'+map_path)
        env = dict(sensor_environment(config or {}), MAPPING_OUTPUT_PATH=map_path)
        script = mapping_launch_script(config or {})
        self.mapping = self._start(['bash', str(script)], env)

    @staticmethod
    def stop_process(process):
        if process is None:
            return
        if process.poll() is None:
            if os.getpgid(process.pid) != process.pid:
                raise RuntimeError('拒绝向非本任务独立进程组发送退出信号')
            os.killpg(process.pid,signal.SIGINT)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError('建图/导航未正常退出；不启动第二套雷达节点') from exc

    def finish_mapping(self, map_path, config=None):
        if self.mapping is None or self.mapping.poll() is not None:
            raise RuntimeError('建图进程没有运行，不能确认地图完成')
        backend = (config or {}).get('mapping_backend', 'point_lio')
        if backend == 'fast_lio':
            # FAST-LIO saves PCD on clean exit (SIGINT).
            # We must stop the process first, then validate the PCD.
            self.stop_process(self.mapping)
            self.mapping = None
            # Wait briefly for PCD write to complete
            for _ in range(50):  # up to 5 seconds
                if valid_pcd(map_path):
                    return
                time.sleep(0.1)
            if not valid_pcd(map_path):
                raise RuntimeError('FAST-LIO退出后未生成有效PCD；检查pcd_save配置和输出路径')
        else:
            # Point-LIO: PCD should already exist via /save_map service
            if not valid_pcd(map_path):
                raise RuntimeError('地图服务尚未生成有效非空PCD')
            self.stop_process(self.mapping)
            self.mapping = None

    def start_navigation(self, config, dry_run):
        if self.mapping is not None or self.navigation is not None:
            raise RuntimeError('建图必须先保存并正常退出')
        if not valid_pcd(config['map_path']):
            raise RuntimeError('导航地图无效')
        planner = config.get('navigation_planner', 'astar2d')
        if planner not in ('astar2d', 'hybrid'):
            raise ValueError('navigation_planner必须为astar2d或hybrid')
        from .envelope import derive_profile
        from .upstream import ROOT
        derived,_=derive_profile(config['wheel_profile'],config['navigation_envelope'],
                                 ROOT/'runtime'/'transport_wheel_profile.yaml')
        env = dict(sensor_environment(config), INTEGRATION_EXTERNAL_BRIDGE='1',
                   INTEGRATION_NAV_TOPIC='/integration/navigation_cmd_vel_raw',
                   WHEELED_NAV_OVERLAY=str(NAV/('install_astar2d' if planner == 'astar2d' else 'install_hybrid')),
                   WHEELED_BRIDGE_PATH=str(NAV/'integrations/ros2_bridge/rostoc.py'))
        entry = 'start_wheeled_astar2d_navigation.sh' if planner == 'astar2d' else 'start_wheeled_hybrid_navigation.sh'
        args = ['bash',str(NAV/'scripts'/entry),
                '--dry-run' if dry_run else '--motion',
                'pcd_path:='+config['map_path'],'wheeled_config:='+derived]
        self.navigation = self._start(args,env)

    def start_vision(self, config, mapping_phase=False):
        """Start vision processes.

        Parameters
        ----------
        mapping_phase : bool
            If True, start only camera driver and field detection;
            skip workpiece-specific nodes to avoid duplicate camera starts.
        """
        if self.vision:
            raise RuntimeError('视觉节点已经启动')
        camera=config['camera']
        env=dict(os.environ)
        driver=camera.get('driver_command')
        from .upstream import ROOT
        import sys
        try:
            if driver:
                if not isinstance(driver,list) or not all(isinstance(v,str) and v for v in driver):
                    raise ValueError('camera.driver_command必须为明确的argv列表，不执行拼接shell文本')
                driver = list(driver)
                if 'hikvision_aruco.launch.py' in driver:
                    models=config.get('_known_markers',{}).get('workpieces',{})
                    if models:
                        dictionary=next(iter(models.values()))['aruco_dictionary']
                        sizes={str(code['marker_id']):code['edge_m'] for model in models.values()
                               if model['aruco_dictionary']==dictionary for code in model['codes']
                               if type(code.get('marker_id')) is int}
                        driver.extend(['dictionary:='+dictionary,'marker_sizes_by_id_json:='+json.dumps(sizes),
                                       'require_known_marker_size:=true'])
                    for key,argument in (('image_width','output_width'),('image_height','output_height'),
                                         ('frame_rate_fps','publish_rate'),('image_topic','image_topic'),
                                         ('camera_info_topic','camera_info_topic'),('optical_frame','frame_id')):
                        if camera.get(key) is not None:
                            driver.append(argument+':='+str(camera[key]))
                    for key,argument in (('parameters_path','camera_parameters'),
                                         ('field_parameters_path','field_parameters')):
                        if camera.get(key):
                            driver.append(argument+':='+camera[key])
                self.vision.append(self._start(driver,env))
            if not mapping_phase:
                # Full vision: aruco_initial_pose + workpiece QR detection
                self.vision.append(self._start(['ros2','run','go2_camera_bridge','aruco_initial_pose',
                    '--ros-args','--params-file',str(camera.get('initial_pose_parameters_path') or
                        NAV/'src/drivers/go2_camera_bridge/config/aruco_initial_pose.yaml')],env))
                self.vision.append(self._start([sys.executable,str(ROOT/'run_qr.py'),
                                               '--config',config['_path']],env))
            # During mapping_phase: only camera driver is started (above),
            # field detection is handled by the marker collector in ros_runtime.
        except Exception:
            for process in self.vision:
                self.stop_process(process)
            self.vision.clear()
            raise

    def check_health(self, mapping=False):
        process = self.mapping if mapping else self.navigation
        if process is None or process.poll() is not None:
            raise RuntimeError('建图/导航进程已退出')
        if not mapping and any(p.poll() is not None for p in self.vision):
            raise RuntimeError('相机/ArUco视觉节点已退出')

    def close(self):
        for process in (self.mapping,self.navigation,*self.vision):
            self.stop_process(process)
