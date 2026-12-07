"""Single Python process owns cell/Z1, marker docking and the only USB handle.

Importing this module does not initialize ROS or open devices. ROS is imported
only by run(). Mapping/planning keep their preserved ROS subprocesses.
"""
import json
import math
import re
from pathlib import Path
import threading
import time
import uuid

from .motion import (Mode, MotionArbiter, Standstill, AlignmentDwell,
                     docking_command, xyzrpy_matrix)
from .processes import LaunchProcesses
from .upstream import NAV, ROOT, load, wheel_protocol, collision_model
from .bunker_adapter import BunkerAdapter, BunkerConfig
from .workflow import AlternatingWorkflow
from .qr_model import docking_goal
from .marker_search import MarkerSearch


def wheel_profile(config,dry_run):
    from .envelope import derive_profile
    path,_=derive_profile(config['wheel_profile'],config['navigation_envelope'],
                          ROOT/'runtime'/'transport_wheel_profile.yaml')
    module=load('_integration_wheel_profile',
        'src/bringup/vehicle_simulator/launch/wheeled_navigation_profile.py')
    return module.load_wheeled_profile(path,not dry_run,dry_run)


def arm_config(config):
    from gripper_cell import CellConfig
    cfg = CellConfig()
    arm = config.get('arm', {})
    if not isinstance(arm, dict):
        raise ValueError('arm必须为配置对象')
    for key in ('home_pose','motion_precision_mm','sdk_lib_path','tool_offset_mm'):
        if arm.get(key) is not None:
            setattr(cfg.arm,key,arm[key])
    rm = config.get('rm', {})
    if not isinstance(rm, dict):
        raise ValueError('rm必须为配置对象')
    if 'lift_position_tolerance_mm' in rm:
        cfg.rm.lift_position_tolerance_mm = rm['lift_position_tolerance_mm']
    if 'baud' in rm:
        cfg.rm.baud = rm['baud']
    stations=config.get('stations',{})
    if not isinstance(stations,dict) or not isinstance(stations.get('dropoff',{}),dict):
        raise ValueError('stations/dropoff必须为配置对象')
    placement=stations.get('dropoff',{}).get('placement',{})
    if not isinstance(placement,dict):
        raise ValueError('dropoff.placement必须为配置对象')
    if 'first_descent_mm' in placement:
        cfg.rm.stack_first_descent_mm=placement['first_descent_mm']
    cfg.rm.stack_first_descent_confirmed=placement.get('first_descent_distance_confirmed') is True
    return cfg


def run(config, *, dry_run=False, trips=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import TwistStamped, PointStamped, PoseWithCovarianceStamped
    from nav_msgs.msg import Odometry, OccupancyGrid, GridCells
    from std_msgs.msg import Bool, Empty, String
    from std_srvs.srv import Trigger
    from gripper_cell import CellController, CellPhase, SerialLink
    from gripper_cell.errors import CellError
    from .usb import SharedUsb, resolve_port

    profile = wheel_profile(config,dry_run)
    if (config['docking']['max_speed_m_s']>profile['max_speed'] or
            config['docking']['max_yaw_rate_rad_s']>profile['max_yaw_rate']):
        raise ValueError('精调速度上限不能超过所选底盘配置的导航门控上限')
    control_protocol = config.get('control_protocol', config.get('usb_protocol', 'dual_a6_aa55'))
    use_bunker = control_protocol == 'bunker_can'
    protocol = None if use_bunker else wheel_protocol()

    class Runtime(Node):
        def __init__(self):
            super().__init__('integration_controller')
            self.lock = threading.RLock()
            self.config, self.dry_run = config,dry_run
            self.dock = config['docking']
            self.arbiter = MotionArbiter()
            self.stage = 'STARTING'
            self.fault = None
            self.stop_event = threading.Event()
            self.map_finish = threading.Event()
            self.processes = LaunchProcesses()
            self.bus = None
            self.bunker = None
            self.use_bunker = use_bunker
            cfg = arm_config(config)
            if dry_run:
                self.cell = CellController.simulated(cfg,scale=0.05)
            elif use_bunker:
                # BUNKER mode: chassis via CAN, RM mechanism via independent serial
                bunker_cfg_data = config.get('bunker', {})
                bcfg = BunkerConfig(
                    can_interface=bunker_cfg_data.get('can_interface', 'can0'),
                    cmd_vel_topic=bunker_cfg_data.get('cmd_vel_topic', '/cmd_vel'),
                    odom_topic=bunker_cfg_data.get('odom_topic', '/odom'),
                    max_linear_x=bunker_cfg_data.get('max_linear_x', 1.0),
                    max_angular_z=bunker_cfg_data.get('max_angular_z', 1.0),
                    command_timeout_s=bunker_cfg_data.get('command_timeout_s', 0.25),
                    real_output=not dry_run,
                )
                self.bunker = BunkerAdapter(bcfg)
                self.bunker.attach(self)
                # RM mechanism uses independent serial if configured
                rm_port = config.get('rm_serial_port')
                if rm_port:
                    cfg.rm.port = rm_port
                    rm_link = SerialLink(cfg.rm.port, cfg.rm.baud)
                    self.cell = CellController(cfg, serial_link=rm_link)
                    try:
                        self.cell.open()
                    except Exception:
                        self.bunker.close()
                        raise
                else:
                    # No RM serial configured yet -- simulated cell for now
                    self.cell = CellController.simulated(cfg, scale=0.05)
            else:
                cfg.validate_hardware()
                cfg.rm.port=resolve_port(config['usb_port'])
                self.bus = SharedUsb(SerialLink(cfg.rm.port,cfg.rm.baud))
                self.bus.start()
                self.cell = CellController(cfg,serial_link=self.bus.rm_channel)
                try:
                    self.cell.open()
                except Exception:
                    self.bus.close()
                    raise
            self.mapping_active = False
            self.map_saved = False
            self.navigation_started = False
            self.still = Standstill(self.dock['stationary_linear_m_s'],self.dock['stationary_angular_rad_s'],
                                   self.dock['settle_time_s'],0.5)
            self.alignment=AlignmentDwell(self.dock['settle_time_s'],self.dock['observation_max_age_s'])
            self.pose = None
            self.odom_received = 0.0
            self.ready = False
            self.last_sensor_pose = None
            self.mapping_seed = None
            self.mapping_seed_sent = False
            self.tracking = ''
            self.tracking_received = 0.0
            self.tracking_goal_stamp = 0
            self.planner_arrived_token = None
            self.planner_map_stamp = 0
            self.planner_map_dirty = True
            self.planner_received = 0.0
            self.gate_state = ''
            self.gate_received = 0.0
            self.observation = None
            self.last_qr_stamp = 0.0
            self.marker_missing_since = None
            self.station = None
            self.station_name = None
            self.costmap = None
            self.costmap_received = 0.0
            self.grids, self.obstacles = {}, {}
            self.collision_stamp = 0
            self.mode_ros_started = self.ros_time()
            self.zero_ack = False
            self.final = (0.0,0.0)
            self.final_received = 0.0
            self.final_stamp = 0.0
            self.tx_frames = 0
            self.rx_commands = 0
            self.last_raw = (0.0,0.0)
            self.output_state = 'STARTING'
            self.saturated = False
            self.wheel = dict(profile['bridge_parameters'])
            self.base_from_camera = xyzrpy_matrix(config['camera']['base_from_camera_xyzrpy'])
            self.marker_search=None
            # Field marker collection during mapping
            self.field_marker_collector = None
            self.field_odom_buffer = None
            self.field_map_session_id = None
            self.source_qos = QoSProfile(depth=2,reliability=ReliabilityPolicy.RELIABLE,
                                        durability=DurabilityPolicy.VOLATILE)
            retained = QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,
                                  durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.raw_pub = self.create_publisher(TwistStamped,'/wheeled_nav/cmd_vel_raw',self.source_qos)
            self.goal_pub = self.create_publisher(PointStamped,'/go2_ground_nav/clicked_goal',10)
            self.seed_pub = self.create_publisher(PoseWithCovarianceStamped,'/initialpose',5)
            self.reset_pub = self.create_publisher(Empty,'/go2_ground_nav/reset_navigation',10)
            self.status_pub = self.create_publisher(String,'/integration/status',10)
            self.bridge_pub = self.create_publisher(String,'/rostoc/status',2)
            self.create_subscription(TwistStamped,'/integration/navigation_cmd_vel_raw',self.on_nav,self.source_qos)
            self.create_subscription(TwistStamped,('/wheeled_nav/cmd_vel_checked' if dry_run else '/wheeled_nav/cmd_vel'),
                                     self.on_final,self.source_qos)
            self.create_subscription(Odometry,'/state_estimation',self.on_odom,qos_profile_sensor_data)
            self.create_subscription(Bool,'/localization_ready',self.on_ready,10)
            self.create_subscription(String,'/localization_status',self.on_localizer_status,retained)
            self.create_subscription(String,'/hybrid_astar/tracking_status',self.on_tracking,5)
            self.create_subscription(String,'/hybrid_astar/status',self.on_planner,10)
            self.create_subscription(String,'/wheeled_nav/gate_status',self.on_gate,5)
            self.create_subscription(String,'/integration/qr_observations',self.on_markers,10)
            self.create_subscription(OccupancyGrid,'/hybrid_astar/costmap',self.on_grid,retained)
            self.create_subscription(GridCells,'/hybrid_astar/collision_obstacles',self.on_obstacles,retained)
            self.save_client = self.create_client(Trigger,'/save_map')
            self.create_service(Trigger,'/integration/finish_mapping',self.finish_mapping_request)
            self.create_service(Trigger,'/integration/stop',self.stop_request)
            self.create_service(Trigger,'/integration/record_pickup_zone',
                                lambda request,response:self.record_zone('pickup',response))
            self.create_service(Trigger,'/integration/record_dropoff_zone',
                                lambda request,response:self.record_zone('dropoff',response))
            self.create_timer(0.05,self.tick)
            self.create_timer(0.20,self.publish_status)
            self.worker = threading.Thread(target=self.work,name='integration-workflow',daemon=True)
            self.worker.start()

        def ros_time(self):
            return self.get_clock().now().nanoseconds*1e-9

        @staticmethod
        def stamp(message):
            return message.header.stamp.sec + message.header.stamp.nanosec*1e-9

        @staticmethod
        def yaw(q):
            return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))

        def set_stage(self, stage, mode):
            with self.lock:
                self.stage = stage
                self.arbiter.set_mode(mode,time.monotonic())
                self.mode_ros_started = self.ros_time()
                self.zero_ack = False
                self.final = (0.0,0.0)
                self.final_received = 0.0
                if mode == Mode.DOCKING:
                    self.observation = None
                    self.marker_missing_since = time.monotonic()
                    self.alignment=AlignmentDwell(self.dock['settle_time_s'],self.dock['observation_max_age_s'])
                    self.marker_search=MarkerSearch(self.config['marker_search'],time.monotonic())
                else:
                    self.marker_search=None
            self.get_logger().info(stage+' / '+mode.value)

        def fail(self, error):
            if self.fault is not None:
                return
            self.fault = str(error)
            self.output_state='FAULT'
            self.stop_event.set()
            self.set_stage('FAULT',Mode.FAULT)
            self.stop_vehicle()
            try:
                self.cell.abort()
            except Exception as exc:
                self.get_logger().error('机构停止请求未能完成：'+str(exc))
            self.get_logger().error(self.fault)

        def cancelled(self):
            return self.stop_event.is_set()

        def guard(self, check):
            if self.cancelled():
                raise CellError(self.fault or '用户停止任务')
            check()

        def wait_stationary(self, check):
            while not self.still.stationary(time.monotonic()):
                self.guard(check)
                if self.mapping_active:
                    self.processes.check_health(mapping=True)
                elif self.navigation_started:
                    self.processes.check_health()
                self.stop_event.wait(0.02)
            self.guard(check)

        def on_nav(self, message):
            now, stamp = time.monotonic(),self.stamp(message)
            t = message.twist
            values=(t.linear.x,t.linear.y,t.linear.z,t.angular.x,t.angular.y,t.angular.z)
            age=self.ros_time()-stamp
            if (message.header.frame_id!='vehicle' or not -0.05<=age<=0.30 or
                    not all(math.isfinite(v) for v in values) or any(abs(values[i])>1e-6 for i in (1,2,3,4))):
                return
            self.arbiter.accept('navigation',values[0],values[5],now,now-age)

        def on_final(self, message):
            self.rx_commands+=1
            t=message.twist
            stamp=self.stamp(message)
            values=(t.linear.x,t.linear.y,t.linear.z,t.angular.x,t.angular.y,t.angular.z)
            if (message.header.frame_id!='vehicle' or stamp<self.mode_ros_started or
                    stamp<=self.final_stamp or not -0.05<=self.ros_time()-stamp<=0.30 or
                    not all(math.isfinite(v) for v in values) or any(abs(values[i])>1e-6 for i in (1,2,3,4))):
                return
            self.final_stamp=stamp
            self.final=(values[0],values[5])
            self.final_received=time.monotonic()
            if self.final==(0.0,0.0):
                self.zero_ack=True

        def on_odom(self, message):
            if message.header.frame_id.lstrip('/') not in ('map','camera_init'):
                return
            p,q=message.pose.pose.position,message.pose.pose.orientation
            values=(p.x,p.y,q.x,q.y,q.z,q.w)
            stamp=self.stamp(message)
            if not all(math.isfinite(v) for v in values) or not 0.9<=sum(v*v for v in values[2:])<=1.1:
                return
            if not -0.05<=self.ros_time()-stamp<=0.5:
                return
            heading=self.yaw(q)
            c,s=math.cos(heading),math.sin(heading)
            pose=(p.x-c*profile['sensor_offset_x']+s*profile['sensor_offset_y'],
                  p.y-s*profile['sensor_offset_x']-c*profile['sensor_offset_y'],heading)
            now=time.monotonic()
            if self.still.previous is not None and stamp<=self.still.previous[1]:
                return
            self.still.observe(pose,stamp,now)
            self.pose,self.odom_received=pose,now
            import copy
            self.last_sensor_pose=copy.deepcopy(message.pose)
            # Feed field marker odometry buffer during mapping
            if self.field_odom_buffer is not None and self.mapping_active:
                import numpy as np
                translation = np.array([p.x, p.y, message.pose.pose.position.z])
                quaternion = np.array([q.x, q.y, q.z, q.w])
                self.field_odom_buffer.add(stamp, translation, quaternion)

        def on_ready(self,message):
            self.ready=bool(message.data)

        def on_localizer_status(self,message):
            # The PCD and final mapping sensor pose share camera_init axes.
            # Seed the restarted localizer once, then require its real match.
            if (self.navigation_started and self.mapping_seed is not None and not self.mapping_seed_sent
                    and message.data.startswith('WAITING_FOR_INITIALPOSE')):
                seed=PoseWithCovarianceStamped()
                seed.header.frame_id='map'
                seed.header.stamp=self.get_clock().now().to_msg()
                seed.pose=self.mapping_seed
                self.seed_pub.publish(seed)
                self.mapping_seed_sent=True

        def on_tracking(self,message):
            try:
                data=json.loads(message.data)
                self.tracking=str(data['state'])
                self.tracking_goal_stamp=data.get('goal_stamp_ns',0)
                self.tracking_received=time.monotonic()
            except (ValueError,KeyError,TypeError):
                self.tracking='INVALID'

        def on_gate(self,message):
            try:
                self.gate_state=str(json.loads(message.data)['state'])
                self.gate_received=time.monotonic()
            except (ValueError,KeyError,TypeError):
                self.gate_state='INVALID'

        def on_planner(self,message):
            try:
                text=message.data
                token=int(re.search(r'\bintegration_goal_stamp_ns=(\d+)',text).group(1))
                self.planner_map_stamp=int(re.search(r'\bintegration_map_stamp_ns=(\d+)',text).group(1))
                self.planner_map_dirty=int(re.search(r'\bintegration_map_dirty=([01])',text).group(1))!=0
                self.planner_received=time.monotonic()
                if text.split()[0]=='GOAL_REACHED':
                    self.planner_arrived_token=token
            except (ValueError,AttributeError,IndexError):
                self.planner_map_dirty=True

        def on_markers(self,message):
            if self.station is None or self.station.get('docking_method')=='navigation_only':
                return
            now=time.monotonic()
            camera=self.config['camera']
            previous=self.observation
            self.observation=None
            try:
                data=json.loads(message.data)
                stamp=data['stamp_sec']+data['stamp_nanosec']*1e-9
                if (data['frame']!=camera['optical_frame'] or
                        not -0.05<=self.ros_time()-stamp<=self.dock['observation_max_age_s'] or
                        self.arbiter.mode==Mode.DOCKING and stamp<self.mode_ros_started):
                    raise ValueError('过期/错误坐标系的二维码观测')
                if stamp<=self.last_qr_stamp:
                    self.observation=previous
                    return
                self.last_qr_stamp=stamp
                item=data['models'][self.station_name]
                import numpy as np
                transform=np.asarray(item['camera_from_model'],dtype=float)
                rotation=transform[:3,:3]
                if (transform.shape!=(4,4) or not np.all(np.isfinite(transform)) or
                        not np.allclose(transform[3],[0,0,0,1],atol=1e-6) or
                        not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-3) or
                        abs(float(np.linalg.det(rotation))-1)>1e-3 or
                        not isinstance(item['reprojection_error'],(int,float)) or
                        not 0<=item['reprojection_error']<=self.dock['max_reprojection_error_px']):
                    raise ValueError('二维码模型观测无效')
                if item['aruco_dictionary']!=self.station['qr_model']['aruco_dictionary']:
                    raise ValueError('ArUco字典与当前区域不匹配')
                known={code['marker_id'] for code in self.station['qr_model']['codes']}
                visible=item['visible_codes']
                if (not isinstance(visible,list) or not visible or any(type(v) is not int for v in visible) or
                        len(set(visible))!=len(visible) or not set(visible)<=known):
                    raise ValueError('可见码身份无效')
                if self.station.get('model_token') is not None and item.get('model_token')!=self.station['model_token']:
                    raise ValueError('已知码观测与当前目标配置不匹配')
                if len(visible)<self.station['qr_model'].get('required_visible_codes',1):
                    raise ValueError('当前可见的已知码数量不足')
                error=docking_goal(transform,self.base_from_camera,self.station['qr_model'])
                search=getattr(self,'marker_search',None)
                if search is not None and self.arbiter.mode==Mode.DOCKING:
                    search.acquire()
                self.observation=(error,now,stamp)
                self.marker_missing_since=None
                self.alignment.observe(docking_command(error,self.dock).aligned,now)
            except (ValueError,TypeError,KeyError,IndexError):
                pass
            if self.observation is None and self.marker_missing_since is None:
                self.marker_missing_since=now
            if self.observation is None:
                self.alignment.observe(False,now)

        def docking_observation(self):
            return self.observation

        def docking_velocity(self,now):
            observation=self.docking_observation()
            if (observation is not None and now-observation[1]<=self.dock['observation_max_age_s']
                    and -0.05<=self.ros_time()-observation[2]<=self.dock['observation_max_age_s']):
                command=docking_command(observation[0],self.dock)
                v,w=command.linear,command.angular
            else:
                search=self.marker_search
                v,w=(search.command(now,self.pose[2]) if search is not None and not search.found
                     and self.pose is not None else (0.,0.))
            if not self.ready or now-self.odom_received>0.5 or not self.collision_clear(v,w):
                return 0.,0.
            return v,w

        def on_grid(self,message):
            self.store_collision(message,self.grids)

        def on_obstacles(self,message):
            self.store_collision(message,self.obstacles)

        def store_collision(self,message,pending):
            if message.header.frame_id.lstrip('/')!='map':
                return
            stamp=message.header.stamp.sec*1000000000+message.header.stamp.nanosec
            pending[stamp]=message
            for table in (self.grids,self.obstacles):
                for key in sorted(table)[:-4]:
                    del table[key]
            if stamp<=self.collision_stamp or stamp not in self.grids or stamp not in self.obstacles:
                return
            grid,obstacles=self.grids[stamp],self.obstacles[stamp]
            try:
                if not math.isfinite(obstacles.cell_width) or obstacles.cell_width<0 or abs(obstacles.cell_height-obstacles.cell_width)>1e-6:
                    raise ValueError('invalid collision radius')
                origin=grid.info.origin
                self.costmap=collision_model().GridMap(grid.info.width,grid.info.height,grid.info.resolution,
                    origin.position.x,origin.position.y,grid.data,self.yaw(origin.orientation),False,
                    [(p.x,p.y) for p in obstacles.cells],float(obstacles.cell_width)*0.5,True)
                self.collision_stamp,self.costmap_received=stamp,time.monotonic()
            except (ValueError,TypeError):
                self.costmap=None

        def collision_clear(self,v,w):
            grid,pose=self.costmap,self.pose
            if (grid is None or pose is None or time.monotonic()-self.planner_received>0.8
                    or self.planner_map_dirty or self.planner_map_stamp!=self.collision_stamp):
                return False
            x,y,h=pose
            horizon=self.dock['collision_horizon_s']
            steps=max(1,math.ceil(abs(v)*horizon/(grid.resolution*0.5)),math.ceil(abs(w)*horizon/0.05))
            previous=(x,y)
            for i in range(steps+1):
                t=horizon*i/steps
                if abs(w)<1e-9:
                    point=(x+v*t*math.cos(h),y+v*t*math.sin(h))
                else:
                    point=(x+v/w*(math.sin(h+w*t)-math.sin(h)),y-v/w*(math.cos(h+w*t)-math.cos(h)))
                if not grid.segment_free(previous,point):
                    return False
                previous=point
            return True

        def tick(self):
            now=time.monotonic()
            mode=self.arbiter.mode
            try:
                if self.cell.phase!=CellPhase.UNINITIALIZED and self.fault is None:
                    self.cell.check_health()
                if mode==Mode.COOPERATIVE and not self.still.stationary(now):
                    raise CellError('协同期间车辆不再满足实测停稳条件')
                if mode==Mode.DOCKING:
                    v,w=self.docking_velocity(now)
                    self.arbiter.accept('docking',v,w,now,now)
                v,w=self.arbiter.velocity(now) if self.zero_ack else (0.0,0.0)
                raw=TwistStamped()
                raw.header.frame_id='vehicle'
                raw.header.stamp=self.get_clock().now().to_msg()
                raw.twist.linear.x,raw.twist.angular.z=v,w
                self.raw_pub.publish(raw)
                final=self.final
                active=(mode in (Mode.NAVIGATION,Mode.DOCKING) and self.zero_ack and self.fault is None
                        and now-self.final_received<=0.30 and -0.05<=self.ros_time()-self.final_stamp<=0.30
                        and now-self.gate_received<=1.2 and self.gate_state in ('READY','READY_PREVIEW')
                        and (self.dry_run or self.count_publishers('/wheeled_nav/cmd_vel')==1))
                if not active:
                    final=(0.0,0.0)
                if self.use_bunker:
                    # BUNKER mode: publish standard Twist, no A6 mapping/gains
                    if mode != Mode.MAPPING:
                        self.bunker.send_velocity(final[0], final[1])
                    else:
                        self.bunker.stop()
                    self.tx_frames = self.bunker.tx_frames
                    self.last_raw = (final[0], final[1])
                    self.saturated = False
                else:
                    # STM32 A6 mode: map to raw axes with directional gains
                    a,b=protocol.map_ros_command(final[0],final[1],self.wheel['max_linear_x'],
                        self.wheel['max_angular_z'],self.wheel['raw_drive_max'],self.wheel['raw_turn_max'],
                        self.wheel['drive_sign'],self.wheel['turn_sign'])
                    a,b,self.saturated=protocol.calibrated_mapping(a,b,final[0],final[1],
                        self.wheel['forward_gain'],self.wheel['backward_gain'],self.wheel['left_gain'],
                        self.wheel['right_gain'],self.wheel['raw_drive_limit'],self.wheel['raw_turn_limit'])
                    self.last_raw=(a,b)
                    # Mapping retains the original RC wheel-control behaviour; no A6 output.
                    if mode!=Mode.MAPPING:
                        if self.bus is not None:
                            self.bus.send_velocity(a,b)
                        else:
                            protocol.build_velocity_frame(a,b)
                        self.tx_frames+=1
                self.output_state='MANUAL_MAPPING' if mode==Mode.MAPPING else 'ACTIVE' if active else 'STOP/watchdog'
            except Exception as exc:
                self.fail(exc)

        def publish_status(self):
            if self.use_bunker:
                bridge = self.bunker.status_dict()
                bridge.update({'dry_run': self.dry_run, 'state': self.output_state,
                    'rx_commands': self.rx_commands,
                    'command_age_sec': None if self.final_received == 0 else time.monotonic() - self.final_received})
            else:
                bridge=dict(self.wheel)
                connected=False
                if self.bus is not None:
                    try:
                        self.bus.check_health()
                        connected=True
                    except Exception:
                        pass
                bridge.update({'cmd_vel_topic':'/wheeled_nav/cmd_vel','dry_run':self.dry_run,
                    'connected':connected,'state':self.output_state,
                    'connected_port':self.bus.serial.port if self.bus is not None else '',
                    'tx_frames':self.tx_frames,'raw_vx':self.last_raw[0],'raw_wz':self.last_raw[1],
                    'rx_commands':self.rx_commands,'simulated_frames':self.tx_frames if self.dry_run else 0,
                    'rx_bytes':self.bus.decoder.rx_bytes if self.bus is not None else 0,
                    'command_age_sec':None if self.final_received==0 else time.monotonic()-self.final_received,
                    'linear_x':self.final[0],'angular_z':self.final[1],
                    'saturated':self.saturated})
            self.bridge_pub.publish(String(data=json.dumps(bridge)))
            self.status_pub.publish(String(data=json.dumps({'stage':self.stage,'mode':self.arbiter.mode.value,
                'fault':self.fault,'completed_trips':getattr(getattr(self,'workflow',None),'completed',0),
                'stationary':self.still.stationary(time.monotonic()),'dry_run':self.dry_run,
                'gate':self.gate_state,'tracking':self.tracking,
                'marker_search':None if self.marker_search is None else 'ACQUIRED' if self.marker_search.found else 'SEARCHING'},ensure_ascii=False)))

        def finish_mapping_request(self,request,response):
            response.success=self.mapping_active and self.arbiter.mode==Mode.MAPPING
            if response.success:
                from .config import validate
                errors=validate(self.config)
                if errors:
                    response.success=False
                    response.message='保存/切换前尚有配置缺项：'+'；'.join(errors)
                    return response
            if response.success:
                self.map_finish.set()
            response.message='请停止遥控并保持车辆静止；任务线程将保存地图并切换导航' if response.success else '当前不在可结束的建图阶段'
            return response

        def record_zone(self,name,response):
            if not self.mapping_active or self.arbiter.mode!=Mode.MAPPING or self.pose is None or not self.still.stationary(time.monotonic()):
                response.success=False
                response.message='请在建图阶段将车停稳后记录区域接近点'
                return response
            point=list(self.pose)
            try:
                from .config_files import read_document, write_document
                path=Path(self.config['_path'])
                stored=read_document(path)
                stored['stations'][name]['approach_map_xyyaw']=point
                write_document(path,stored)
                self.config['stations'][name]['approach_map_xyyaw']=point
                response.success=True
                response.message='已记录'+name+'区域车辆中心接近位姿；最终停车仍由二维码精调确认'
            except (OSError,ValueError,KeyError) as exc:
                response.success=False
                response.message='记录失败：'+str(exc)
            return response

        def stop_request(self,request,response):
            self.fail('用户请求停止，机构按载荷状态保持')
            response.success=True
            response.message='任务已锁定；不自动回零、松爪或重新开始'
            return response

        def start_mapping(self):
            self.set_stage('MAPPING_WAIT_INITIAL_STANDSTILL',Mode.HOLD)
            self.processes.start_mapping(self.config['map_path'],self.config)
            self.mapping_active=True
            # Initialize field marker collection if camera extrinsics are available
            self._init_field_marker_collection()
            # Start camera+field detection during mapping (not workpiece vision)
            try:
                self.processes.start_vision(self.config, mapping_phase=True)
            except Exception as exc:
                self.get_logger().warning(
                    '建图期间相机启动失败（场地码采集不可用）：%s', exc)

        def _init_field_marker_collection(self):
            """Set up field marker collector if config allows."""
            camera = self.config.get('camera', {})
            ext = camera.get('base_from_camera_xyzrpy')
            if ext is None:
                self.get_logger().info(
                    '相机外参未设置，建图期间不采集场地码')
                return
            if all(v == 0 for v in ext):
                self.get_logger().warning(
                    '相机外参全零（未标定），建图期间不采集场地码')
                return
            try:
                from .field_marker_map import (
                    MarkerObservationCollector, FieldMarkerMapConfig,
                    MarkerWhitelistEntry, OdometryBuffer,
                )
                # Build whitelist from field_markers config
                field_cfg = self.config.get('_field_markers', {})
                if not field_cfg.get('enabled'):
                    self.get_logger().info('场地码未启用，不采集')
                    return
                dictionary = field_cfg.get('dictionary', 'DICT_5X5_250')
                whitelist = []
                for entry in field_cfg.get('markers', []):
                    if isinstance(entry.get('id'), int):
                        whitelist.append(MarkerWhitelistEntry(
                            aruco_dictionary=dictionary,
                            marker_id=entry['id'],
                            edge_m=entry.get('edge_m', 0.5),
                        ))
                # Get workpiece marker IDs to exclude
                workpiece_ids = set()
                known = self.config.get('_known_markers', {})
                for model in known.get('workpieces', {}).values():
                    if isinstance(model, dict) and isinstance(model.get('codes'), list):
                        for code in model['codes']:
                            if isinstance(code, dict) and isinstance(code.get('marker_id'), int):
                                workpiece_ids.add(code['marker_id'])
                config = FieldMarkerMapConfig(
                    whitelist=whitelist,
                    workpiece_ids=workpiece_ids,
                    T_base_camera_mount_xyzrpy=list(ext),
                )
                self.field_marker_collector = MarkerObservationCollector(config)
                self.field_odom_buffer = OdometryBuffer(max_size=10000)
                self.field_map_session_id = str(uuid.uuid4())[:8]
                self.get_logger().info(
                    '场地码采集器已初始化：白名单 %d 个码，排除工件码 %s',
                    len(whitelist), workpiece_ids)
            except Exception as exc:
                self.get_logger().warning(
                    '场地码采集器初始化失败：%s', exc)
                self.field_marker_collector = None

        def mapping_until_saved(self,check):
            self.set_stage('MANUAL_MAPPING_READY',Mode.MAPPING)
            while not self.map_finish.is_set():
                self.guard(check)
                self.processes.check_health(mapping=True)
                self.stop_event.wait(0.05)
            self.wait_stationary(check)
            import copy
            self.mapping_seed=copy.deepcopy(self.last_sensor_pose)
            self.set_stage('SAVING_MAP',Mode.HOLD)
            from .processes import valid_pcd, mapping_has_save_service
            backend = self.config.get('mapping_backend', 'point_lio')
            if mapping_has_save_service(self.config):
                # Point-LIO: use /save_map service
                if not self.save_client.wait_for_service(timeout_sec=2.0):
                    raise CellError('/save_map服务不可用')
                future=self.save_client.call_async(Trigger.Request())
                while not future.done():
                    self.guard(check)
                    self.processes.check_health(mapping=True)
                    self.stop_event.wait(0.05)
                response=future.result()
                if response is None or not response.success:
                    raise CellError('保存地图失败：'+str(getattr(response,'message','无响应')))
                # Keep LIO alive for the workflow's final stationary/end_navigation
                # check. Stopping it here would wait forever for fresh odometry.
                if not valid_pcd(self.config['map_path']):
                    raise CellError('地图服务未生成有效PCD')
            else:
                # FAST-LIO: PCD is saved on process exit.
                # We need fresh odometry for the stop/standstill check,
                # so we keep the process alive here. The actual PCD save
                # happens when finish_mapping() stops the process.
                self.get_logger().info(
                    'FAST-LIO后端：PCD将在进程退出时保存，当前保持运行以提供里程计')
            self.map_saved=True

        def start_navigation(self):
            self.set_stage('START_NAVIGATION_STACK',Mode.HOLD)
            if not self.map_saved:
                raise CellError('尚未确认保存地图')
            self.processes.finish_mapping(self.config['map_path'], self.config)
            self.mapping_active=False
            # Save field marker map alongside PCD
            self._save_field_marker_map()
            self.ready=False
            self.still.previous=None
            self.still.still_since=None
            # Stop mapping-phase vision before starting full vision
            for p in self.processes.vision:
                self.processes.stop_process(p)
            self.processes.vision.clear()
            # Load field marker map for navigation
            loaded_markers = self._load_field_marker_map()
            self.processes.start_vision(self.config)
            self.navigation_started=True
            self.processes.start_navigation(self.config,self.dry_run)
            # Feed loaded field markers to aruco_initial_pose
            if loaded_markers:
                self._publish_field_anchors(loaded_markers)
            while not self.ready or time.monotonic()-self.odom_received>0.5:
                self.guard(self.cell.check_health)
                self.processes.check_health()
                self.stop_event.wait(0.05)

        def _save_field_marker_map(self):
            """Save collected field markers alongside PCD after mapping."""
            if self.field_marker_collector is None:
                self.get_logger().info('未采集场地码，跳过地标保存')
                return
            try:
                from .field_marker_map import save_field_marker_map
                map_path = Path(self.config['map_path'])
                session_dir = map_path.parent / ('session_' + (self.field_map_session_id or 'default'))
                aggregated = self.field_marker_collector.aggregate()
                aggregated_markers, conflicts = aggregated
                for warning in conflicts:
                    self.get_logger().warning('场地码冲突：%s', warning)
                valid_markers = {k: v for k, v in aggregated_markers.items() if v.valid}
                backend = self.config.get('mapping_backend', 'point_lio')
                sync_stats = self.field_marker_collector.sync_offset_stats
                self.get_logger().info(
                    '场地码聚合完成：%d 有效 / %d 总计，同步偏差均值 %.3fs',
                    len(valid_markers), len(aggregated_markers),
                    sync_stats.get('mean_s', 0))
                if not map_path.is_file():
                    self.get_logger().warning('PCD文件不存在，跳过场地码保存')
                    return
                save_field_marker_map(
                    session_dir, map_path, valid_markers,
                    map_frame='map',
                    mapping_backend=backend,
                )
                self.get_logger().info('场地码地图已保存：%s', session_dir)
            except Exception as exc:
                self.get_logger().error('场地码保存失败（不影响PCD地图）：%s', exc)

        def _load_field_marker_map(self):
            """Load field marker map for navigation, if available."""
            try:
                from .field_marker_map import load_field_marker_map
                map_path = Path(self.config['map_path'])
                parent = map_path.parent
                sessions = sorted(
                    [d for d in parent.iterdir() if d.is_dir() and d.name.startswith('session_')],
                    key=lambda d: d.stat().st_mtime, reverse=True)
                if not sessions:
                    self.get_logger().info('未找到场地码地图会话，跳过加载')
                    return None
                session_dir = sessions[0]
                loaded = load_field_marker_map(session_dir)
                valid_count = loaded.valid_marker_count
                self.get_logger().info(
                    '场地码地图已加载：%s，%d 个有效地标',
                    session_dir.name, valid_count)
                return loaded
            except Exception as exc:
                self.get_logger().warning('场地码地图加载失败：%s', exc)
                return None

        def _publish_field_anchors(self, loaded_markers):
            """Feed loaded field markers to aruco_initial_pose for initial localization."""
            try:
                markers = loaded_markers.markers
                self.get_logger().info(
                    '导航启动：%d 个场地码可用于初始定位', len(markers))
                for mid, marker in markers.items():
                    if marker.valid:
                        pos = marker.position
                        self.get_logger().info(
                            '  场地码 %d: position=[%.3f, %.3f, %.3f]',
                            mid, pos[0], pos[1], pos[2])
            except Exception as exc:
                self.get_logger().warning('场地码锚点发布失败：%s', exc)

        def navigate_and_dock(self,name,check):
            from .known_markers import docking_station
            self.station,self.station_name=docking_station(self.config,name,
                getattr(getattr(self,'workflow',None),'completed',0))
            self.tracking=''
            self.planner_arrived_token=None
            self.set_stage('NAVIGATE_'+name.upper(),Mode.NAVIGATION)
            goal=PointStamped()
            goal.header.frame_id='map'
            goal.header.stamp=self.get_clock().now().to_msg()
            goal.point.x,goal.point.y=self.station['approach_map_xyyaw'][:2]
            token=goal.header.stamp.sec*1000000000+goal.header.stamp.nanosec
            self.goal_pub.publish(goal)
            started=time.monotonic()
            while True:
                self.guard(check)
                self.processes.check_health()
                pose=self.pose
                close=(pose is not None and math.hypot(pose[0]-goal.point.x,pose[1]-goal.point.y)<=0.18)
                arrival=(self.planner_arrived_token==token or
                         self.tracking=='GOAL_REACHED' and self.tracking_goal_stamp==token and
                         self.tracking_received>=started and time.monotonic()-self.tracking_received<=1.2)
                if (arrival and close and
                        self.ready and time.monotonic()-self.odom_received<=0.5):
                    break
                self.stop_event.wait(0.02)
            if self.station.get('docking_method')=='navigation_only':
                self.set_stage('NAV_ARRIVED_STOP_'+name.upper(),Mode.HOLD)
                self.wait_stationary(check)
                self.set_stage('SETTLED_'+name.upper(),Mode.HOLD)
                return
            self.set_stage('STOP_FOR_MARKER_SEARCH_'+name.upper(),Mode.HOLD)
            self.wait_stationary(check)
            self.set_stage('FIND_KNOWN_MARKERS_'+name.upper()+'_'+self.station_name.upper(),Mode.DOCKING)
            while True:
                self.guard(check)
                self.processes.check_health()
                now=time.monotonic()
                observation=self.docking_observation()
                if observation is not None and now-observation[1]<=self.dock['observation_max_age_s']:
                    if (docking_command(observation[0],self.dock).aligned and self.still.stationary(now)
                            and self.alignment.ready(now)
                            and self.ready and now-self.odom_received<=0.5
                            and -0.05<=self.ros_time()-observation[2]<=self.dock['observation_max_age_s']
                            and self.collision_clear(0,0)):
                        break
                if (self.marker_search is not None and self.marker_search.found and self.marker_missing_since is not None
                        and now-self.marker_missing_since>self.dock['observation_timeout_s']):
                    raise CellError('目标ArUco标记持续不可用，保持并等待人工处理')
                self.stop_event.wait(0.02)
            self.set_stage('SETTLED_'+name.upper(),Mode.HOLD)

        def notify_unload_arrival(self):
            self.wait_stationary(self.cell.check_health)
            self.cell.rm.send(self.config['unload_arrival_command'])

        def stop_vehicle(self):
            if self.use_bunker and self.bunker is not None:
                try:
                    self.bunker.stop()
                except Exception as exc:
                    self.get_logger().error('BUNKER停车指令可能未送达：'+str(exc))
            elif self.bus is not None:
                try:
                    self.bus.send_velocity(0,0)
                except Exception as exc:
                    self.get_logger().error('USB停车帧可能未送达：'+str(exc))

        def work(self):
            try:
                self.workflow=AlternatingWorkflow(self.cell,self,trips=trips)
                self.workflow.run()
            except Exception as exc:
                self.fail(exc)

        def close_session(self):
            self.stop_event.set()
            self.stop_vehicle()
            self.cell.abort()
            self.processes.close()
            if self.bunker is not None:
                self.bunker.close()
            if self.worker.is_alive():
                self.worker.join(timeout=2)
            if self.worker.is_alive():
                self.get_logger().warn('停止/空载回位仍在进行，保留设备会话和使能保持')
                return
            # Z1's enabled hold thread is retained. Do not close a loaded cell.
            if self.cell.phase!=CellPhase.READY_LOADED and not self.cell._coordinator._load_may_be_held:
                self.cell.close()

    rclpy.init()
    node=None
    try:
        node=Runtime()
        while rclpy.ok():
            try:
                rclpy.spin_once(node,timeout_sec=0.05)
            except KeyboardInterrupt:
                node.fail('键盘停止；保留使能保持，等待人工处置')
    finally:
        if node is not None:
            node.close_session()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
