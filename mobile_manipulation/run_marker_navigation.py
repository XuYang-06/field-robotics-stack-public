#!/usr/bin/env python3
"""Remote-control Marker surveying and point-to-point navigation without a PCD map."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import time
import uuid

import numpy as np

from integration_core.aruco_detection import ArucoObservations
from integration_core.config_files import write_document
from integration_core.field_marker_map import OdometryBuffer
from integration_core.marker_navigation import (InitialLocalization, PointFollower, Survey,
    planar, read_config, read_map, solve_marker)
from integration_core.pose_math import matrix_to_pose, pose_to_matrix


def stamp_seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def run(args, config):
    import cv2
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import CameraInfo, Image
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    class MarkerNode(Node):
        def __init__(self):
            super().__init__('marker_map' if args.mode == 'collect' else 'marker_navigation')
            self.bridge = CvBridge()
            self.history = OdometryBuffer(max_size=500)
            self.odom = self.odom_received = self.info = None
            self.odom_stamp = -math.inf
            self.image_stamp = -math.inf
            self.survey = Survey(config)
            self.reason = 'WAITING_FOR_ODOMETRY_AND_CAMERA'
            self.rejections = Counter()
            self.visible_ids = []
            self.motion = None
            self.localizer = self.follower = None
            self.document = None
            self.goal_name = None
            self.fault = None
            self.closed = False
            self.tick_time = time.monotonic()
            self.session = None
            self.raw_log = None
            ids = self.survey.ids
            self.detector = ArucoObservations(cv2, [{'aruco_dictionary': config['dictionary'],
                'codes': [{'marker_id': i} for i in ids]}])
            if args.mode == 'collect':
                self.session = Path(config['output_dir']) / (datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6])
                self.session.mkdir(parents=True, exist_ok=False)
                write_document(self.session/'config.yaml', config)
                self.raw_log = (self.session/'observations.jsonl').open('x', encoding='utf-8')
                for region in config['regions']:
                    self.create_service(Trigger, '/marker_map/record_'+region,
                        lambda request, response, region=region: self.record(region, response))
                self.create_service(Trigger, '/marker_map/save', lambda request, response: self.save_service(response))
                self.create_timer(3.0, self.save)
                self.get_logger().info('自动采集目录: '+str(self.session)+'；采集模式不创建速度发布器')
            else:
                self.document, marker_poses = read_map(args.map, config)
                if args.goal not in self.document['goals']:
                    raise ValueError('该区域尚未记录停车点，请在采集时执行 record '+args.goal)
                self.localizer = InitialLocalization(config, marker_poses)
                self.follower = PointFollower(self.document['goals'][args.goal]['pose'], config['navigation'])
                self.goal_name = args.goal
                self.motion = self.create_publisher(Twist, config['cmd_vel_topic'], 1)
                for region in config['regions']:
                    self.create_service(Trigger, '/marker_navigation/go_'+region,
                        lambda request, response, region=region: self.set_goal(region, response))
                self.create_service(Trigger, '/marker_navigation/stop', lambda request, response: self.set_goal(None, response))
                self.get_logger().info('等待出发区标记定位；目标区域: '+args.goal)
            self.status_pub = self.create_publisher(String, '/marker_map/status', 5)
            self.pose_pub = self.create_publisher(Odometry, '/marker_map/pose', 5)
            self.create_subscription(Odometry, config['odom_topic'], self.on_odom, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, config['camera_info_topic'], self.on_info, qos_profile_sensor_data)
            self.create_subscription(Image, config['image_topic'], self.on_image, qos_profile_sensor_data)
            self.create_timer(0.02, self.tick)  # UGV SDK requires a 50 Hz motion command stream.
            self.create_timer(3.0, self.report)

        def fresh_odom(self):
            return self.odom_received is not None and 0 <= time.monotonic()-self.odom_received <= config['max_odom_age_s']

        def on_odom(self, msg):
            stamp = stamp_seconds(msg.header.stamp)
            if msg.header.frame_id != config['odom_frame'] or msg.child_frame_id != config['base_frame']:
                self.reason = 'ODOM_FRAME_MISMATCH'
                return
            if stamp < self.odom_stamp-0.5:
                self.fault = 'ODOMETRY_TIME_RESET: 请结束本次采集/导航并重新启动'
                return
            if stamp <= self.odom_stamp:
                return
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            position, quaternion = np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])
            if (not np.all(np.isfinite(np.r_[position, quaternion]))
                    or abs(np.linalg.norm(quaternion)-1) > 0.01):
                self.reason = 'INVALID_ODOMETRY'
                return
            transform = pose_to_matrix(position, quaternion)
            if self.odom is not None:
                dt = stamp-self.odom_stamp
                old = planar(self.odom)
                new = planar(transform)
                angle = abs(math.atan2(math.sin(new[2]-old[2]), math.cos(new[2]-old[2])))
                # A restarted odometry origin cannot be mixed into an existing survey.
                if dt < 0.5 and (math.hypot(new[0]-old[0], new[1]-old[1]) > 4*dt+0.5 or angle > 4*dt+0.5):
                    self.fault = 'ODOMETRY_ORIGIN_JUMP: 请重新启动本次采集/导航'
                    return
            self.odom, self.odom_stamp, self.odom_received = transform, stamp, time.monotonic()
            self.history.add(stamp, position, quaternion)

        def on_info(self, msg):
            K, D = np.asarray(msg.k, dtype=float).reshape(3, 3), np.asarray(msg.d, dtype=float)
            if (msg.header.frame_id != config['camera_optical_frame']
                    or msg.distortion_model not in ('plumb_bob', 'rational_polynomial')
                    or D.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(K))
                    or not np.all(np.isfinite(D)) or K[0, 0] <= 0 or K[1, 1] <= 0
                    or not np.allclose(K[2], [0, 0, 1]) or msg.width <= 0 or msg.height <= 0):
                self.info = None
                self.reason = 'INVALID_CAMERA_INFO'
                return
            self.info = K, D, msg.width, msg.height

        def on_image(self, msg):
            if self.fault or (self.localizer is not None and self.localizer.transform is not None):
                return  # After initial localization the camera is not a motion prerequisite.
            stamp = stamp_seconds(msg.header.stamp)+config['image_time_offset_s']
            age = self.get_clock().now().nanoseconds*1e-9-stamp
            if stamp <= self.image_stamp or not -0.05 <= age <= config['max_image_age_s']:
                self.rejections['image_time'] += 1
                return
            self.image_stamp = stamp
            if self.info is None or not self.fresh_odom():
                self.reason = 'WAITING_FOR_ODOMETRY_AND_CAMERA_INFO'
                return
            if msg.header.frame_id != config['camera_optical_frame'] or (msg.width, msg.height) != self.info[2:]:
                self.reason = 'IMAGE_CALIBRATION_MISMATCH'
                return
            translation, quaternion, _ = self.history.query(stamp, config['max_sync_error_s'])
            if translation is None:
                self.rejections['time_sync'] += 1
                return
            odom_base = pose_to_matrix(translation, quaternion)
            try:
                gray = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
                detections = self.detector.detect(gray)
                self.visible_ids = sorted({item['marker_id'] for item in detections})
                duplicates = Counter(item['marker_id'] for item in detections)
                observations = []
                for item in detections:
                    marker_id = item['marker_id']
                    if duplicates[marker_id] != 1:
                        self.rejections['duplicate_id'] += 1
                        continue
                    solution = solve_marker(marker_id, item['corners'], self.info[0], self.info[1], config, cv2)
                    if solution is None:
                        self.rejections['pnp_quality'] += 1
                        continue
                    camera_marker, error = solution
                    observations.append((marker_id, camera_marker))
                    if args.mode == 'collect' and self.survey.add(marker_id, stamp, odom_base, camera_marker):
                        self.raw_log.write(json.dumps(dict(id=marker_id, edge_m=config['marker_edges_m'][marker_id],
                            stamp=stamp, odom_base=odom_base.tolist(),
                            camera_marker=camera_marker.tolist(), reprojection_error_px=error,
                            corners=item['corners'].tolist(), K=self.info[0].tolist(), D=self.info[1].tolist()))+'\n')
                if self.localizer is not None:
                    self.localizer.observe(stamp, odom_base, observations)
                self.reason = 'COLLECTING' if args.mode == 'collect' else 'WAITING_FOR_START_MARKERS'
            except (ValueError, cv2.error) as exc:
                self.reason = 'VISION_ERROR: '+str(exc)

        def save(self):
            if self.session is None:
                return
            document = self.survey.document()
            document['fault'] = self.fault
            write_document(self.session/'map.yaml', document)
            if self.raw_log is not None:
                self.raw_log.flush()

        def record(self, region, response):
            if self.fault or not self.fresh_odom():
                response.success, response.message = False, self.fault or '没有新鲜里程计'
                return response
            self.survey.record_goal(region, self.odom)
            self.save()
            response.success, response.message = True, region+'停车点已记录: '+str(self.survey.goals[region]['pose'])
            self.get_logger().info(response.message)
            return response

        def save_service(self, response):
            self.save()
            response.success, response.message = True, str(self.session/'map.yaml')
            return response

        def set_goal(self, region, response):
            if region is not None and region not in self.document['goals']:
                response.success, response.message = False, '地图没有记录该区域的停车点'
                return response
            self.publish_velocity(0, 0)
            self.follower = None if region is None else PointFollower(self.document['goals'][region]['pose'], config['navigation'])
            self.goal_name = region
            response.success, response.message = True, '已停止' if region is None else '目标已切换为 '+region
            return response

        def publish_velocity(self, v, w):
            if self.motion is not None:
                message = Twist()
                message.linear.x, message.angular.z = float(v), float(w)
                self.motion.publish(message)

        def tick(self):
            now = time.monotonic()
            dt, self.tick_time = now-self.tick_time, now
            if self.localizer is None:
                return
            if self.fault or not self.fresh_odom() or self.localizer.transform is None or self.follower is None:
                self.publish_velocity(0, 0)
                if self.follower is not None:
                    self.follower.stop()
                self.reason = self.fault or ('WAITING_FOR_ODOMETRY' if not self.fresh_odom() else
                    'WAITING_FOR_START_MARKERS' if self.localizer.transform is None else 'IDLE')
                return
            pose = self.localizer.transform @ self.odom
            v, w, self.reason = self.follower.command(planar(pose), dt)
            self.publish_velocity(v, w)
            p, q = matrix_to_pose(pose)
            message = Odometry()
            message.header.stamp = self.get_clock().now().to_msg()
            message.header.frame_id, message.child_frame_id = config['map_frame'], config['base_frame']
            message.pose.pose.position.x, message.pose.pose.position.y, message.pose.pose.position.z = map(float, p)
            message.pose.pose.orientation.x, message.pose.pose.orientation.y, message.pose.pose.orientation.z, message.pose.pose.orientation.w = map(float, q)
            self.pose_pub.publish(message)

        def report(self):
            report = dict(mode=args.mode, status=self.fault or self.reason,
                          last_visible_ids=self.visible_ids, rejections=dict(self.rejections))
            if args.mode == 'collect':
                doc = self.survey.document()
                report.update(valid_ids=[m['id'] for m in doc['markers'] if m['valid']],
                    missing_ids=doc['missing_ids'], goals=list(doc['goals']), map_file=str(self.session/'map.yaml'))
            else:
                report['localized'] = self.localizer.transform is not None
                report['goal'] = self.goal_name
            text = json.dumps(report, ensure_ascii=False)
            message = String()
            message.data = text
            self.status_pub.publish(message)
            self.get_logger().info(text)

        def close(self):
            if self.closed:
                return
            self.closed = True
            if self.motion is not None and rclpy.ok():
                for _ in range(3):
                    self.publish_velocity(0, 0)
                    time.sleep(0.03)
            try:
                self.save()
            finally:
                if self.raw_log is not None:
                    self.raw_log.close()

    # Keep the ROS context alive on Ctrl+C long enough to send explicit stop messages.
    import signal
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    rclpy.init(args=[])
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, interrupted)
    node = None
    try:
        node = MarkerNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def request(service):
    import rclpy
    from std_srvs.srv import Trigger
    rclpy.init(args=[])
    node = rclpy.create_node('record_marker_parking')
    try:
        client = node.create_client(Trigger, service)
        if not client.wait_for_service(timeout_sec=5):
            raise ValueError('未找到服务: '+service+'；请确认采集或导航程序正在运行')
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=5)
        if not future.done() or future.result() is None:
            raise ValueError('服务响应超时')
        response = future.result()
        print(response.message)
        return 0 if response.success else 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).resolve().parent/'config/marker_navigation.yaml'))
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('check', help='离线参数检查，不打开设备')
    modes.add_parser('collect', help='遥控移动，自动采集Marker，绝不发布速度')
    save = modes.add_parser('record', help='在另一个终端记录当前区域停车点')
    save.add_argument('region', choices=('start', 'storage', 'assembly'))
    goal = modes.add_parser('goal', help='保持本次定位，切换目标区域')
    goal.add_argument('region', choices=('start', 'storage', 'assembly'))
    modes.add_parser('stop', help='停止当前目标，保持本次定位')
    nav = modes.add_parser('navigate', help='出发区码初始化后，里程计导航到记录的停车点')
    nav.add_argument('--map', required=True)
    nav.add_argument('--goal', required=True, choices=('start', 'storage', 'assembly'))
    args = parser.parse_args()
    try:
        if args.mode == 'record':
            return request('/marker_map/record_'+args.region)
        if args.mode == 'goal':
            return request('/marker_navigation/go_'+args.region)
        if args.mode == 'stop':
            return request('/marker_navigation/stop')
        config = read_config(args.config)
        if args.mode == 'check':
            print('配置检查通过。运行时仍需对应的CameraInfo、原始图像和底盘/融合里程计。')
        else:
            run(args, config)
        return 0
    except (ValueError, OSError, KeyError, TypeError, ImportError) as exc:
        print('错误: '+str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
