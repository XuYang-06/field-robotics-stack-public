#!/usr/bin/env python3
"""Explicit synthetic ROS integration check; no CAN/serial or real cmd_vel topic."""
import os
os.environ['ROS_DOMAIN_ID'] = '197'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String
from std_srvs.srv import Trigger
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from integration_core.config_files import write_document
from integration_core.marker_navigation import planar, plane_matrix
from integration_core.motion import xyzrpy_matrix
from integration_core.pose_math import invert_transform, matrix_to_pose
from integration_core.qr_model import square_points


def main():
    directory = Path(tempfile.mkdtemp(prefix='marker_ros_verify_'))
    c = yaml.safe_load((ROOT/'config/marker_navigation.yaml').read_text())
    prefix = '/marker_verify_'+uuid.uuid4().hex[:8]
    c.update(image_topic=prefix+'/image', camera_info_topic=prefix+'/info',
        odom_topic=prefix+'/odom', cmd_vel_topic=prefix+'/command', output_dir=str(directory/'maps'),
        extrinsics_file='extrinsics.yaml')
    base_camera = xyzrpy_matrix([.2, -.1, 1.0, math.pi-.05, .03, 0])
    write_document(directory/'extrinsics.yaml', {'base_from_camera_xyzrpy': [.2, -.1, 1., math.pi-.05, .03, 0.]})
    write_document(directory/'config.yaml', c)
    K = np.array([[700., 0, 640.], [0, 700., 360.], [0, 0, 1.]])
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250)
    markers = {72: xyzrpy_matrix([.1, 0, .05, 0, 0, 0]), 73: xyzrpy_matrix([.5, 0, .05, 0, 0, 0]),
               78: xyzrpy_matrix([-.35, -.1, .05, 0, 0, 0])}
    marker_sizes = {72: .30, 73: .30, 78: .50}
    rclpy.init(args=[])
    node = rclpy.create_node('marker_ros_verification')
    pub_odom = node.create_publisher(Odometry, c['odom_topic'], 10)
    pub_image = node.create_publisher(Image, c['image_topic'], 2)
    pub_info = node.create_publisher(CameraInfo, c['camera_info_topic'], 2)
    bridge = CvBridge()
    command = [0., 0.]
    statuses = []
    last_command_time = [0.]
    def received(msg):
        command[:] = [msg.linear.x, msg.angular.z]
        last_command_time[0] = time.monotonic()
    node.create_subscription(Twist, c['cmd_vel_topic'], received, 10)
    node.create_subscription(String, '/marker_map/status', lambda m: statuses.append(json.loads(m.data)), 10)
    process = None
    log = None

    def publish(pose, image=False, map_odom=None):
        now = node.get_clock().now().to_msg()
        base = plane_matrix(pose)
        odom = base if map_odom is None else invert_transform(map_odom) @ base
        p, q = matrix_to_pose(odom)
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id, msg.child_frame_id = now, c['odom_frame'], c['base_frame']
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = map(float, p)
        msg.pose.pose.orientation.x, msg.pose.pose.orientation.y, msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = map(float, q)
        pub_odom.publish(msg)
        if image:
            canvas = np.full((720, 1280), 255, dtype=np.uint8)
            for mid, world_marker in markers.items():
                T = invert_transform(base_camera) @ invert_transform(base) @ world_marker
                if T[2, 3] <= 0:continue
                corners = cv2.projectPoints(square_points(marker_sizes[mid]), cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], K, np.zeros(5))[0].reshape(4, 2)
                bitmap = cv2.aruco.generateImageMarker(dictionary, mid, 160)
                H = cv2.getPerspectiveTransform(np.float32([[0, 0], [159, 0], [159, 159], [0, 159]]), corners.astype(np.float32))
                canvas = np.minimum(canvas, cv2.warpPerspective(bitmap, H, (1280, 720), borderValue=255))
            info = CameraInfo()
            info.header.stamp, info.header.frame_id = now, c['camera_optical_frame']
            info.width, info.height, info.distortion_model = 1280, 720, 'plumb_bob'
            info.k, info.d = K.ravel().tolist(), [0.]*5
            pub_info.publish(info)
            frame = bridge.cv2_to_imgmsg(canvas, encoding='mono8')
            frame.header = info.header
            pub_image.publish(frame)
        rclpy.spin_once(node, timeout_sec=0)

    def pump(seconds, pose, images=True, map_odom=None):
        end, tick = time.monotonic()+seconds, 0
        while time.monotonic() < end:
            publish(pose, image=images and tick % 5 == 0, map_odom=map_odom)
            time.sleep(.02)
            tick += 1

    def service(name, pose, map_odom=None):
        client = node.create_client(Trigger, name)
        assert client.wait_for_service(timeout_sec=5), name
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic()+5
        while not future.done() and time.monotonic() < deadline:
            publish(pose, map_odom=map_odom)
            rclpy.spin_once(node, timeout_sec=.02)
        assert future.done() and future.result().success, name
        node.destroy_client(client)

    def start(mode, *extra):
        nonlocal process, log
        log = (directory/(mode+'.log')).open('w')
        process = subprocess.Popen([sys.executable, str(ROOT/'run_marker_navigation.py'),
            '--config', str(directory/'config.yaml'), mode, *extra], stdout=log, stderr=subprocess.STDOUT)

    def stop():
        nonlocal process, log
        if process is not None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=10)
            assert process.returncode == 0, 'child failed; see '+str(directory)
            process = None
            log.close()

    try:
        start('collect')
        pump(5, [0, 0, 0])
        assert node.count_publishers(c['cmd_vel_topic']) == 0, 'collector must not publish velocity'
        service('/marker_map/record_start', [0, 0, 0])
        for x in np.linspace(0, 2, 101):
            publish([float(x), 0, 0]);time.sleep(.02)
        service('/marker_map/record_storage', [2, 0, 0])
        stop()
        map_file = next((directory/'maps').glob('*/map.yaml'))
        doc = yaml.safe_load(map_file.read_text())
        assert {72, 73, 78} <= {m['id'] for m in doc['markers'] if m['valid']}, doc
        assert doc['version'] == 2
        np.testing.assert_allclose(doc['goals']['storage']['pose'], [2, 0, 0], atol=1e-5)
        for m in doc['markers']:
            assert m['edge_m'] == marker_sizes[m['id']]
            np.testing.assert_allclose(m['position'], markers[m['id']][:3, 3], atol=.02)
        start('navigate', '--map', str(map_file), '--goal', 'storage')
        map_odom = invert_transform(plane_matrix([3, -2, .5]))
        pump(4, [0, 0, 0], map_odom=map_odom)
        pose = np.zeros(3)
        deadline = time.monotonic()+20
        statuses.clear()
        while time.monotonic() < deadline:
            publish(pose, map_odom=map_odom)  # no camera frames after initialization
            v, w = command
            pose += np.array([v*math.cos(pose[2]), v*math.sin(pose[2]), w])*.02
            time.sleep(.02)
            if statuses and statuses[-1].get('status') == 'ARRIVED':break
        assert statuses and statuses[-1]['status'] == 'ARRIVED', (pose, statuses[-2:])
        assert np.linalg.norm(pose[:2]-[2, 0]) < .25, pose
        assert command == [0., 0.], command
        service('/marker_navigation/go_start', pose, map_odom)
        pump(.8, pose, images=False, map_odom=map_odom)
        assert abs(command[1]) > .1, 'goal switch should turn toward start without camera'
        deadline = time.monotonic()+.7
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.02)  # deliberately stop sending odometry
        assert command == [0., 0.], 'stale odometry must produce zero velocity'
        pump(.3, pose, images=False, map_odom=map_odom)
        assert abs(command[1]) > .1, 'fresh odometry should resume without a permanent lock'
        service('/marker_navigation/stop', pose, map_odom)
        pump(.2, pose, images=False, map_odom=map_odom)
        assert command == [0., 0.]
        stop()
        print('PASS: 80cm region and 50cm corner markers mapped within 2cm; collection has no velocity publisher;')
        print('map/parking saved; relocated startup localized;')
        print('camera-free odometry reached goal; goal switch, odometry timeout/resume and stop work.')
        print('Evidence:', directory)
    finally:
        if process is not None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=10)
        if log is not None:log.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':main()
