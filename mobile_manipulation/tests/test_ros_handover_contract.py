"""Execute the actual port methods with fakes, without importing rclpy."""
import ast
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from gripper_cell.errors import CellError
from integration_core.motion import Mode, AlignmentDwell, docking_command
from integration_core.qr_model import docking_goal
from integration_core.upstream import ROOT


def port_method(name):
    tree=ast.parse((ROOT/'integration_core/ros_runtime.py').read_text(encoding='utf-8'))
    runtime=next(item for item in ast.walk(tree) if isinstance(item,ast.ClassDef) and item.name=='Runtime')
    method=next(item for item in runtime.body if isinstance(item,ast.FunctionDef) and item.name==name)
    namespace={'time':time,'Mode':Mode,'CellError':CellError,'json':json,
               'docking_goal':docking_goal,'docking_command':docking_command,
               'Trigger':SimpleNamespace(Request=lambda:object()),'__package__':'integration_core'}
    code=ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[]))
    exec(compile(code,'<actual ROS port method>','exec'),namespace)
    return namespace[name]


class TestMappingHandover(unittest.TestCase):
    def test_repeated_camera_timestamp_cannot_refresh_visual_alignment(self):
        dock={'observation_max_age_s':1,'max_reprojection_error_px':2,
              'position_tolerance_m':0.01,'yaw_tolerance_rad':0.02}
        import numpy as np
        transform=np.eye(4)
        transform[0,3]=0.3
        data={'stamp_sec':1,'stamp_nanosec':0,'frame':'TEST_CAMERA','models':{'pickup':{
            'camera_from_model':transform.tolist(),'aruco_dictionary':'DICT_4X4_50','visible_codes':[3],'reprojection_error':0.1}}}
        node=SimpleNamespace(station={'qr_model':{'aruco_dictionary':'DICT_4X4_50','codes':[{'marker_id':3}],
            'stop_distance_cm':30,'front_reference_xyzrpy':[0,0,0,0,0,0]}},station_name='pickup',
            config={'camera':{'optical_frame':'TEST_CAMERA'}},observation=None,last_qr_stamp=0,
            ros_time=lambda:1.05,arbiter=SimpleNamespace(mode=Mode.DOCKING),mode_ros_started=1,
            dock=dock,base_from_camera=np.eye(4),alignment=AlignmentDwell(0.3,1),marker_missing_since=1)
        callback=port_method('on_markers')
        clock=Mock()
        clock.monotonic.return_value=10
        callback.__globals__['time']=clock
        message=SimpleNamespace(data=json.dumps(data))
        callback(node,message)
        self.assertEqual(node.alignment.count,1)
        clock.monotonic.return_value=10.4
        callback(node,message)
        self.assertEqual(node.alignment.count,1)
        self.assertFalse(node.alignment.ready(10.4))
    def test_map_save_keeps_odometry_alive_until_end_navigation_check(self):
        request=threading.Event()
        request.set()
        future=Mock()
        future.done.return_value=True
        future.result.return_value=SimpleNamespace(success=True)
        node=SimpleNamespace(map_finish=request,guard=Mock(),wait_stationary=Mock(),
            set_stage=Mock(),last_sensor_pose='measured mapping pose',mapping_seed=None,
            config={'map_path':'only-a-fake-path'},save_client=Mock(),processes=Mock(),map_saved=False)
        node.save_client.wait_for_service.return_value=True
        node.save_client.call_async.return_value=future
        with patch('integration_core.processes.valid_pcd',return_value=True):
            port_method('mapping_until_saved')(node,lambda:None)
        self.assertTrue(node.map_saved)
        self.assertEqual(node.mapping_seed,'measured mapping pose')
        node.processes.finish_mapping.assert_not_called()

    def test_mapping_failure_during_initial_standstill_is_not_an_infinite_wait(self):
        node=SimpleNamespace(still=Mock(),guard=Mock(),mapping_active=True,navigation_started=False,
                             processes=Mock(),stop_event=threading.Event())
        node.still.stationary.return_value=False
        node.processes.check_health.side_effect=RuntimeError('mapping child exited')
        with self.assertRaisesRegex(RuntimeError,'mapping child exited'):
            port_method('wait_stationary')(node,lambda:None)

    def test_old_mapping_stops_before_any_new_lidar_stack_starts(self):
        order=[]
        node=SimpleNamespace(set_stage=Mock(),map_saved=True,mapping_active=True,config={'map_path':'fake'},
            still=SimpleNamespace(previous=1,still_since=1),ready=False,odom_received=0,
            processes=Mock(),dry_run=True,navigation_started=False,cell=Mock(),
            field_marker_collector=None,field_odom_buffer=None,field_map_session_id=None)
        node._save_field_marker_map = lambda: None
        node._load_field_marker_map = lambda: None
        node._publish_field_anchors = lambda markers: None
        node.processes.finish_mapping.side_effect=lambda *a:order.append('mapping_stopped')
        node.processes.vision = []
        node.processes.start_vision.side_effect=lambda *a,**kw:order.append('vision_started')
        def start(config,dry_run):
            order.append('navigation_started')
            node.ready=True
            node.odom_received=time.monotonic()
        node.processes.start_navigation.side_effect=start
        port_method('start_navigation')(node)
        self.assertEqual(order,['mapping_stopped','vision_started','navigation_started'])
        self.assertFalse(node.mapping_active)
