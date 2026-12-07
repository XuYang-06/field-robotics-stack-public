"""Offline UVC/V4L2 lifecycle, frame contracts and original visual-feature regression."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'navigation/src/drivers/go2_camera_bridge'


def module(name):
    spec = importlib.util.spec_from_file_location('_test_'+name, PACKAGE/'go2_camera_bridge'/ (name+'.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


capture = module('hikvision_capture')
uvc = module('uvc_capture')


class TestUvcCapture(unittest.TestCase):
    def options(self):
        return dict(device='/dev/v4l/by-id/TEST-CAMERA',width=3,height=2,frame_rate_fps=25.,read_timeout_ms=100)

    def context(self, items):
        output = Mock()
        output.get.side_effect=items
        process = Mock()
        process.is_alive.return_value=False
        ctx = SimpleNamespace(Queue=Mock(return_value=output),Event=Mock(side_effect=[Mock(),Mock()]),
                              Process=Mock(return_value=process))
        return ctx,output,process

    def test_explicit_device_no_auto_scan(self):
        for value in ('',0,'/tmp/not-a-camera'):
            with self.assertRaises(ValueError):
                uvc.validate_options(dict(self.options(),device=value))
        uvc.validate_options(self.options())

    def test_handshake_read_and_cleanup(self):
        frame=dict(kind='frame',image=np.zeros((2,3),np.uint8),encoding='mono8',acquired_monotonic_ns=100)
        ctx,output,process=self.context([dict(kind='ready',reported_fps=25.),frame])
        camera=uvc.UvcCapture(self.options(),context=ctx)
        process.is_alive.return_value=True
        self.assertIs(camera.read(),frame)
        process.is_alive.return_value=False
        camera.close()
        camera.close()
        process.start.assert_called_once()
        output.close.assert_called_once()
        self.assertEqual(ctx.Process.call_args.kwargs['args'][0]['device'],self.options()['device'])

    def test_open_failure_and_timeout_cleanup(self):
        for reply in (dict(kind='error',error='cannot open'),__import__('queue').Empty()):
            ctx,output,process=self.context([reply])
            with self.assertRaises(RuntimeError):
                uvc.UvcCapture(self.options(),context=ctx)
            output.close.assert_called_once()

    def test_blocked_capture_is_terminated_on_close(self):
        ctx,output,process=self.context([dict(kind='ready',reported_fps=25.)])
        camera=uvc.UvcCapture(self.options(),context=ctx)
        process.is_alive.side_effect=[True,False]
        camera.close()
        process.terminate.assert_called_once()
        process.kill.assert_not_called()

    def worker(self, mode='ok'):
        camera=Mock()
        camera.isOpened.return_value=(mode!='open_error')
        camera.set.return_value=(mode!='unsupported')
        camera.get.side_effect=lambda prop: {1:3,2:2,3:25.}[prop]
        camera.read.return_value=(mode!='read_error',np.zeros((2,3,3),np.uint8))
        if mode=='wrong_size':
            camera.get.side_effect=lambda prop: {1:4,2:2,3:25.}[prop]
        cv=SimpleNamespace(VideoCapture=Mock(return_value=camera),CAP_V4L2=200,
                           CAP_PROP_FRAME_WIDTH=1,CAP_PROP_FRAME_HEIGHT=2,CAP_PROP_FPS=3)
        stop=Mock()
        stop.is_set.side_effect=[False,True]
        output=Mock()
        ack=Mock()
        ack.wait.return_value=True
        uvc.capture_worker(self.options(),output,stop,ack,cv)
        return camera,cv,[call.args[0] for call in output.put_nowait.call_args_list]

    def test_worker_uses_v4l2_and_preserves_actual_frame(self):
        camera,cv,messages=self.worker()
        cv.VideoCapture.assert_called_once_with(self.options()['device'],cv.CAP_V4L2)
        self.assertEqual([m['kind'] for m in messages],['ready','frame'])
        self.assertEqual(messages[-1]['encoding'],'bgr8')
        self.assertEqual(messages[-1]['image'].shape,(2,3,3))
        camera.release.assert_called_once()

    def test_worker_open_size_and_read_errors_release_camera(self):
        for mode in ('open_error','wrong_size','read_error','unsupported'):
            camera,cv,messages=self.worker(mode)
            self.assertEqual(messages[-1]['kind'],'error')
            camera.release.assert_called_once()


class TestHikvisionContract(unittest.TestCase):
    def method(self, filename, name, namespace):
        tree = ast.parse((PACKAGE/'go2_camera_bridge'/filename).read_text(encoding='utf-8'))
        node = next(item for cls in tree.body if isinstance(cls,ast.ClassDef)
                    for item in cls.body if isinstance(item,ast.FunctionDef) and item.name==name)
        exec(compile(ast.Module(body=[node],type_ignores=[]),filename,'exec'),namespace)
        return namespace[name]

    def contract(self, calibrated=True):
        return capture.CameraContract(3,2,[100,0,1,0,100,1,0,0,1],[0]*5,calibrated,3,2)

    def test_uncalibrated_stream_has_zero_k_not_go2_or_fov_estimate(self):
        contract = self.contract(False)
        self.assertEqual(contract.matrix, [0.]*9)
        self.assertEqual(contract.distortion, [])

    def test_size_mismatch_and_nonfinite_calibration_are_rejected(self):
        with self.assertRaisesRegex(ValueError, '分辨率'):
            capture.CameraContract(3,2,[100,0,1,0,100,1,0,0,1],[0]*5,True,2,3)
        with self.assertRaisesRegex(ValueError, '内参'):
            capture.CameraContract(3,2,[float('nan')]*9,[0]*5,True,3,2)

    def test_stale_future_repeated_and_wrong_encoding_frames_rejected(self):
        contract = self.contract()
        packet = dict(image=np.zeros((2,3),np.uint8), encoding='mono8', acquired_monotonic_ns=100)
        contract.frame(packet, 1., now_ns=200)
        with self.assertRaisesRegex(ValueError, '重复'):
            contract.frame(packet, 1., now_ns=200)
        for acquired in (201, -1):
            with self.assertRaises(ValueError):
                self.contract().frame(dict(packet, acquired_monotonic_ns=acquired),1.,now_ns=200)
        with self.assertRaises(ValueError):
            self.contract().frame(packet,.01,now_ns=100000000)
        with self.assertRaisesRegex(ValueError, 'Bayer'):
            self.contract().frame(dict(packet,encoding='bayer_rg8'),1.,now_ns=200)

    def test_legacy_camera_entry_has_no_unitree_imports(self):
        source = (PACKAGE/'go2_camera_bridge/go2_camera_bridge.py').read_text(encoding='utf-8')
        self.assertNotIn('unitree_sdk', source)
        self.assertIn('HikvisionCameraBridge',source)

    def test_real_publish_method_keeps_image_info_and_acquisition_time_consistent(self):
        def message():
            return SimpleNamespace(header=SimpleNamespace(frame_id='',stamp=SimpleNamespace(sec=0,nanosec=0)))
        publish = self.method('hikvision_camera_bridge.py','capture_and_publish',
                             dict(Image=message,CameraInfo=message))
        pixels = np.zeros((2,3,3),np.uint8)
        contract = SimpleNamespace(frame=Mock(return_value=(pixels,'bgr8',250000000)),
                                  matrix=[100.,0.,1.,0.,100.,1.,0.,0.,1.],distortion=[0.]*5)
        bridge = SimpleNamespace(provider=SimpleNamespace(read=lambda: {}),contract=contract,max_age=1.,
            frame_id='hikvision_camera_optical_frame',get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=2000000000)),
            image_pub=Mock(),info_pub=Mock(),get_logger=Mock())
        publish(bridge)
        image = bridge.image_pub.publish.call_args.args[0]
        info = bridge.info_pub.publish.call_args.args[0]
        self.assertEqual((image.header.stamp.sec,image.header.stamp.nanosec),(1,750000000))
        self.assertEqual(image.header,info.header)
        self.assertEqual((image.width,image.height,image.step,len(image.data)),(3,2,9,18))
        self.assertEqual(info.k,contract.matrix)
        contract.frame.side_effect=ValueError('stale frame')
        with self.assertRaisesRegex(ValueError,'stale frame'):
            publish(bridge)
        self.assertEqual(bridge.image_pub.publish.call_count,1)

    def test_field_pose_estimation_uses_each_marker_size(self):
        cv = SimpleNamespace(SOLVEPNP_IPPE_SQUARE=7,
            solvePnP=Mock(return_value=(True,np.zeros((3,1)),np.array([[0.],[0.],[1.]]))),
            projectPoints=Mock(return_value=(np.zeros((4,1,2)),None)),
            Rodrigues=lambda _: (np.eye(3),None))
        estimate = self.method('aruco_detector.py','_estimate_pose',
            dict(np=np,cv2=cv,rotation_matrix_to_quaternion=lambda _: (0,0,0,1)))
        detector=SimpleNamespace(camera_matrix=np.eye(3),distortion=np.zeros(5))
        for edge in (.033,.3,.5):
            estimate(detector,np.zeros((4,2)),edge)
            objects=cv.solvePnP.call_args.args[0]
            self.assertAlmostEqual(objects[1,0]-objects[0,0],edge)

    def test_integration_launches_hikvision_and_rolls_back_partial_start(self):
        from integration_core.processes import LaunchProcesses
        config = json.loads((ROOT/'config/integration.json').read_text(encoding='utf-8'))
        config['_path'] = str(ROOT/'config/integration.json')
        self.assertIn('hikvision_aruco.launch.py', config['camera']['driver_command'])
        launches = LaunchProcesses()
        process = Mock()
        with patch.object(launches,'_start',side_effect=[process,RuntimeError('spawn failed')]), \
             patch.object(launches,'stop_process') as stop:
            with self.assertRaises(RuntimeError):
                launches.start_vision(config)
            stop.assert_called_once_with(process)
            self.assertEqual(launches.vision, [])

    def test_uvc_missing_setup_is_reported_before_devices_open(self):
        from integration_core.camera_config import check_uvc
        config = json.loads((ROOT/'config/integration.json').read_text(encoding='utf-8'))
        values = dict(capture_factory='go2_camera_bridge.uvc_capture:open_camera',
            capture_options_json=json.dumps(dict(device='',read_timeout_ms=None,
                width=540,height=720,frame_rate_fps=25)),frame_max_age_s=0.,output_width=540,output_height=720,
            calibration_width=540,calibration_height=720,publish_rate=25.,calibration_confirmed=False,
            image_topic='/hikvision_camera/image_raw',camera_info_topic='/hikvision_camera/camera_info',
            frame_id='hikvision_camera_optical_frame')
        fake_yaml = SimpleNamespace(safe_load=lambda _: {'hikvision_camera_bridge':{'ros__parameters':values}},YAMLError=ValueError)
        with patch.dict(sys.modules,{'yaml':fake_yaml}):
            errors = check_uvc(config)
            for text in ('设备路径','read_timeout_ms','frame_max_age_s','内参'):
                self.assertTrue(any(text in error for error in errors),text)
            values['calibration_confirmed'] = True
            values['camera_matrix'] = [float('nan')]*9
            values['distortion_coefficients'] = [0.]*5
            self.assertTrue(any('K/D数值无效' in error for error in check_uvc(config)))

    def test_preserved_anchor_geometry_and_motion_compensation_regressions(self):
        # Execute the upstream numeric functions without ROS imports, then its existing tests.
        path = PACKAGE/'go2_camera_bridge/aruco_initial_pose.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        body = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        namespace = dict(np=np, math=__import__('math'))
        exec(compile(ast.Module(body=body,type_ignores=[]),str(path),'exec'),namespace)
        tests = PACKAGE/'test/test_aruco_initial_pose.py'
        test_tree = ast.parse(tests.read_text(encoding='utf-8'))
        test_functions = [n for n in test_tree.body if isinstance(n,ast.FunctionDef)]
        exec(compile(ast.Module(body=test_functions,type_ignores=[]),str(tests),'exec'),namespace)
        names = [name for name in namespace if name.startswith('test_')]
        self.assertGreaterEqual(len(names),5)
        for name in names:
            namespace[name]()


if __name__ == '__main__':
    unittest.main(verbosity=2)
