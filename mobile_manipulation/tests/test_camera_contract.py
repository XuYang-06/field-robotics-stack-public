"""Run the real CameraInfo validation method without ROS/camera hardware."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np


def info_method():
    path=Path(__file__).resolve().parents[1]/'integration_core/qr_node.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='QrNode')
    method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='info')
    namespace={'np':np,'camera':{'optical_frame':'TEST_CAMERA','image_width':540,'image_height':720}}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(path),'exec'),namespace)
    return namespace['info']


class TestCameraResolutionContract(unittest.TestCase):
    def message(self):
        return SimpleNamespace(width=540,height=720,distortion_model='plumb_bob',
            k=[600,0,270,0,600,360,0,0,1],d=[0,0,0,0,0],
            header=SimpleNamespace(frame_id='TEST_CAMERA'))

    def test_matching_dimensions_accept_calibration(self):
        node=SimpleNamespace()
        info_method()(node,self.message())
        self.assertIsNotNone(node.matrix)
        self.assertEqual(node.calibration_size,(540,720))

    def test_swapped_or_other_dimensions_clear_previous_calibration(self):
        callback=info_method()
        for width,height in ((720,540),(1080,720),(540,1080)):
            with self.subTest(width=width,height=height):
                node=SimpleNamespace()
                callback(node,self.message())
                self.assertIsNotNone(node.matrix)
                message=self.message();message.width=width;message.height=height
                callback(node,message)
                self.assertIsNone(node.matrix)
                self.assertIsNone(node.distortion)


if __name__=='__main__':
    unittest.main(verbosity=2)
