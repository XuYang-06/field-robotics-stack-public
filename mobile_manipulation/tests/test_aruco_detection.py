"""ArUco configuration and the OpenCV 4.5 fallback; no camera hardware."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from integration_core.aruco_detection import ArucoObservations,dictionary_size


class TestArucoDetection(unittest.TestCase):
    def test_dictionary_requires_explicit_supported_name(self):
        for name in (None,'','auto','DICT_4X5_50','DICT_APRILTAG_36h11'):
            with self.assertRaises(ValueError):
                dictionary_size(name)
        self.assertEqual(dictionary_size('DICT_4X4_50'),50)
        self.assertEqual(dictionary_size('DICT_7X7_1000'),1000)
        self.assertEqual(dictionary_size('DICT_ARUCO_ORIGINAL'),1024)

    def backend(self):
        corners=np.array([[[7,3],[3,3],[3,7],[7,7]]],dtype=float)
        aruco=SimpleNamespace(DICT_4X4_50=0,getPredefinedDictionary=Mock(return_value='dictionary'),
            DetectorParameters_create=Mock(return_value='parameters'),
            detectMarkers=Mock(return_value=([corners],np.array([[3]]),[])))
        return SimpleNamespace(aruco=aruco),corners

    def model(self):
        return {'aruco_dictionary':'DICT_4X4_50','codes':[{'marker_id':i} for i in (3,17,29)]}

    def test_legacy_opencv_api_preserves_decoded_corner_order(self):
        cv,corners=self.backend()
        detector=ArucoObservations(cv,[self.model()])
        result=detector.detect(np.zeros((20,20),dtype=np.uint8))
        self.assertEqual(result[0]['marker_id'],3)
        self.assertEqual(result[0]['aruco_dictionary'],'DICT_4X4_50')
        self.assertTrue(np.array_equal(result[0]['corners'],corners.reshape(4,2)))
        self.assertEqual(cv.aruco.detectMarkers.call_args.kwargs['parameters'],'parameters')

    def test_same_dictionary_is_detected_once_per_frame(self):
        cv,_=self.backend()
        detector=ArucoObservations(cv,[self.model(),self.model()])
        detector.detect(np.zeros((20,20),dtype=np.uint8))
        self.assertEqual(cv.aruco.detectMarkers.call_count,1)

    def test_invalid_or_duplicate_ids_block_detector_start(self):
        cv,_=self.backend()
        for invalid in (None,True,-1,50,3.0):
            model=self.model()
            model['codes'][0]['marker_id']=invalid
            with self.assertRaises(ValueError):
                ArucoObservations(cv,[model])
        model=self.model()
        model['codes'][0]['marker_id']=17
        with self.assertRaisesRegex(ValueError,'互不相同'):
            ArucoObservations(cv,[model])

    def test_missing_contrib_module_is_an_explicit_error(self):
        with self.assertRaisesRegex(RuntimeError,'aruco模块'):
            ArucoObservations(SimpleNamespace(),[self.model()])

    def test_allowed_range_is_enforced_when_starting_detector(self):
        cv,_=self.backend()
        model=self.model()
        model['allowed_marker_id_range']=[0,31]
        model['codes'][0]['marker_id']=0
        ArucoObservations(cv,[model])
        for invalid in (-1,32):
            model['codes'][0]['marker_id']=invalid
            with self.assertRaisesRegex(ValueError,'允许ID范围'):
                ArucoObservations(cv,[model])


if __name__=='__main__':
    unittest.main(verbosity=2)
