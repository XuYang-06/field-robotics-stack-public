"""Actual OpenCV synthetic ArUco raster/PnP tests; no ROS or camera hardware."""
from pathlib import Path
import sys
import unittest
import math
import numpy as np

temporary=Path(__file__).resolve().parents[1]/'.validation_deps'
if temporary.is_dir():
    sys.path.insert(0,str(temporary))
try:
    import cv2
except ImportError:
    cv2=None

from integration_core.motion import xyzrpy_matrix
from integration_core.qr_model import model_points,solve_model,docking_goal
from integration_core.aruco_detection import ArucoObservations


@unittest.skipIf(cv2 is None,'OpenCV is not installed; mathematical tests still run')
class TestRealOpenCvQr(unittest.TestCase):
    def scene(self):
        settings={'aruco_dictionary':'DICT_4X4_50','required_visible_codes':1,'stop_distance_cm':30,
          'front_reference_xyzrpy':[0,0,0,0,0,0],
          'codes':[
            {'marker_id':3,'edge_m':0.20,'model_from_code_xyzrpy':[0.3,-0.3,0,0.1,0.15,0]},
            {'marker_id':17,'edge_m':0.20,'model_from_code_xyzrpy':[-0.3,0.3,0.1,-0.15,0.4,0]},
            {'marker_id':29,'edge_m':0.20,'model_from_code_xyzrpy':[-0.3,-0.3,0.2,0.2,-0.2,0]}]}
        dock={'position_tolerance_m':0.02,'yaw_tolerance_rad':0.03,
              'pose_ambiguity_margin_px':0.05,'max_reprojection_error_px':2}
        camera_model=xyzrpy_matrix((0,0,2,math.pi,0.25,0.05))
        base_camera=xyzrpy_matrix((1.5,0,0,0,0,0))@np.linalg.inv(camera_model)
        K=np.array([[1100,0,640],[0,1100,480],[0,0,1]],dtype=float)
        return settings,dock,camera_model,base_camera,K

    def observations(self,settings,camera_model,K):
        rotation=cv2.Rodrigues(camera_model[:3,:3])[0]
        return [{'aruco_dictionary':settings['aruco_dictionary'],'marker_id':code['marker_id'],
                 'corners':cv2.projectPoints(model_points(code),rotation,
                  camera_model[:3,3],K,np.zeros(5))[0].reshape(4,2)} for code in settings['codes']]

    def test_real_pnp_one_two_three_separate_planes(self):
        settings,dock,actual,base_camera,K=self.scene()
        observations=self.observations(settings,actual,K)
        for count in (1,2,3):
            with self.subTest(visible_codes=count):
                result=solve_model(observations[:count],settings,K,np.zeros(5),base_camera,dock,cv2)
                self.assertTrue(np.allclose(result['camera_from_model'],actual,atol=1e-4))
                goal=docking_goal(np.array(result['camera_from_model']),base_camera,settings)
                self.assertAlmostEqual(goal[0],1.2,places=4)
                self.assertAlmostEqual(goal[1],0,places=4)
                self.assertAlmostEqual(goal[2],0,places=4)

    def render(self,count):
        settings,dock,actual,base_camera,K=self.scene()
        observations=self.observations(settings,actual,K)
        image=np.full((960,1280),255,dtype=np.uint8)
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for code,observation in zip(settings['codes'][:count],observations[:count]):
            if hasattr(cv2.aruco,'generateImageMarker'):
                qr=cv2.aruco.generateImageMarker(dictionary,code['marker_id'],384)
            else:
                qr=cv2.aruco.drawMarker(dictionary,code['marker_id'],384)
            h,w=qr.shape
            src=np.array([[0,0],[w,0],[w,h],[0,h]],dtype=np.float32)
            matrix=cv2.getPerspectiveTransform(src,observation['corners'].astype(np.float32))
            warped=cv2.warpPerspective(qr,matrix,(image.shape[1],image.shape[0]),
                                       flags=cv2.INTER_NEAREST,borderValue=255)
            image=np.minimum(image,warped)
        return image,settings,dock,base_camera,K

    def test_real_aruco_image_detection_and_pose_for_one_two_three_codes(self):
        for count in (1,2,3):
            with self.subTest(visible_codes=count):
                image,settings,dock,base_camera,K=self.render(count)
                observations=ArucoObservations(cv2,[settings]).detect(image)
                self.assertEqual({o['marker_id'] for o in observations},
                                 {c['marker_id'] for c in settings['codes'][:count]})
                result=solve_model(observations,settings,K,np.zeros(5),base_camera,dock,cv2)
                goal=docking_goal(np.array(result['camera_from_model']),base_camera,settings)
                self.assertLess(math.hypot(goal[0]-1.2,goal[1]),0.02)
                self.assertLess(abs(goal[2]),0.03)

    def test_aruco_rotation_preserves_marker_axes_and_ignores_unknown_ids(self):
        settings,*_=self.scene()
        detector=ArucoObservations(cv2,[settings])
        dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        generate=(cv2.aruco.generateImageMarker if hasattr(cv2.aruco,'generateImageMarker')
                  else cv2.aruco.drawMarker)
        marker=generate(dictionary,3,240)
        for turns in (0,1,2,3):
            image=np.pad(np.rot90(marker,turns),40,constant_values=255)
            observations=detector.detect(image)
            self.assertEqual(len(observations),1)
            self.assertEqual(observations[0]['marker_id'],3)
            original=np.array([[40,40],[279,40],[279,279],[40,279]],dtype=float)
            # rot90 transforms pixel (x,y) to (y,319-x).
            expected=original.copy()
            for _ in range(turns):
                expected=np.column_stack((expected[:,1],319-expected[:,0]))
            self.assertTrue(np.allclose(observations[0]['corners'],expected,atol=2))
        image=np.pad(generate(dictionary,4,240),40,constant_values=255)
        self.assertEqual(detector.detect(image),[])

    def test_preconfigured_first_ids_select_fresh_pose_among_both_workpieces(self):
        from integration_core.known_markers import docking_station
        settings,dock,initial,base_camera,K=self.scene()
        for code in settings['codes']:
            code['edge_m']=.033
            code['white_margin_m']=.006
        settings.update(geometry_confirmed=True,allowed_marker_id_range=[0,31])
        original=solve_model(self.observations(settings,initial,K),settings,K,np.zeros(5),base_camera,dock,cv2)
        station,_=docking_station(dict(stations=dict(dropoff=dict(
            docking_method='navigation_then_known_first')),_known_markers=dict(workpieces=dict(first=settings))),'dropoff',1)
        # The current image has a different camera-to-truss pose and also sees
        # the carried second truss. Its IDs must not enter the first pose solve.
        current=initial.copy();current[0,3]+=.15
        first_now=self.observations(settings,current,K)
        other=[dict(item,marker_id=value) for item,value in zip(original['source_markers'],(1,2,4))]
        fresh=solve_model(other+first_now,station['qr_model'],K,np.zeros(5),base_camera,dock,cv2)
        self.assertEqual(set(fresh['visible_codes']),{3,17,29})
        self.assertTrue(np.allclose(fresh['camera_from_model'],current,atol=1e-4))
        self.assertFalse(np.allclose(fresh['camera_from_model'],initial,atol=1e-4))
        self.assertTrue(np.allclose(docking_goal(np.array(fresh['camera_from_model']),base_camera,settings),
                                    docking_goal(current,base_camera,settings),atol=1e-4))
        with self.assertRaises(ValueError):
            solve_model(other,station['qr_model'],K,np.zeros(5),base_camera,dock,cv2)


if __name__=='__main__':
    unittest.main(verbosity=2)
