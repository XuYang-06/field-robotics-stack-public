"""Rigid ArUco model geometry; OpenCV invocation is mocked, not camera validation."""
import copy
import math
import unittest
import numpy as np
from integration_core.motion import xyzrpy_matrix
from integration_core.qr_model import (choose_pose,docking_goal,
    model_points,select_observations,solve_model,square_points)


def fixture():
    model={'aruco_dictionary':'DICT_4X4_50','required_visible_codes':1,'stop_distance_cm':30,
           'front_reference_xyzrpy':[0,0,0,0,0,0],
           'codes':[
               {'marker_id':3,'edge_m':0.10,'model_from_code_xyzrpy':[0.2,-0.2,0,0,0,0]},
               {'marker_id':17,'edge_m':0.12,'model_from_code_xyzrpy':[-0.2,0.2,0.1,0,0.2,0]},
               {'marker_id':29,'edge_m':0.14,'model_from_code_xyzrpy':[-0.3,0.5,0.2,0.1,0,0]}]}
    dock={'position_tolerance_m':0.01,'yaw_tolerance_rad':0.02,
          'pose_ambiguity_margin_px':0.2,'max_reprojection_error_px':2.0}
    return model,dock


class GeometricCvStub:
    """Exact pose starts plus reprojection, deliberately no OpenCV/LM claim."""
    SOLVEPNP_IPPE_SQUARE=1
    SOLVEPNP_ITERATIVE=2
    def __init__(self,settings,camera_from_model,intrinsics):
        self.settings=settings
        self.transform=camera_from_model
        self.K=intrinsics
        self.rotations=[]
        self.observations=[]
        self.camera_codes=[]
        for code in settings['codes']:
            pose=camera_from_model@xyzrpy_matrix(code['model_from_code_xyzrpy'])
            r=self.Rodrigues(pose[:3,:3])[0]
            pixels=self.projectPoints(square_points(code['edge_m']),r,pose[:3,3],intrinsics,None)[0].reshape(4,2)
            self.observations.append({'aruco_dictionary':settings['aruco_dictionary'],'marker_id':code['marker_id'],'corners':pixels})
            self.camera_codes.append(pose)

    def Rodrigues(self,value):
        value=np.asarray(value)
        if value.shape==(3,3):
            self.rotations.append(value.copy())
            return np.array([[len(self.rotations)-1.0],[0],[0]]),None
        return self.rotations[int(round(float(value.reshape(3)[0])))].copy(),None

    def projectPoints(self,objects,rotation,translation,K,distortion):
        rotation=self.Rodrigues(rotation)[0]
        points=np.asarray(objects)@rotation.T+np.asarray(translation).reshape(3)
        pixels=points[:,:2]/points[:,2,None]
        pixels=pixels@np.asarray(K)[:2,:2].T+np.asarray(K)[:2,2]
        return pixels[:,None,:],None

    def solvePnPGeneric(self,objects,images,K,distortion,flags):
        for observation,pose in zip(self.observations,self.camera_codes):
            if np.allclose(images,observation['corners']):
                r=self.Rodrigues(pose[:3,:3])[0]
                return True,[r],[pose[:3,3].reshape(3,1)]
        return False,[],[]

    def solvePnP(self,objects,images,K,distortion,rotation,translation,use_guess,flags):
        return True,rotation,translation


class TestQrRigidModel(unittest.TestCase):
    def test_one_two_three_unique_codes_supported(self):
        settings,_=fixture()
        observations=[{'aruco_dictionary':settings['aruco_dictionary'],'marker_id':c['marker_id']} for c in settings['codes']]
        for count in (1,2,3):
            self.assertEqual(len(select_observations(observations[:count],settings)),count)
        with self.assertRaises(ValueError):select_observations([],settings)
        with self.assertRaisesRegex(ValueError,'重复'):select_observations(observations+[observations[0]],settings)

    def test_separate_marker_planes_and_full_camera_extrinsic(self):
        settings,_=fixture()
        a,b=model_points(settings['codes'][0]),model_points(settings['codes'][1])
        self.assertAlmostEqual(float(np.ptp(a[:,2])),0)
        self.assertGreater(float(np.ptp(b[:,2])),0)
        base_model=xyzrpy_matrix((2,0.3,0,0,0,0.4))
        base_camera=xyzrpy_matrix((0.3,0,1.2,-2.4,0.2,-1.5))
        camera_model=np.linalg.inv(base_camera)@base_model
        result=docking_goal(camera_model,base_camera,settings)
        self.assertAlmostEqual(result[0],2-0.3*math.cos(0.4))
        self.assertAlmostEqual(result[1],0.3-0.3*math.sin(0.4))
        self.assertAlmostEqual(result[2],0.4)

    def test_s_refers_to_front_reference_not_camera_or_code_plane(self):
        settings,_=fixture()
        settings['front_reference_xyzrpy']=[0.2,0,0,0,0,0]
        result=docking_goal(xyzrpy_matrix((1,0,0,0,0,0)),np.eye(4),settings)
        self.assertAlmostEqual(result[0],0.9)

    def test_wrong_dictionary_is_not_the_same_marker(self):
        settings,_=fixture()
        observations=[{'aruco_dictionary':'DICT_5X5_50','marker_id':c['marker_id']} for c in settings['codes']]
        with self.assertRaisesRegex(ValueError,'不足'):
            select_observations(observations,settings)

    def test_distinct_near_equal_planar_poses_are_rejected(self):
        _,dock=fixture()
        with self.assertRaisesRegex(ValueError,'歧义'):
            choose_pose([(0.2,np.eye(4),(0,0,0)),(0.21,np.eye(4),(0.05,0,0))],dock)
        with self.assertRaisesRegex(ValueError,'歧义'):
            choose_pose([(0.2,np.eye(4),(0,0,0)),(0.21,np.eye(4),(0,0,0.1))],dock)

    def test_same_operational_pose_and_worse_pose_do_not_create_false_ambiguity(self):
        _,dock=fixture()
        candidate=(0.2,np.eye(4),(0,0,0))
        best=choose_pose([candidate,(0.21,np.eye(4),(0.001,0,0.001)),
                          (1,np.eye(4),(0.5,0,0))],dock)
        self.assertIs(best,candidate)

    def test_one_two_three_code_pnp_flow_with_exact_pose_starts(self):
        settings,dock=fixture()
        camera_model=xyzrpy_matrix((0,0,2,math.pi,0,0))
        K=np.array([[600,0,320],[0,600,240],[0,0,1]],dtype=float)
        backend=GeometricCvStub(settings,camera_model,K)
        for count in (1,2,3):
            result=solve_model(backend.observations[:count],settings,K,np.zeros(5),np.eye(4),dock,backend)
            self.assertEqual(len(result['visible_codes']),count)
            self.assertTrue(np.allclose(result['camera_from_model'],camera_model))
            self.assertLess(result['reprojection_error'],1e-6)

    def test_inconsistent_second_code_fails_joint_reprojection(self):
        settings,dock=fixture()
        camera_model=xyzrpy_matrix((0,0,2,math.pi,0,0))
        K=np.array([[600,0,320],[0,600,240],[0,0,1]],dtype=float)
        backend=GeometricCvStub(settings,camera_model,K)
        observations=copy.deepcopy(backend.observations[:2])
        observations[1]['corners']+=20
        with self.assertRaisesRegex(ValueError,'有效'):
            solve_model(observations,settings,K,np.zeros(5),np.eye(4),dock,backend)

    def test_model_can_have_more_than_three_fixed_locations_with_one_visible(self):
        settings,dock=fixture()
        settings['codes'].extend([
            dict(marker_id=4,edge_m=.033,model_from_code_xyzrpy=[.4,.3,.1,0,0,0]),
            dict(marker_id=5,edge_m=.033,model_from_code_xyzrpy=[.1,.4,.2,.1,0,0])])
        camera_model=xyzrpy_matrix((0,0,2,math.pi,0,0))
        intrinsics=np.array([[600,0,320],[0,600,240],[0,0,1]],dtype=float)
        backend=GeometricCvStub(settings,camera_model,intrinsics)
        for observations in ([backend.observations[-1]],backend.observations):
            result=solve_model(observations,settings,intrinsics,np.zeros(5),np.eye(4),dock,backend)
            self.assertEqual(set(result['visible_codes']),{item['marker_id'] for item in observations})
            self.assertTrue(np.allclose(result['camera_from_model'],camera_model))


if __name__=='__main__':
    unittest.main(verbosity=2)
