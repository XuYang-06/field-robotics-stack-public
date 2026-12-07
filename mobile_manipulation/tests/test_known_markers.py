import copy
import json
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from integration_core.known_markers import docking_station,model_errors,model_token,FixedMarkerRegistry
from integration_core.marker_search import MarkerSearch,search_errors
from integration_core.motion import docking_command,AlignmentDwell,Mode
from integration_core.config import read,validate
from integration_core.upstream import ROOT
from tests.test_ros_handover_contract import port_method


def model(ids):
    return dict(geometry_confirmed=True,aruco_dictionary='DICT_4X4_50',
        allowed_marker_id_range=[0,31],required_visible_codes=1,stop_distance_cm=30,
        front_reference_xyzrpy=[0,0,0,0,0,0],codes=[dict(marker_id=i,edge_m=.033,
            white_margin_m=.006,model_from_code_xyzrpy=[j*.05,0,0,0,0,0]) for j,i in enumerate(ids)])


class TestFixedMarkerMap(unittest.TestCase):
    def config(self):
        return dict(stations=dict(pickup=dict(docking_method='fixed_marker_model'),
            dropoff=dict(docking_method='navigation_then_known_first')),
            _known_markers=dict(workpieces=dict(first=model([1,2,3]),second=model([4,5,6]))))

    def test_every_pickup_uses_its_known_group_and_second_dropoff_uses_first(self):
        config=self.config()
        first,key=docking_station(config,'pickup',0)
        self.assertEqual(key,'first');self.assertEqual(first['qr_model']['codes'][0]['marker_id'],1)
        second,key=docking_station(config,'pickup',1)
        self.assertEqual(key,'second');self.assertEqual(second['qr_model']['codes'][0]['marker_id'],4)
        unloaded,key=docking_station(config,'dropoff',0)
        self.assertEqual(unloaded['docking_method'],'navigation_only')
        stacked,key=docking_station(config,'dropoff',1)
        self.assertEqual(key,'first');self.assertEqual(stacked['model_token'],first['model_token'])
        self.assertNotIn('qr_model',config['stations']['pickup'])

    def test_missing_reference_cannot_fall_back_to_navigation(self):
        config=self.config();config['_known_markers']['workpieces']['first']['codes'][0]['marker_id']=None
        with self.assertRaisesRegex(ValueError,'固定ArUco ID'):
            docking_station(config,'dropoff',1)

    def test_one_or_more_distinct_fixed_ids_are_accepted_without_corner_constraint(self):
        for ids in ([0],[0,31],[0,15,31],[0,1,2,3,4]):
            self.assertEqual(model_errors(model(ids),'first'),[])
        for ids in ([1,1,2],[None,2,3],[True,2,3],[32,2,3]):
            self.assertTrue(model_errors(model(ids),'first'))
        invalid=model([1,2,3]);invalid['codes'][0]['model_from_code_xyzrpy']=None
        self.assertTrue(model_errors(invalid,'first'))
        invalid=model([])
        self.assertTrue(model_errors(invalid,'first'))

    def test_pending_project_has_fixed_mapping_placeholders_and_no_corner_constraint(self):
        config=read(ROOT/'config/integration.json')
        self.assertNotIn('workpiece_marker_template_path',config)
        for group in config['_known_markers']['workpieces'].values():
            self.assertGreaterEqual(len(group['codes']),1)
            self.assertNotIn('corner_name',group)
            self.assertTrue(all(code['marker_id'] is None for code in group['codes']))
        self.assertTrue(any('marker_search' in error for error in validate(config)))

    def test_single_id_resolves_truss_and_exact_installation_pose(self):
        groups=dict(first=model([0,17]),second=model([8]))
        groups['first']['codes'][1]['position_name']='TEST_POSITION'
        registry=FixedMarkerRegistry(groups)
        known=registry.lookup(17)
        self.assertEqual(known['workpiece'],'first')
        self.assertEqual(known['position_name'],'TEST_POSITION')
        self.assertEqual(known['model_from_code_xyzrpy'],groups['first']['codes'][1]['model_from_code_xyzrpy'])
        known['model_from_code_xyzrpy'][0]=99
        self.assertNotEqual(registry.lookup(17)['model_from_code_xyzrpy'][0],99)
        self.assertEqual(registry.lookup(8)['workpiece'],'second')
        self.assertEqual(registry.lookup(0)['workpiece'],'first')
        for unknown in (None,True,31):self.assertIsNone(registry.lookup(unknown))
        self.assertIsNone(registry.lookup(17,'DICT_5X5_250'))

    def test_duplicate_fixed_id_cannot_claim_two_installation_positions(self):
        with self.assertRaisesRegex(ValueError,'固定ID重复'):
            FixedMarkerRegistry(dict(first=model([1,1])))
        with self.assertRaisesRegex(ValueError,'固定ID重复'):
            FixedMarkerRegistry(dict(first=model([1]),second=model([1])))
        with self.assertRaisesRegex(ValueError,'位置/朝向待填'):
            invalid=model([1]);invalid['codes'][0]['model_from_code_xyzrpy']=None
            FixedMarkerRegistry(dict(first=invalid))

    def test_one_registered_marker_can_solve_the_whole_truss_pose(self):
        from tests.test_qr_model import GeometricCvStub
        from integration_core.motion import xyzrpy_matrix
        from integration_core.qr_model import solve_model
        settings=model([17])
        settings['codes'][0]['model_from_code_xyzrpy']=[.2,-.1,.05,0,0,0]
        registry=FixedMarkerRegistry(dict(first=settings))
        self.assertEqual(registry.lookup(17)['model_from_code_xyzrpy'],[.2,-.1,.05,0,0,0])
        actual=xyzrpy_matrix((0,0,2,math.pi,0,0))
        intrinsics=np.array([[600,0,320],[0,600,240],[0,0,1]],dtype=float)
        backend=GeometricCvStub(settings,actual,intrinsics)
        dock=dict(position_tolerance_m=.01,yaw_tolerance_rad=.02,pose_ambiguity_margin_px=.2,max_reprojection_error_px=2)
        result=solve_model(backend.observations,settings,intrinsics,np.zeros(5),np.eye(4),dock,backend)
        self.assertEqual(result['visible_codes'],[17])
        self.assertTrue(np.allclose(result['camera_from_model'],actual))

    def test_actual_callback_only_accepts_current_target_group_and_config_token(self):
        selected,key=docking_station(self.config(),'dropoff',1)
        settings=dict(observation_max_age_s=.25,max_reprojection_error_px=2.,position_tolerance_m=.01,
            yaw_tolerance_rad=.01,max_yaw_rate_rad_s=.1,final_yaw_gain=1.,max_speed_m_s=.1,
            position_gain=1.,heading_gain=1.,allow_reverse=True)
        search=MarkerSearch(dict(yaw_rate_rad_s=.1,timeout_s=5,max_rotation_rad=math.pi),0)
        node=SimpleNamespace(station=selected,station_name=key,config=dict(camera=dict(optical_frame='TEST')),
            observation=None,last_qr_stamp=0.,dock=settings,ros_time=lambda:1.01,arbiter=SimpleNamespace(mode=Mode.DOCKING),
            mode_ros_started=1.,base_from_camera=np.eye(4),alignment=AlignmentDwell(.2,.25),
            marker_missing_since=0.,marker_search=search)
        transform=np.eye(4);transform[0,3]=1.
        item=dict(camera_from_model=transform.tolist(),aruco_dictionary='DICT_4X4_50',visible_codes=[4],
            reprojection_error=.1,model_token=selected['model_token'])
        def send(n):
            data=dict(stamp_sec=1,stamp_nanosec=n,frame='TEST',models={key:item})
            port_method('on_markers')(node,SimpleNamespace(data=json.dumps(data)))
        send(0);self.assertIsNone(node.observation);self.assertFalse(search.found)
        item['visible_codes']=[1];item['model_token']='wrong config'
        send(1000000);self.assertIsNone(node.observation);self.assertFalse(search.found)
        item['model_token']=selected['model_token']
        send(2000000);self.assertIsNotNone(node.observation);self.assertTrue(search.found)
        send(2000000);self.assertIsNotNone(node.observation)
        item['visible_codes']=[4]
        send(3000000);self.assertIsNone(node.observation)
        self.assertEqual(search.command(2,0),(0.,0.))  # No blind re-spin after acquisition.


class TestMarkerSearch(unittest.TestCase):
    def settings(self):return dict(yaw_rate_rad_s=.1,timeout_s=5,max_rotation_rad=1.)

    def test_search_has_no_translation_and_stops_after_valid_acquisition(self):
        search=MarkerSearch(self.settings(),0)
        self.assertEqual(search.command(.1,0),(0.,.1))
        search.acquire();self.assertEqual(search.command(.2,.01),(0.,0.))

    def test_clockwise_direction_requires_an_explicit_negative_rate(self):
        settings=self.settings();settings['yaw_rate_rad_s']=-.1
        self.assertEqual(MarkerSearch(settings,0).command(.1,0),(0.,-.1))

    def test_timeout_and_measured_rotation_are_bounded_and_handle_wrap(self):
        with self.assertRaisesRegex(ValueError,'超时'):MarkerSearch(self.settings(),0).command(5,0)
        search=MarkerSearch(self.settings(),0);search.command(.1,3.)
        search.command(.2,-3.)
        self.assertAlmostEqual(search.rotation,2*math.pi-6.)
        with self.assertRaisesRegex(ValueError,'转角上限'):search.command(.3,-2.)

    def test_pending_search_values_cannot_generate_motion(self):
        for key in self.settings():
            settings=self.settings();settings[key]=None
            self.assertTrue(search_errors(settings))
            with self.assertRaises(ValueError):MarkerSearch(settings,0)

    def test_docking_can_reverse_without_turning_away_from_target(self):
        settings=dict(position_tolerance_m=.01,yaw_tolerance_rad=.01,max_yaw_rate_rad_s=.1,
            final_yaw_gain=1.,max_speed_m_s=.1,position_gain=1.,heading_gain=1.,allow_reverse=True)
        command=docking_command((-.2,0,0),settings)
        self.assertLess(command.linear,0);self.assertAlmostEqual(command.angular,0)
        self.assertGreater(docking_command((.2,0,0),settings).linear,0)
        self.assertTrue(docking_command((0,0,0),settings).aligned)

    def test_actual_runtime_search_passes_collision_and_fresh_odometry_gates(self):
        node=SimpleNamespace(docking_observation=lambda:None,dock=dict(observation_max_age_s=.25),
            ros_time=lambda:.1,marker_search=MarkerSearch(self.settings(),0),pose=(0,0,0),
            ready=True,odom_received=.1,collision_clear=Mock(return_value=True))
        velocity=port_method('docking_velocity')
        self.assertEqual(velocity(node,.1),(0.,.1))
        node.collision_clear.assert_called_with(0.,.1)
        node.collision_clear.return_value=False
        self.assertEqual(velocity(node,.2),(0.,0.))
        node.collision_clear.return_value=True;node.odom_received=-1
        self.assertEqual(velocity(node,.3),(0.,0.))
        node.odom_received=.4;node.marker_search.acquire()
        self.assertEqual(velocity(node,.4),(0.,0.))
