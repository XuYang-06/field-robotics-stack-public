"""Integration regressions without ROS, cameras, USB, motor power or Z1."""
import copy
import json
import math
from pathlib import Path
import struct
import threading
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np

from gripper_cell.config import CellConfig
from gripper_cell.errors import CellError
from gripper_cell.interfaces import RmCommand, RmSignal
from gripper_cell.rm_board import RmBoardLink, build_frame
from gripper_cell.serial_link import SerialLink
from integration_core.config import read, validate
from integration_core.motion import Mode, MotionArbiter, Standstill, AlignmentDwell, docking_command, xyzrpy_matrix
from integration_core.usb import DualFrameDecoder, SharedUsb, resolve_port
from integration_core.upstream import ROOT, wheel_protocol
from integration_core.envelope import planning_radius


class TestMixedProtocols(unittest.TestCase):
    def test_usb_auto_discovery_selects_only_the_original_vid_pid(self):
        from types import SimpleNamespace
        ports=[SimpleNamespace(vid=0x0483,pid=0x5740,device='/dev/TEST_ACM'),
               SimpleNamespace(vid=1,pid=2,device='/dev/OTHER')]
        self.assertEqual(resolve_port('auto',ports),'/dev/TEST_ACM')

    def test_missing_or_multiple_matching_ports_require_explicit_selection(self):
        from types import SimpleNamespace
        with self.assertRaises(CellError):resolve_port('auto',[])
        ports=[SimpleNamespace(vid=0x0483,pid=0x5740,device=name) for name in ('/dev/A','/dev/B')]
        with self.assertRaises(CellError):resolve_port('auto',ports)

    def test_explicit_usb_port_does_not_probe_or_guess(self):
        self.assertEqual(resolve_port('/dev/CONFIRMED',[]),'/dev/CONFIRMED')
    def test_linux_port_requests_exclusive_ownership(self):
        import sys
        from types import SimpleNamespace
        serial=Mock()
        with patch.dict(sys.modules,{'serial':serial}), \
                patch('gripper_cell.serial_link.os',SimpleNamespace(name='posix')), \
                patch('gripper_cell.serial_link.threading.Thread'):
            link=SerialLink('offline')
            link.open()
            self.assertTrue(serial.Serial.call_args.kwargs['exclusive'])
            link.close()

    def test_known_original_wheel_packets(self):
        wheel_protocol().protocol_self_test()

    def test_both_protocols_at_every_split_boundary(self):
        wheel=wheel_protocol().build_velocity_frame(0.1,-0.2)
        rm=build_frame(RmSignal.LIFT_POS,struct.pack('<i',248000))
        stream=wheel+rm+wheel
        for split in range(1,len(stream)):
            result=[]
            decoder=DualFrameDecoder(lambda kind,frame:result.append((kind,frame)))
            decoder.feed(stream[:split])
            decoder.feed(stream[split:])
            self.assertEqual(result,[('wheel',wheel),('rm',rm),('wheel',wheel)])

    def test_noise_bad_crc_and_split_header_resynchronize(self):
        frame=build_frame(RmSignal.GRIPPER_CLOSED)
        bad=bytearray(wheel_protocol().build_velocity_frame(0,0))
        bad[-1]^=1
        result=[]
        decoder=DualFrameDecoder(lambda kind,packet:result.append(packet))
        decoder.feed(b'noise'+bad+frame[:1])
        decoder.feed(frame[1:])
        self.assertEqual(result,[frame])
        self.assertGreaterEqual(decoder.crc_failures,1)

    def test_embedded_aa55_in_a6_payload_does_not_generate_rm_event(self):
        wheel=bytearray(wheel_protocol().build_velocity_frame(0,0))
        wheel[4:10]=build_frame(RmSignal.GRIPPER_CLOSED)
        wheel[-2:]=wheel_protocol().crc16_mcrf4xx(wheel[:-2]).to_bytes(2,'little')
        events=[]
        DualFrameDecoder(lambda kind,frame:events.append(kind)).feed(wheel)
        self.assertEqual(events,['wheel'])

    def test_rm_reports_are_not_drained_by_wheel_output(self):
        serial=SerialLink('offline')
        serial._serial=Mock()
        serial._serial.write.side_effect=len
        shared=SharedUsb(serial)
        cfg=CellConfig().rm
        cfg.heartbeat_s=0
        rm=RmBoardLink(shared.rm_channel,cfg)
        rm.start()
        self.addCleanup(rm.stop)
        shared.decoder.feed(wheel_protocol().build_velocity_frame(0,0)+build_frame(RmSignal.GRIPPER_CLOSED))
        shared.send_velocity(0,0)
        self.assertTrue(rm.wait_for(RmSignal.GRIPPER_CLOSED,0))
        serial._serial.read.assert_not_called()

    def test_shared_whole_frame_writes_reuse_serial_lock(self):
        serial=SerialLink('offline')
        serial._serial=Mock()
        active,peak=0,0
        lock=threading.Lock()
        def write(data):
            nonlocal active,peak
            with lock:
                active+=1
                peak=max(peak,active)
            time.sleep(0.002)
            with lock:
                active-=1
            self.assertIn(len(data),(6,32))
            return len(data)
        serial._serial.write.side_effect=write
        bus=SharedUsb(serial)
        threads=[threading.Thread(target=(lambda:bus.send_velocity(0,0))) for _ in range(4)]
        threads += [threading.Thread(target=(lambda:bus.rm_channel.write(build_frame(RmCommand.GRIPPER_CLOSE)))) for _ in range(4)]
        for t in threads:t.start()
        for t in threads:t.join(1)
        self.assertEqual(peak,1)
        self.assertEqual(serial._serial.write.call_count,8)


class TestModeOwnership(unittest.TestCase):
    def test_waiting_after_one_or_two_brief_frames_does_not_complete_visual_dwell(self):
        latch=AlignmentDwell(0.3,1.0)
        latch.observe(True,1)
        self.assertFalse(latch.ready(1.4))
        latch.observe(True,1.01)
        self.assertFalse(latch.ready(1.4))
        latch.observe(True,1.31)
        self.assertTrue(latch.ready(1.31))
    def test_one_good_visual_frame_cannot_start_a_cooperative_action(self):
        latch=AlignmentDwell(0.3,0.15)
        latch.observe(True,1)
        self.assertFalse(latch.ready(1.3))
        for stamp in (2,2.1,2.2,2.31):latch.observe(True,stamp)
        self.assertTrue(latch.ready(2.31))
        latch.observe(False,2.32)
        self.assertFalse(latch.ready(2.32))
    def test_cooperation_and_mapping_ignore_navigation_motion(self):
        arbiter=MotionArbiter()
        for mode in (Mode.COOPERATIVE,Mode.MAPPING,Mode.HOLD,Mode.FAULT):
            arbiter.set_mode(mode,1)
            self.assertFalse(arbiter.accept('navigation',1,0,2,2))
            self.assertEqual(arbiter.velocity(2),(0,0))

    def test_switch_drops_old_commands_and_old_timestamps(self):
        a=MotionArbiter()
        a.set_mode(Mode.NAVIGATION,1)
        self.assertTrue(a.accept('navigation',0.2,0,1.1,1.1))
        self.assertEqual(a.velocity(1.2),(0.2,0))
        a.set_mode(Mode.DOCKING,2)
        self.assertEqual(a.velocity(2),(0,0))
        self.assertFalse(a.accept('navigation',0.2,0,2.1,2.1))
        self.assertFalse(a.accept('docking',0.1,0,2.1,1.9))
        self.assertTrue(a.accept('docking',0.1,0,2.1,2.1))
        self.assertEqual(a.velocity(2.2),(0.1,0))
        self.assertEqual(a.velocity(3),(0,0))

    def test_zero_command_alone_is_not_observed_standstill(self):
        still=Standstill(0.01,0.01,0.2,0.5)
        self.assertFalse(still.stationary(1))
        still.observe((0,0,0),1,1)
        self.assertFalse(still.stationary(1.3))
        still.observe((0,0,0),1.1,1.1)
        still.observe((0,0,0),1.2,1.2)
        still.observe((0,0,0),1.4,1.4)
        self.assertTrue(still.stationary(1.4))
        self.assertFalse(still.stationary(2))

    def test_old_or_moving_odometry_cannot_refresh_standstill(self):
        still=Standstill(0.01,0.01,0.2,0.5)
        for stamp in (1,1.1,1.4):still.observe((0,0,0),stamp,stamp)
        self.assertTrue(still.stationary(1.4))
        still.observe((1,0,0),1.5,1.5)
        self.assertFalse(still.stationary(1.5))
        still.observe((1,0,0),1.4,1.6)
        self.assertFalse(still.stationary(1.6))


class TestDockControl(unittest.TestCase):
    def test_docking_uses_final_orientation_and_never_lateral_velocity(self):
        settings=dict(position_tolerance_m=0.01,yaw_tolerance_rad=0.02,max_speed_m_s=0.1,
                      max_yaw_rate_rad_s=0.2,position_gain=1,heading_gain=1,final_yaw_gain=1)
        result=docking_command((0,0,0.1),settings)
        self.assertEqual(result.linear,0)
        self.assertGreater(result.angular,0)
        self.assertFalse(result.aligned)
        self.assertTrue(docking_command((0.001,0,0.001),settings).aligned)
        self.assertEqual(docking_command((-1,0,0),settings).linear,0)


class TestIntegrationConfig(unittest.TestCase):
    def test_pending_physical_values_are_not_fabricated(self):
        config=read(ROOT/'config/integration.json')
        errors=validate(config,require_hardware=True)
        self.assertTrue(errors)
        self.assertEqual(config['unload_arrival_command'], 0x24)
        self.assertIsNone(config['camera']['base_from_camera_xyzrpy'])
        model=config['_known_markers']['workpieces']['first']
        self.assertIsNone(model['stop_distance_cm'])
        self.assertEqual(model['aruco_dictionary'],'DICT_4X4_50')
        self.assertNotIn('qr_model',config['stations']['dropoff'])
        self.assertEqual(config['stations']['dropoff']['placement']['max_layers'],2)
        self.assertEqual(model['allowed_marker_id_range'],[0,31])
        for model in config['_known_markers']['workpieces'].values():
            self.assertTrue(all(code['marker_id'] is None for code in model['codes']))
            self.assertTrue(all('text' not in code for code in model['codes']))
            self.assertTrue(all(code['edge_m']==0.033 for code in model['codes']))
            self.assertTrue(all(code['white_margin_m']==0.006 for code in model['codes']))
        self.assertIn('现场集成参数尚未确认',errors)

    def test_dropoff_has_no_upper_lower_alignment_requirement(self):
        config=read(ROOT/'config/integration.json')
        self.assertEqual(config['stations']['dropoff']['docking_method'],'navigation_then_known_first')
        self.assertNotIn('alignment',config['stations']['dropoff']['placement'])
        self.assertFalse(any('对齐' in error or 'pending_two_layer' in error for error in validate(config)))
        config['stations']['dropoff']['placement']['alignment']={}
        self.assertTrue(any('旧四角三维对齐' in error for error in validate(config)))

    def test_aruco_dictionary_and_ids_must_be_explicit_valid_and_unique(self):
        config=read(ROOT/'config/integration.json')
        model=config['_known_markers']['workpieces']['first']
        model['aruco_dictionary']='DICT_4X4_50'
        model['codes']=[dict(model['codes'][0],marker_id=i) for i in (3,17,29)]
        self.assertFalse(any('first.' in e and ('ArUco ID' in e or 'ArUco字典' in e) for e in validate(config)))
        model['codes'][0]['marker_id']=50
        self.assertTrue(any('first.codes[0].固定ArUco ID' in e for e in validate(config)))
        model['codes'][0]['marker_id']=True
        self.assertTrue(any('first.codes[0].固定ArUco ID' in e for e in validate(config)))
        model['codes'][0]['marker_id']=17
        self.assertTrue(any('ID必须互不相同' in e for e in validate(config)))
        model['aruco_dictionary']='DICT_4X5_50'
        self.assertTrue(any('first.ArUco字典' in e for e in validate(config)))

    def test_planned_pickup_id_range_rejects_other_dictionary_valid_ids(self):
        config=read(ROOT/'config/integration.json')
        model=config['_known_markers']['workpieces']['first']
        for code,marker_id in zip(model['codes'],(0,2,31)):
            code['marker_id']=marker_id
        self.assertFalse(any('first.' in e and 'ArUco ID' in e for e in validate(config)))
        for invalid in (-1,32,49):
            model['codes'][0]['marker_id']=invalid
            self.assertTrue(any('first.codes[0].固定ArUco ID' in e for e in validate(config)))
        model['allowed_marker_id_range']=[1,50]
        self.assertTrue(any('允许ID范围必须为' in e for e in validate(config)))

    def test_existing_gripper_opcode_cannot_be_used_for_arrival(self):
        config=read(ROOT/'config/integration.json')
        config['unload_arrival_command']=int(RmCommand.GRIPPER_CLOSE)
        self.assertTrue(any('协议码冲突' in e for e in validate(config)))

    def test_malformed_section_rejected_as_config_error(self):
        config=read(ROOT/'config/integration.json')
        config['camera']=None
        self.assertTrue(any('camera' in e for e in validate(config)))



class TestLoadedEnvelope(unittest.TestCase):
    def test_unknown_loaded_dimensions_block_profile(self):
        with self.assertRaisesRegex(ValueError,'未标定'):
            planning_radius({'base_length':0.58,'base_width':0.5},{})

    def test_outline_and_body_both_fit_the_same_planning_circle(self):
        profile={'base_length':0.58,'base_width':0.5}
        envelope={'loaded_outline_xy_m':[[0.8,0.2],[0.8,-0.2],[-0.1,0]],'clearance_margin_m':0.05}
        self.assertAlmostEqual(planning_radius(profile,envelope),math.hypot(0.8,0.2)+0.05)
        envelope['loaded_outline_xy_m']=[[0.1,0.1],[0.1,-0.1],[-0.1,0]]
        self.assertAlmostEqual(planning_radius(profile,envelope),math.hypot(0.29,0.25)+0.05)

    def test_non_finite_envelope_cannot_create_navigation_profile(self):
        with self.assertRaises(ValueError):
            planning_radius({'base_length':0.58,'base_width':0.5},
                {'loaded_outline_xy_m':[[math.nan,0],[1,1],[-1,0]],'clearance_margin_m':0})


class TestWholeAlternatingWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from integration_core.simulation import run
        cls.result=run(2)

    def test_mapping_then_two_complete_loaded_transport_cycles(self):
        result=self.result
        self.assertTrue(result['simulation'])
        self.assertFalse(result['two_layer_insertion_validated'])
        self.assertEqual(result['completed_trips'],2)
        self.assertEqual(result['phase'],'READY_EMPTY')
        stages=[event['stage'] for event in result['events']]
        self.assertLess(stages.index('MAP_SAVE_CONFIRMED_SYNTHETIC'),stages.index('NAVIGATE_PICKUP'))
        self.assertEqual(stages.count('PICKING'),2)
        self.assertEqual(stages.count('PLACING'),2)
        self.assertEqual(stages.count('ARUCO_MODEL_DOCK_PICKUP_SYNTHETIC'),2)
        self.assertEqual(stages.count('ARUCO_MODEL_DOCK_DROPOFF_SYNTHETIC'),1)
        self.assertEqual([event['model'] for event in result['events']
                          if event['stage']=='FIXED_ID_TARGET_SYNTHETIC'],['first','second','first'])
        self.assertEqual(result['lift_down_stages'],
                         ['FIRST_LAYER_TO_BASE','SECOND_LAYER_PRESEAT','SECOND_LAYER_TO_BASE'])

    def test_0x24_ack_0x04_and_next_pick_have_correct_boundaries(self):
        commands=self.result['rm_commands']
        self.assertEqual(commands.count('0x35'),1)
        self.assertEqual(commands.count('0x24'),2)
        self.assertEqual(commands.count('0x23'),2)
        for start in [i for i,v in enumerate(commands) if v=='0x24']:
            suffix=commands[start:]
            self.assertLess(suffix.index('0x24'),suffix.index('0x34'))
            self.assertLess(suffix.index('0x34'),suffix.index('0x22'))
            self.assertLess(suffix.index('0x22'),suffix.index('0x32'))
            self.assertLess(suffix.index('0x32'),suffix.index('0x23'))


if __name__=='__main__':
    unittest.main(verbosity=2)
