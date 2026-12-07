"""Explicit synthetic observations; never opens ROS, cameras, USB or Z1."""
import time
from gripper_cell import CellController, CellConfig, CellPhase
from gripper_cell.interfaces import RmCommand, LiftDownStage
from .motion import Mode, MotionArbiter
from .workflow import AlternatingWorkflow


def run(trips=2):
    cfg = CellConfig()
    cfg.timing.t1 = cfg.timing.t2 = cfg.timing.t3 = cfg.timing.t4 = cfg.timing.t5 = 0.005
    cell = CellController.simulated(cfg,scale=0.03)
    events = []

    class SyntheticPort:
        def __init__(self):
            self.arbiter = MotionArbiter()
        def set_stage(self, stage, mode):
            self.arbiter.set_mode(mode,time.monotonic())
            events.append({'stage':stage,'mode':mode.value})
        def start_mapping(self):
            self.set_stage('MAPPING_PROCESS_STARTED',Mode.HOLD)
        def wait_stationary(self, check):
            check()
        def mapping_until_saved(self, check):
            self.set_stage('MANUAL_MAPPING_SYNTHETIC',Mode.MAPPING)
            check()
            events.append({'stage':'MAP_SAVE_CONFIRMED_SYNTHETIC'})
        def start_navigation(self):
            self.set_stage('MAP_SAVED_NAVIGATION_STARTED',Mode.HOLD)
        def cancelled(self):
            return False
        def navigate_and_dock(self, station, check):
            # Record the phase contract without inventing camera calibration.
            target = ('first' if station=='dropoff' else
                      ('first' if workflow.completed==0 else 'second'))
            self.set_stage('NAVIGATE_'+station.upper(),Mode.NAVIGATION)
            check()
            if station=='dropoff':
                assert cell.phase==CellPhase.READY_LOADED and cell.rm.gripper_closed
                assert abs(cell.rm._lift_pos-620)<0.001
            if station=='pickup' or workflow.completed==1:
                self.set_stage('FIND_FIXED_MARKERS_'+target.upper()+'_SYNTHETIC',Mode.DOCKING)
                events.append({'stage':'FIXED_ID_TARGET_SYNTHETIC','model':target})
                self.set_stage('ARUCO_MODEL_DOCK_'+station.upper()+'_SYNTHETIC',Mode.DOCKING)
                check()
            self.set_stage('SETTLED_'+station.upper(),Mode.HOLD)
        def notify_unload_arrival(self):
            events.append({'stage':'UNLOAD_ARRIVAL_0x24_SYNTHETIC'})
            cell.rm.send(RmCommand.UNLOAD_ARRIVAL)
        def stop_vehicle(self):
            self.arbiter.set_mode(Mode.FAULT,time.monotonic())

    try:
        workflow=AlternatingWorkflow(cell,SyntheticPort(),trips=trips)
        count=workflow.run()
        return {'simulation':True,'synthetic_mapping_and_vision':True,
                'scenario':'two_layer_split_descent_synthetic',
                'two_layer_insertion_validated':False,
                'completed_trips':count,'phase':cell.phase.value,'events':events,
                'rm_commands':[hex(code) for code in cell.rm.sent],
                'lift_down_stages':[LiftDownStage(payload[0]).name for code,payload in cell.rm.sent_frames
                                    if code==RmCommand.LIFT_DOWN],
                'lift_height_mm':cfg.rm.lift_height_mm}
    finally:
        cell.rm.stop()
