"""Blocking task thread; ROS/USB callbacks keep running in the main executor."""
import time
from gripper_cell import CellPhase
from gripper_cell.errors import CellError
from .motion import Mode


class AlternatingWorkflow:
    """Port methods do navigation, marker docking and real standstill checks."""
    def __init__(self, cell, port, *, trips=None):
        self.cell, self.port, self.trips = cell, port, trips
        self.completed = 0

    def _success(self, result):
        if not result.ok:
            raise CellError('%s失败：%s' % (result.operation,result.error))

    def _navigate(self, station):
        self.cell.begin_navigation()
        self.port.navigate_and_dock(station,self.cell.check_health)
        self.port.wait_stationary(self.cell.check_health)
        self.cell.check_health()
        self.cell.end_navigation(vehicle_stationary=True)

    def run(self):
        try:
            self.port.start_mapping()
            self.port.wait_stationary(lambda: None)
            self.port.set_stage('INITIALIZING',Mode.COOPERATIVE)
            self._success(self.cell.initialize(vehicle_stationary=True))
            # Manual RC mapping also has to hold the initialized mechanisms.
            self.cell.begin_navigation()
            self.port.mapping_until_saved(self.cell.check_health)
            self.port.wait_stationary(self.cell.check_health)
            self.cell.end_navigation(vehicle_stationary=True)
            self.port.start_navigation()
            while (not self.port.cancelled() and (self.trips is None or self.completed < self.trips)
                   and self.completed < 2):
                self._navigate('pickup')
                self.port.set_stage('PICKING',Mode.COOPERATIVE)
                self._success(self.cell.pick(vehicle_stationary=True))
                self._navigate('dropoff')
                self.port.set_stage('PLACING',Mode.COOPERATIVE)
                self.port.notify_unload_arrival()
                # place still waits for RM0x04, then its full t3, before lowering.
                # Second unload includes vehicle docking relative to the first
                # truss; no upper/lower workpiece pose alignment is performed.
                place = self.cell.place_stacked if self.completed == 1 else self.cell.place
                placed = place(vehicle_stationary=True)
                self._success(placed)
                if not placed.next_pick_requested:
                    raise CellError('卸件后尚未发出0x23')
                self.completed += 1
            self.port.set_stage('READY_EMPTY',Mode.HOLD)
            return self.completed
        except (Exception,KeyboardInterrupt):
            self.port.set_stage('FAULT',Mode.FAULT)
            self.port.stop_vehicle()
            if self.cell.phase != CellPhase.FAULT:
                self.cell.abort()
            raise
