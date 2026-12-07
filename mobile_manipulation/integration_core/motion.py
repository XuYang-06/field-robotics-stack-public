"""Mode arbitration, observed standstill, and marker-relative docking math."""
from dataclasses import dataclass
from enum import Enum
import math
import threading
import numpy as np


class Mode(str, Enum):
    HOLD = 'HOLD'
    MAPPING = 'MAPPING'
    NAVIGATION = 'NAVIGATION'
    DOCKING = 'DOCKING'
    COOPERATIVE = 'COOPERATIVE'
    FAULT = 'FAULT'


class MotionArbiter:
    def __init__(self, timeout=0.30):
        self.timeout = timeout
        self.lock = threading.RLock()
        self.mode = Mode.HOLD
        self.started = float('inf')
        self.commands = {}

    def set_mode(self, mode, now):
        with self.lock:
            self.mode, self.started = Mode(mode), now
            self.commands.clear()

    def accept(self, source, v, w, received, source_time):
        with self.lock:
            if (source_time < self.started or not all(math.isfinite(x) for x in (v,w,received,source_time))):
                return False
            expected = 'navigation' if self.mode == Mode.NAVIGATION else 'docking' if self.mode == Mode.DOCKING else None
            if source != expected:
                return False
            self.commands[source] = (float(v), float(w), received)
            return True

    def velocity(self, now):
        with self.lock:
            source = 'navigation' if self.mode == Mode.NAVIGATION else 'docking' if self.mode == Mode.DOCKING else None
            command = self.commands.get(source)
            if command is None or not 0 <= now-command[2] <= self.timeout:
                return 0.0, 0.0
            return command[:2]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class Standstill:
    """Use fresh measured LIO poses; a zero sent command is not proof of stopping."""
    def __init__(self, max_linear, max_angular, dwell, max_age):
        self.max_linear, self.max_angular = max_linear, max_angular
        self.dwell, self.max_age = dwell, max_age
        self.previous = None
        self.still_since = None
        self.received = None

    def observe(self, pose, stamp, received):
        if len(pose) != 3 or not all(math.isfinite(v) for v in (*pose, stamp, received)):
            self.still_since = self.received = None
            return False
        previous = self.previous
        if previous is not None and stamp <= previous[1]:
            return False
        self.previous = (tuple(pose), stamp)
        if previous is None:
            self.received = received
            return False
        dt = stamp - previous[1]
        linear = math.hypot(pose[0]-previous[0][0], pose[1]-previous[0][1]) / dt
        angular = abs(wrap(pose[2]-previous[0][2])) / dt
        continuous = self.received is not None and 0 <= received-self.received <= self.max_age
        self.received = received
        if dt > self.max_age or not continuous or linear > self.max_linear or angular > self.max_angular:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = received
        return self.stationary(received)

    def stationary(self, now):
        return (self.still_since is not None and self.received is not None
                and 0 <= now-self.received <= self.max_age and self.received-self.still_since >= self.dwell)


class AlignmentDwell:
    """Require continuous fresh in-tolerance visual evidence, not one good frame."""
    def __init__(self,dwell,max_age):
        self.dwell,self.max_age=dwell,max_age
        self.since=self.last=None
        self.count=0

    def observe(self,aligned,now):
        continuous=self.last is not None and 0<=now-self.last<=self.max_age
        self.last=now
        if not aligned:
            self.since=None
            self.count=0
        elif self.since is None or not continuous:
            self.since=now
            self.count=1
        else:
            self.count+=1

    def ready(self,now):
        return (self.count>=2 and self.since is not None and self.last is not None and
                0<=now-self.last<=self.max_age and self.last-self.since>=self.dwell)


def xyzrpy_matrix(values):
    x,y,z,r,p,h = values
    cr,sr,cp,sp,ch,sh = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(h),math.sin(h)
    result = np.eye(4)
    result[:3,:3] = [[ch*cp,ch*sp*sr-sh*cr,ch*sp*cr+sh*sr],
                    [sh*cp,sh*sp*sr+ch*cr,sh*sp*cr-ch*sr],[-sp,cp*sr,cp*cr]]
    result[:3,3] = [x,y,z]
    return result


@dataclass
class DockCommand:
    linear: float = 0.0
    angular: float = 0.0
    aligned: bool = False
    reason: str = ''


def docking_command(error, settings):
    if len(error) != 3 or not all(math.isfinite(v) for v in error):
        return DockCommand(reason='INVALID_MARKER_GOAL')
    dx,dy,heading = error
    distance = math.hypot(dx,dy)
    if distance <= settings['position_tolerance_m']:
        if abs(heading) <= settings['yaw_tolerance_rad']:
            return DockCommand(aligned=True, reason='ALIGNED')
        return DockCommand(angular=max(-settings['max_yaw_rate_rad_s'], min(settings['max_yaw_rate_rad_s'],
                          settings['final_yaw_gain']*heading)), reason='FINAL_HEADING')
    reverse=settings.get('allow_reverse',False) and dx<0
    bearing = math.atan2(-dy,-dx) if reverse else math.atan2(dy,dx)
    # Differential drive: turn toward the target before approaching; no lateral command.
    angular = max(-settings['max_yaw_rate_rad_s'],min(settings['max_yaw_rate_rad_s'],settings['heading_gain']*bearing))
    linear = min(settings['max_speed_m_s'],settings['position_gain']*distance) * max(0.0,math.cos(bearing))
    if reverse:linear=-linear
    return DockCommand(linear,angular,False,'APPROACH_MARKER')
