"""Bounded in-place search, followed by visual docking; never resumes blindly."""
import math


def search_errors(settings):
    if not isinstance(settings,dict):return ['marker_search必须为配置对象']
    errors=[]
    for key in ('yaw_rate_rad_s','timeout_s','max_rotation_rad'):
        value=settings.get(key)
        if (isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value)
                or (value==0 if key=='yaw_rate_rad_s' else value<=0)):
            errors.append('marker_search.'+key+'待填：旋转速度为非零有符号数，搜索时间/实际转角上限为正数')
    return errors


class MarkerSearch:
    def __init__(self,settings,now):
        problems=search_errors(settings)
        if problems:raise ValueError('；'.join(problems))
        self.settings=dict(settings)
        self.started=now
        self.last_yaw=None
        self.rotation=0.
        self.found=False

    def acquire(self):
        self.found=True

    def command(self,now,yaw):
        if self.found:return 0.,0.
        if not math.isfinite(yaw):raise ValueError('找码时车辆朝向反馈无效')
        if self.last_yaw is not None:
            delta=yaw-self.last_yaw
            self.rotation+=abs(math.atan2(math.sin(delta),math.cos(delta)))
        self.last_yaw=yaw
        if not 0<=now-self.started<self.settings['timeout_s']:
            raise ValueError('已知码旋转搜索超时，保持等待人工处理')
        if self.rotation>=self.settings['max_rotation_rad']:
            raise ValueError('已知码搜索达到实际转角上限，保持等待人工处理')
        return 0.,self.settings['yaw_rate_rad_s']
