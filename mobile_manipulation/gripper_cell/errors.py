"""异常类型。"""

from __future__ import annotations


class CellError(RuntimeError):
    """本工程所有业务异常的基类。"""


class ConfigError(CellError):
    """配置缺项或数值不合理（例如传动比没填）。"""


class SignalTimeout(CellError):
    """等待 RM 板信号超时。"""


class MotionTimeout(CellError):
    """单轴运动超时（没到位 / 没收到反馈）。"""


class DeviceFault(CellError):
    """设备报错，例如达妙电机状态字异常、步进驱动器报警。"""


class CycleCancelled(CellError):
    """本轮已取消，不能再执行后续工艺动作。"""


class SdkInterfaceError(CellError):
    """第三方 SDK（unitree_arm_sdk）接口与本适配器不匹配。"""
