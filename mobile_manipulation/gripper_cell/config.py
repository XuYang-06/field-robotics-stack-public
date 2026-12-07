# -*- coding: utf-8 -*-
"""config.py —— 全工程唯一的参数文件（v3：电机全部由 RM 板执行）。

接线（现场确认）：
    Jetson Orin NX 的 USB 口（Host，Type-A / Type-C）
        ── USB 线（A→micro USB）── RM C 型板的 micro USB 口
    RM C 型板 CAN2 ── 电机 A（齿条）、电机 B（夹爪）
    RM C 型板 CAN1 ── GM6020（小车车轮）
    RM C 型板 PWM  ── CA-4022M ── 提升丝杠

    电机 A/B/提升的动作由 RM 固件执行，S_RAD、D_RAD、H_MM 写在固件里；
    Jetson 只发“执行某动作”的命令并等回报。

    Jetson 只负责两件事：
        1. 机械臂（Z1 pro，以太网 unitree_arm_interface）的实时控制；
        2. 通过 micro USB 给 RM 板发命令、收回报与提升位置遥测。

本文件的 S_RAD / D_RAD / H_MM / r 是固件对齐记录，不用于生成电机控制量；
H_MM 仅在 Jetson 侧核对机械臂路径与提升终点。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ============================================================================
# 1. 与 RM 固件对齐的工艺参数（记录用，实际执行在固件）
# ============================================================================
# ---------------------------------------------------------------------------
# 齿条：电机 A → 齿轮（模数 1、45 齿）→ 齿条（模数 1，607×20×20）
# ---------------------------------------------------------------------------
RACK_MODULE_MM = 1.0
"""齿轮/齿条的模数 m（mm）。现场：1 模。"""

RACK_PINION_TEETH = 45
"""齿轮齿数 z。现场：45 齿。"""

RACK_PINION_DIAMETER_MM = RACK_MODULE_MM * RACK_PINION_TEETH
"""齿轮分度圆直径 d = m × z = 1 × 45 = **45 mm**。

齿条是齿轮“滚”出来的：分度圆上转过的弧长 = 齿条的直线位移。
注意：不是齿顶圆（m(z+2)=47 mm），也不是齿根圆，必须用分度圆。
"""

RACK_LENGTH_MM = 607.0
"""齿条长度（mm），截面 20 × 20。有效行程不能超过它。

满行程对应的电机转角：θ = 2 × 607 / 45 ≈ 26.98 rad ≈ 4.29 圈。
"""

RACK_GEAR_RATIO = 1.0
"""电机转 i 圈 = 齿轮转 1 圈。直连填 1.0；有减速箱就填减速比。"""

r = math.pi * RACK_PINION_DIAMETER_MM / RACK_GEAR_RATIO
"""齿条传动比（mm/圈）：π·d / i = π × 45 ≈ **141.37 mm/圈**。"""

# ---------------------------------------------------------------------------
# S_RAD：电机 A 的转动量（rad）
# ---------------------------------------------------------------------------
S_RAD = 6.0
"""S_RAD：电机 A 从齿条 0 位开始转过的角度（rad）——本变量直接以角度为准。

【rad ↔ 齿轮齿条参数】
    齿条线位移 s(mm) = θ(rad) × d / 2          （齿轮分度圆上滚过的弧长）
    有减速比 i 时：电机转 θ，齿轮只转 θ/i
        s = (θ / i) × d / 2 = θ × d / (2i)

    用传动比 r 表示（r = π·d / i，mm/圈）：
        s = θ × r / (2π)
        θ = 2π × s / r

    本工程：d = m·z = 1 × 45 = 45 mm，i = 1
        每 1 rad → 齿条走 45/2 = 22.5 mm
        每 1 圈（2π）→ 齿条走 π × 45 = 141.37 mm

    反算示例：要求齿条走 s = 30 mm
        θ = 2 × 30 / 45 = 1.333 rad

当前 6.0 是示例值（= 齿条 135 mm），必须与 RM 固件里写的角度一致。
"""

S_MM = S_RAD * r / (2.0 * math.pi)
"""由 S_RAD 换算出的齿条线位移（mm），只用于日志/核对，不参与控制。"""

D_RAD = 5.7
"""D_RAD：夹爪从最大开合到夹紧时丝杠的转角（rad），实测值。由 RM 固件执行。"""

H_MM = 620.0
"""H：提升高度（mm）。对应脉冲数 = H × 400，写在 RM 固件里。"""

LIFT_MAX_TRAVEL_MM = 620.0
"""提升机构最大行程（mm），不能靠修改主机参数突破机械行程。"""

T_S = 1.0
"""t1~t5 的默认值（s）。"""

# ---------------------------------------------------------------------------
# P1：机械臂末端目标（mm）
# ---------------------------------------------------------------------------
ARM_BASE_GROUND_POSITION_MM = (0.0, 0.0, 520.0)
"""用户提供的固定底座原点坐标，使用以地面为基准的坐标系（mm）。"""

P1_GROUND_POSITION_MM = (300.0, 0.0, 620.0)
"""用户提供的P1坐标，使用与底座相同的地面参考坐标系（mm）。"""

ARM_BASE_GROUND_HEIGHT_MM = ARM_BASE_GROUND_POSITION_MM[2]
P1_GROUND_HEIGHT_MM = P1_GROUND_POSITION_MM[2]

# 底座+z竖直向上，地面参考x/y沿底座轴定义；平移到SDK/FK/IK使用的底座坐标。
EE_X_MM = P1_GROUND_POSITION_MM[0] - ARM_BASE_GROUND_POSITION_MM[0]
EE_Y_MM = P1_GROUND_POSITION_MM[1] - ARM_BASE_GROUND_POSITION_MM[1]
EE_Z1_MM = P1_GROUND_POSITION_MM[2] - ARM_BASE_GROUND_POSITION_MM[2]
"""内部控制目标为(300,0,100) mm；向上620 mm后为(300,0,720) mm。"""

EE_TOOL_OFFSET_MM = 0.0
"""末端工具长度（mm），从 link06 原点到夹爪中心。"""

ARM_HOME_POSE = None
"""固定放平位 J1～J6（rad），待用户提供。None 时禁止真机，不取启动姿态代替。"""

# ============================================================================
# 2. Z1 运动学参数（m，官方 URDF）
# ============================================================================
Z1_D1 = 0.0585
Z1_D2 = 0.045
Z1_A2 = -0.35
Z1_A3_X = 0.218
Z1_A3_Z = 0.057
Z1_A4 = 0.07
Z1_A5 = 0.0492

Z1_JOINT_LIMITS_DEG = (
    (-150.0, 150.0),
    (0.0, 170.0),
    (-165.0, 0.0),
    (-87.0, 87.0),
    (-77.0, 77.0),
    (-160.0, 160.0),
)

# ============================================================================
# 3. 机械臂控制参数
# ============================================================================
ARM_SPEED_RAD_S = 0.6
ARM_TRACK_HZ = 50.0
ARM_IK_MAX_ITER = 80
ARM_IK_TOL_MM = 0.5
ARM_IK_DAMPING = 0.08
ARM_SDK_LIB = ""

# ============================================================================
# 4. 通信与外围
# ============================================================================
PARAMS_CONFIRMED = False
"""参数确认开关：False 时真机拒绝运动。"""

RM_SERIAL_PORT = "/dev/ttyACM0"
"""Jetson ↔ RM 板：Jetson 的 USB Host 口 ↔ RM 板 **micro USB**（USB CDC）。

线缆：Jetson 侧 Type-A（或 Type-C）→ RM 板 micro USB。
RM 板作为 USB 从设备枚举成 CDC-ACM，Linux 下通常就是 **/dev/ttyACM0**。

若节点不是这个名字，插上后执行：
    ls /dev/ttyACM* /dev/ttyUSB*
    dmesg | tail -20
把实际名字填到这里即可。
"""

RM_SERIAL_BAUD = 115200
"""波特率 115200，8N1（CDC 虚拟串口，参数由两端约定）。"""

RM_SIGNAL_TIMEOUT_S = 120.0
"""等一般回报信号（齿条到位/机械臂结束）的超时。"""

RM_GRIPPER_TIMEOUT_S = 30.0
"""等夹爪开合回报（0x02 / 0x06）的超时。"""

RM_RACK_TIMEOUT_S = 60.0
"""等齿条动作回报（0x31）的超时。"""

RM_LIFT_TIMEOUT_S = 180.0
"""等提升结束（0x37）的超时。"""

# ---------------------------------------------------------------------------
# 提升脉冲 → 毫米：三个机械常数 + 由它们推出来的换算系数
# ---------------------------------------------------------------------------
LIFT_MICROSTEP = 1600
"""CA-4022M 的细分（拨码 SW5~SW8）。含义：电机转 1 圈需要 1600 个脉冲。

可选值见说明书 5.3：200/400/800/1600/3200/6400/12800/25600/
1000/2000/4000/5000/8000/10000/20000/25000。
改拨码后必须同步改这里，否则换算会错。
"""

LIFT_LEAD_MM = 4.0
"""丝杠导程（mm/圈）：丝杠转 1 圈，滑块前进 4 mm（1204 丝杠，见图片1）。"""

LIFT_MOTOR_REVS_PER_SCREW_REV = 1.0
"""电机转几圈 = 丝杠转 1 圈。直连（联轴器）填 1.0；若中间有减速比 N，填 N。"""

LIFT_PULSES_PER_MM = LIFT_MICROSTEP * LIFT_MOTOR_REVS_PER_SCREW_REV / LIFT_LEAD_MM
"""每毫米需要多少个脉冲（本工程 = 1600 × 1.0 / 4 = 400 脉冲/mm）。

推导：
    丝杠转 1 圈 = 4 mm（导程）
    电机转 1 圈 = 1600 脉冲（细分）
    直连 ⇒ 丝杠转 1 圈也要 1600 脉冲
    ⇒ 1600 脉冲 / 4 mm = 400 脉冲/mm
"""

RM_LIFT_POS_SCALE = 1.0 / LIFT_PULSES_PER_MM
"""0x40 遥测换算：mm = 原始整数（脉冲数）× 该系数（本工程 = 1/400 = 0.0025）。

【计算过程】
    1) 电机转 1 圈 = 细分 = 1600 个脉冲；
    2) 丝杠转 1 圈 = 导程 = 4 mm，且电机与丝杠直连（1:1）；
    3) 所以 4 mm 对应 1600 个脉冲；
    4) 1 个脉冲 = 4 / 1600 = 0.0025 mm；
    5) 反过来：1 mm = 400 个脉冲。

【通用公式】
    mm/脉冲 = 导程(mm/圈) ÷ [ 细分(脉冲/圈) × 电机转数/丝杠转数 ]
    例：4 ÷ (1600 × 1.0) = 0.0025

【常见改动对应的值】
    细分 800  → 200 脉冲/mm → 0.005
    细分 1600 → 400 脉冲/mm → 0.0025   ← 当前
    细分 3200 → 800 脉冲/mm → 0.00125
    细分 6400 → 1600 脉冲/mm → 0.000625
    导程 5 mm（1600 细分）→ 320 脉冲/mm → 0.003125

【备用方案：RM 固件直接发 0.01 mm】
    # RM_LIFT_POS_SCALE = 0.01
    例：12000 × 0.01 = 120 mm
    这条路与细分/导程无关，改拨码也不用动系数。
"""

RM_LIFT_POS_STALE_S = 1.0
"""遥测超过这么久没更新就认为数据过期（s）。"""

RM_SUCCESS_TIMEOUT_S = 180.0
"""等 RM 板阶段成功（取件 0x08、卸件 0x09）的超时（s）。

Jetson 同时核对 Z1 到位；卸件复位成功后再发送 0x23 下一轮准备请求。
"""

# 小车轮子与导航由外部代码实现；本包不定义轮子命令。


# ============================================================================
# 5. 数据结构
# ============================================================================
@dataclass
class ArmConfig:
    """宇树 Z1 pro。"""

    sdk_module: str = "unitree_arm_interface"
    arm_class: str = "ArmInterface"
    sdk_lib_path: str = ARM_SDK_LIB
    has_gripper: bool = False
    use_inverse_dynamics: bool = True
    dt: float = 0.002
    speed: float = ARM_SPEED_RAD_S
    timeout: float = 90.0
    track_hz: float = ARM_TRACK_HZ
    feedback_stale_s: float = 1.0
    """控制交换超过该时间未完成视为失联；同时检查 SDK 的通信状态标志。"""
    ik_max_iter: int = ARM_IK_MAX_ITER
    ik_tol_mm: float = ARM_IK_TOL_MM
    ik_damping: float = ARM_IK_DAMPING
    motion_precision_mm: Optional[float] = None
    """现场测得的运动精度误差；不是官网重复定位精度，未填时禁止真机。"""
    p1_x_mm: float = EE_X_MM
    p1_y_mm: float = EE_Y_MM
    p1_z_mm: float = EE_Z1_MM
    tool_offset_mm: float = EE_TOOL_OFFSET_MM
    home_pose: Optional[Tuple[float, ...]] = ARM_HOME_POSE
    limits_rad: Tuple[Tuple[float, float], ...] = field(
        default_factory=lambda: tuple(
            (math.radians(lo), math.radians(hi)) for lo, hi in Z1_JOINT_LIMITS_DEG))

    def p1(self) -> Tuple[float, float, float]:
        """返回换算后供机械臂控制使用的底座坐标（mm），不是用户输入的地面坐标。"""
        return (self.p1_x_mm, self.p1_y_mm, self.p1_z_mm)

    def follow_tolerance_mm(self) -> Optional[float]:
        """用户约定：实测运动精度误差 + 2 mm；None 只允许离线检查。"""
        return None if self.motion_precision_mm is None else self.motion_precision_mm + 2.0


@dataclass
class RmConfig:
    """RM C 型板串口与各类超时。"""

    port: str = RM_SERIAL_PORT
    baud: int = RM_SERIAL_BAUD
    signal_timeout_s: float = RM_SIGNAL_TIMEOUT_S
    gripper_timeout_s: float = RM_GRIPPER_TIMEOUT_S
    rack_timeout_s: float = RM_RACK_TIMEOUT_S
    lift_timeout_s: float = RM_LIFT_TIMEOUT_S
    lift_height_mm: float = H_MM
    """与固件对齐的单次提升量；默认620 mm，不通过 USB 下发。"""
    stack_first_descent_mm: float = 62.0
    """第二层首段62 mm（用户最新指定，现场确认标记独立），实际运动量写在RM固件。"""
    stack_first_descent_confirmed: bool = False
    unload_request_timeout_s: Optional[float] = None
    """卸件点停稳后等待 RM 0x04；None 为保持等待，可取消。"""
    lift_pos_scale: float = RM_LIFT_POS_SCALE
    lift_pos_stale_s: float = RM_LIFT_POS_STALE_S
    lift_position_tolerance_mm: float = 0.5
    """提升归零、保持、方向/行程及终点验收容差；独立于机械臂IK数值容差。"""
    success_timeout_s: float = RM_SUCCESS_TIMEOUT_S
    heartbeat_s: float = 0.2


@dataclass
class TimingConfig:
    """五处停顿（s）。"""

    t1: float = T_S          # 开始指令 → 闭合命令
    t2: float = T_S          # 机械臂结束 → 提升
    t3: float = T_S          # 卸件点调整停稳、收到 RM 0x04 → 停顿后下降
    t4: float = T_S          # 下降完成 → 复位
    t5: float = T_S          # 复位完成 → 等 RM 的卸件成功 0x09 前


@dataclass
class CellConfig:
    """总配置。"""

    arm: ArmConfig = field(default_factory=ArmConfig)
    rm: RmConfig = field(default_factory=RmConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    _simulation_only: bool = field(default=False, init=False, repr=False)

    def kinematics(self):
        """创建一个 Z1 运动学对象（FK/IK）。"""
        from .kinematics import Z1Kinematics

        return Z1Kinematics(
            d1=Z1_D1, d2=Z1_D2, a2=Z1_A2,
            a3=(Z1_A3_X, 0.0, Z1_A3_Z), a4=Z1_A4, a5=Z1_A5,
            tool_x_mm=self.arm.tool_offset_mm,
            limits=self.arm.limits_rad)

    def check(self, *, require_home: bool = True, include_arm: bool = True) -> List[str]:
        """验证数值、固定放平位及整段竖直路径（不等于碰撞检查）。"""
        problems: List[str] = []
        def number(name, value, *, zero=False, signed=False):
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value)
                    or (not signed and (value < 0 if zero else value <= 0))):
                problems.append("%s 必须是%s有限数" % (name, "" if signed else "非负" if zero else "正"))

        for name in ("baud", "signal_timeout_s", "gripper_timeout_s", "rack_timeout_s",
                     "lift_timeout_s", "lift_height_mm", "lift_pos_scale", "lift_pos_stale_s", "success_timeout_s",
                     "lift_position_tolerance_mm"):
            number("rm." + name, getattr(self.rm, name))
        number("rm.heartbeat_s", self.rm.heartbeat_s, zero=True)
        if self.rm.unload_request_timeout_s is not None:
            number("rm.unload_request_timeout_s", self.rm.unload_request_timeout_s, zero=True)
        if not isinstance(self.rm.port, str) or not self.rm.port.strip():
            problems.append("rm.port 不能为空")
        if isinstance(self.rm.lift_height_mm, (int, float)) and self.rm.lift_height_mm > LIFT_MAX_TRAVEL_MM:
            problems.append("rm.lift_height_mm 超过提升机构620 mm最大行程")
        for name in ("t1", "t2", "t3", "t4", "t5"):
            number("timing." + name, getattr(self.timing, name), zero=True)
        if not include_arm:
            return problems

        for name in ("speed", "dt", "timeout", "track_hz", "ik_tol_mm", "ik_damping", "feedback_stale_s"):
            number("arm." + name, getattr(self.arm, name))
        if isinstance(self.arm.speed, (int, float)) and self.arm.speed > 3.1415:
            problems.append("arm.speed 超过官方 URDF 关节速度限值 3.1415 rad/s")
        for name in ("p1_x_mm", "p1_y_mm", "p1_z_mm", "tool_offset_mm"):
            number("arm." + name, getattr(self.arm, name), signed=True)
        if self.arm.motion_precision_mm is not None:
            number("arm.motion_precision_mm", self.arm.motion_precision_mm, zero=True)
        if not isinstance(self.arm.ik_max_iter, int) or isinstance(self.arm.ik_max_iter, bool) or self.arm.ik_max_iter <= 0:
            problems.append("arm.ik_max_iter 必须是正整数")
        for name, value in (("S_RAD", S_RAD), ("D_RAD", D_RAD), ("H_MM", H_MM),
                            ("RACK_MODULE_MM", RACK_MODULE_MM), ("RACK_PINION_TEETH", RACK_PINION_TEETH),
                            ("RACK_GEAR_RATIO", RACK_GEAR_RATIO)):
            number(name, value)
        if S_MM > RACK_LENGTH_MM:
            problems.append("S_RAD 对应的齿条位移超过齿条长度")
        # 放平位缺失不能遮蔽独立的路径诊断；数值错误仍不进入IK。
        if problems:
            return problems
        home_problems = []
        try:
            limits = self.arm.limits_rad
            if len(limits) != 6 or any(len(pair) != 2 or not all(math.isfinite(v) for v in pair)
                                       or pair[0] >= pair[1] for pair in limits):
                raise ValueError
            if self.arm.home_pose is None:
                if require_home:
                    home_problems.append("ARM_HOME_POSE 尚未提供：必须填写固定 J1～J6 关节角（rad）")
            elif len(self.arm.home_pose) != 6 or any(
                    not math.isfinite(q) or not limits[i][0] <= q <= limits[i][1]
                    for i, q in enumerate(self.arm.home_pose)):
                home_problems.append("ARM_HOME_POSE 必须是限位内的 6 个有限关节角（rad）")
        except (TypeError, ValueError, IndexError):
            problems.append("放平位或关节限位格式无效")
        if problems:
            return problems + home_problems
        problems.extend(home_problems)

        kin = self.kinematics()
        # 缺失/无效放平位时只用既有数值种子做离线诊断，绝不当作运动目标。
        seed = list(self.arm.home_pose if self.arm.home_pose is not None and not home_problems
                    else (0.0, 0.6, -1.2, 0.0, 0.6, 0.0))
        # 每 1 mm 核对连续热启动的可达性；不会向 RM 发送 H 或脉冲数。
        height = self.rm.lift_height_mm
        steps = max(1, math.ceil(height))
        for i in range(steps + 1):
            target = (self.arm.p1_x_mm, self.arm.p1_y_mm, self.arm.p1_z_mm + height * i / steps)
            seed, residual = kin.inverse(target, seed, max_iter=self.arm.ik_max_iter,
                                         tol_mm=self.arm.ik_tol_mm, damping=self.arm.ik_damping)
            if not math.isfinite(residual) or residual > self.arm.ik_tol_mm:
                problems.append("提升路径 z=%.2f mm 不可达，逆解残差 %.2f mm" % (target[2], residual))
                break
        return problems

    def validate_hardware(self, *, include_arm: bool = True) -> None:
        """所有真机入口共用校验，校验完成前不打开设备。"""
        from .errors import ConfigError
        if self._simulation_only:
            raise ConfigError("仿真配置不可复用于真机；请新建并填写现场配置")
        if not PARAMS_CONFIRMED:
            raise ConfigError("PARAMS_CONFIRMED=False：尚未确认现场参数，禁止真机")
        problems = self.check(include_arm=include_arm)
        if include_arm and self.arm.motion_precision_mm is None:
            problems.append("arm.motion_precision_mm 尚未实测，无法设置跟随误差阈值（实测值+2 mm）")
        if problems:
            raise ConfigError("；".join(problems))
