# -*- coding: utf-8 -*-
"""kinematics.py —— Z1 pro 的正运动学（FK）与数值逆解（IK）。

为什么需要它：
    需求里给的是末端“位置坐标 P1(x, y, z1)”，但机械臂只认 6 个关节角。
    所以要先由 P1 解出关节角；提升过程中 z 一直在变，就要不停地重新解。

数据来源（已核对宇树官方 URDF，不是估的）：
    unitree_ros/robots/z1_description/xacro/robot.xacro
        joint1 origin (0,0,0.0585) axis z
        joint2 origin (0,0,0.045)  axis y
        joint3 origin (-0.35,0,0)  axis y
        joint4 origin (0.218,0,0.057) axis y
        joint5 origin (0.07,0,0)   axis z
        joint6 origin (0.0492,0,0) axis x
    unitree_ros/robots/z1_description/xacro/const.xacro
        关节限位 J1 ±150°、J2 0~170°、J3 −165~0°、J4 ±87°、J5 ±77°、J6 ±160°

算法：
    FK   —— 6 个 4×4 齐次变换矩阵连乘（简单、直观）。
    IK   —— 阻尼最小二乘（DLS）迭代：用数值雅可比，逐步把末端往目标点拉。
            好处是不用推导解析解，换臂型只改参数；缺点是每步要算 6 次 FK。

坐标系：与 URDF 一致，原点在底座 link00，z 轴竖直向上，单位 m（对外接口用 mm）。
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Matrix4 = List[List[float]]
Vec3 = Tuple[float, float, float]


# ===========================================================================
# 4×4 齐次变换的小工具（不用 numpy，避免 Jetson 上多一个依赖）
# ===========================================================================
def _identity() -> Matrix4:
    """4×4 单位矩阵。"""
    return [[1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def _mat_mul(a: Matrix4, b: Matrix4) -> Matrix4:
    """4×4 矩阵相乘（手写，速度够用且没有依赖）。"""
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _trans(x: float, y: float, z: float) -> Matrix4:
    """平移变换矩阵。"""
    m = _identity()
    m[0][3], m[1][3], m[2][3] = x, y, z
    return m


def _rot_x(a: float) -> Matrix4:
    """绕 x 轴转 a 弧度。"""
    c, s = math.cos(a), math.sin(a)
    return [[1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def _rot_y(a: float) -> Matrix4:
    """绕 y 轴转 a 弧度。"""
    c, s = math.cos(a), math.sin(a)
    return [[c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def _rot_z(a: float) -> Matrix4:
    """绕 z 轴转 a 弧度。"""
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def _solve3(a: List[List[float]], b: List[float]) -> List[float]:
    """解 3 元一次方程组 a·x = b（克莱姆法则，3×3 够小，直接算）。"""
    def det(m: List[List[float]]) -> float:
        """3×3 行列式（按第一行展开）。"""
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))

    d = det(a)
    if abs(d) < 1e-12:                      # 奇异矩阵，给一个安全的 0 解
        return [0.0, 0.0, 0.0]
    out = []
    for col in range(3):
        m = [row[:] for row in a]           # 复制一份，把第 col 列换成 b
        for r in range(3):
            m[r][col] = b[r]
        out.append(det(m) / d)
    return out


# ===========================================================================
# 运动学
# ===========================================================================
class Z1Kinematics:
    """Z1 的 FK + 数值 IK。"""

    def __init__(self, d1: float, d2: float, a2: float,
                 a3: Tuple[float, float, float], a4: float, a5: float,
                 tool_x_mm: float = 0.0,
                 limits: Sequence[Tuple[float, float]] = ()) -> None:
        """保存连杆参数（全部为米）和关节限位（弧度）。

        参数：
            d1, d2      底座→J1、J1→J2 的 z 偏移
            a2          J2→J3 的 x 偏移（负值）
            a3          J3→J4 的 (x, y, z) 偏移
            a4          J4→J5 的 x 偏移
            a5          J5→J6 的 x 偏移
            tool_x_mm   工具长度（mm），从 link06 原点再往前伸多少
            limits      6 个 (下限, 上限)，单位弧度
        """
        self.d1 = d1
        self.d2 = d2
        self.a2 = a2
        self.a3 = a3
        self.a4 = a4
        self.a5 = a5
        self.tool = tool_x_mm / 1000.0            # mm → m
        self.limits = [tuple(x) for x in limits]  # 保存限位

    # ------------------------------------------------------------------ #
    # 正运动学
    # ------------------------------------------------------------------ #
    def forward(self, q: Sequence[float]) -> Vec3:
        """给定 6 个关节角（rad），返回末端位置（m）。

        变换顺序（与 URDF 完全一致）：
            Tz(d1)·Rz(q1)·Tz(d2)·Ry(q2)·Tx(a2)·Ry(q3)
            ·T(a3)·Ry(q4)·Tx(a4)·Rz(q5)·Tx(a5)·Rx(q6)·Tx(tool)
        """
        if len(q) != 6 or not all(math.isfinite(v) for v in q):
            raise ValueError("FK 需要 6 个有限关节角")
        t = _identity()
        t = _mat_mul(t, _trans(0.0, 0.0, self.d1))
        t = _mat_mul(t, _rot_z(q[0]))                 # J1 绕 z
        t = _mat_mul(t, _trans(0.0, 0.0, self.d2))
        t = _mat_mul(t, _rot_y(q[1]))                 # J2 绕 y
        t = _mat_mul(t, _trans(self.a2, 0.0, 0.0))
        t = _mat_mul(t, _rot_y(q[2]))                 # J3 绕 y
        t = _mat_mul(t, _trans(*self.a3))
        t = _mat_mul(t, _rot_y(q[3]))                 # J4 绕 y
        t = _mat_mul(t, _trans(self.a4, 0.0, 0.0))
        t = _mat_mul(t, _rot_z(q[4]))                 # J5 绕 z
        t = _mat_mul(t, _trans(self.a5, 0.0, 0.0))
        t = _mat_mul(t, _rot_x(q[5]))                 # J6 绕 x
        t = _mat_mul(t, _trans(self.tool, 0.0, 0.0))
        return (t[0][3], t[1][3], t[2][3])

    def forward_mm(self, q: Sequence[float]) -> Vec3:
        """同 forward()，但返回值是毫米（对外都用 mm）。"""
        p = self.forward(q)
        return (p[0] * 1000.0, p[1] * 1000.0, p[2] * 1000.0)

    # ------------------------------------------------------------------ #
    # 雅可比矩阵（数值差分）
    # ------------------------------------------------------------------ #
    def jacobian(self, q: Sequence[float], eps: float = 1e-4) -> List[List[float]]:
        """3×6 位置雅可比：第 i 列 = 关节 i 转一点点时，末端位置的变化率。

        用中心差分：J[:,i] = (p(q+e·i) - p(q-e·i)) / (2e)
        这样不用手推公式，换臂型也只改 forward()。
        """
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("差分步长必须是正有限数")
        jac = [[0.0] * 6 for _ in range(3)]           # 3 行 6 列
        for i in range(6):
            qp = list(q)
            qp[i] += eps
            pp = self.forward(qp)                     # 加一点
            qm = list(q)
            qm[i] -= eps
            pm = self.forward(qm)                     # 减一点
            for r in range(3):
                jac[r][i] = (pp[r] - pm[r]) / (2.0 * eps)
        return jac

    # ------------------------------------------------------------------ #
    # 逆解
    # ------------------------------------------------------------------ #
    def clamp(self, q: Sequence[float]) -> List[float]:
        """把关节角压到限位内（没有配置限位就不动）。"""
        out = list(q)
        if not self.limits:
            return out
        for i, (lo, hi) in enumerate(self.limits):
            out[i] = max(lo, min(hi, out[i]))
        return out

    def inverse(self, target_mm: Sequence[float], seed: Sequence[float],
                max_iter: int = 80, tol_mm: float = 0.5,
                damping: float = 0.08, max_step_rad: float = 0.20
                ) -> Tuple[List[float], float]:
        """数值逆解：找一组关节角，让末端尽量落在 target_mm 上。

        参数：
            target_mm  目标位置（mm）
            seed       初值（上一帧的解最合适，能让轨迹连续）
            max_iter   最多迭代次数
            tol_mm     收敛阈值（mm）
            damping    阻尼系数，越大越稳
            max_step_rad 每次迭代关节最多走多少弧度，防止一步跳太远
        返回：
            (关节角列表, 残差 mm)。残差大于 tol_mm 说明够不到。
        """
        if len(target_mm) != 3 or len(seed) != 6 or not all(math.isfinite(v) for v in (*target_mm, *seed)):
            raise ValueError("IK 需要 3 个有限坐标及 6 个有限初始关节角")
        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
            raise ValueError("IK 迭代次数必须是正整数")
        if any(not math.isfinite(v) or v <= 0 for v in (tol_mm, damping, max_step_rad)):
            raise ValueError("IK 容差、阻尼、单步限幅必须是正有限数")
        target = (target_mm[0] / 1000.0, target_mm[1] / 1000.0, target_mm[2] / 1000.0)
        q = self.clamp(list(seed))
        residual = float("inf")

        for _ in range(max_iter):
            p = self.forward(q)
            err = [target[0] - p[0], target[1] - p[1], target[2] - p[2]]   # 位置误差（m）
            residual = math.sqrt(sum(e * e for e in err)) * 1000.0          # 换成 mm
            if residual <= tol_mm:
                break

            jac = self.jacobian(q)                     # 3×6

            # A = J·Jᵀ + λ²I（3×3），这样即使接近奇异也可逆
            a = [[sum(jac[r][k] * jac[c][k] for k in range(6)) for c in range(3)]
                 for r in range(3)]
            for r in range(3):
                a[r][r] += damping * damping

            y = _solve3(a, err)                        # 解 A·y = err
            dq = [sum(jac[r][i] * y[r] for r in range(3)) for i in range(6)]  # Jᵀ·y

            step = max(abs(v) for v in dq)             # 限制单步幅度
            if step > max_step_rad:
                dq = [v * max_step_rad / step for v in dq]

            q = self.clamp([q[i] + dq[i] for i in range(6)])

        # 循环结束再算一次真实残差（可能是被限位卡住导致没收敛）
        p = self.forward(q)
        residual = math.sqrt(sum((target[i] - p[i]) ** 2 for i in range(3))) * 1000.0
        return q, residual

    # ------------------------------------------------------------------ #
    def reachable(self, target_mm: Sequence[float], seed: Sequence[float],
                  tol_mm: float = 0.5) -> bool:
        """快速判断一个点能不能到（不抛异常，只返回 True/False）。"""
        try:
            _, residual = self.inverse(target_mm, seed, tol_mm=tol_mm)
            return residual <= tol_mm
        except (ValueError, TypeError):
            return False
