"""numpy 만 쓰는 좌표계 계산 (ROS 없음).

규약:
  관성 NED, body FRD, Euler ZYX Theta = [roll, pitch, yaw] rad,
  quaternion q = [w, x, y, z] 는 FRD body 벡터를 NED 로 돌린다.
  omega = T(Theta) dTheta,  dTheta = W(Theta) omega,  W = T^-1.
  Euler 좌표 일반화 토크에서 body 토크로: tau = W^T u_r = T^-T u_r (일률이 같다, tau^T omega = u_r^T dTheta).
"참고 구현" 은 docs/reference/singleUAV_offboard_adp.py 를 뜻한다.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "T_euler", "W_of", "T_dot", "euler_rate", "euler_rates_to_body", "compute_J", "compute_C", "compute_C_exact",
    "quat_to_euler", "euler_to_quat", "quat_to_R", "euler_to_R", "R_to_quat", "wrap_pi",
    "quat_mul", "quat_conj", "skew",
]


def wrap_pi(x):
    """각을 (-pi, pi] 로 감는다."""
    y = np.mod(np.asarray(x, dtype=float) + math.pi, 2.0 * math.pi) - math.pi
    y = np.where(y <= -math.pi, y + 2.0 * math.pi, y)
    if np.ndim(y) == 0:
        return float(y)
    return y


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


# 참고 구현에서 옮김
def T_euler(Th):
    """Euler rate 에서 body rate 로 가는 Jacobian. omega = T(Th) Th_dot."""
    sx, cx = math.sin(Th[0]), math.cos(Th[0])
    sy, cy = math.sin(Th[1]), math.cos(Th[1])
    return np.array([[1.0, 0.0, -sy],
                     [0.0, cx, sx * cy],
                     [0.0, -sx, cx * cy]])


def W_of(Th):
    """W(Th) = T(Th)^-1 의 닫힌 꼴. Th_dot = W omega. pitch = +-90 deg 에서 특이."""
    sx, cx = math.sin(Th[0]), math.cos(Th[0])
    cy, ty = math.cos(Th[1]), math.tan(Th[1])
    return np.array([[1.0, sx * ty, cx * ty],
                     [0.0, cx, -sx],
                     [0.0, sx / cy, cx / cy]])


# 참고 구현에서 옮김
def euler_rate(Th, omega):
    """body rate 에서 Euler 각 rate 로. Th_dot = T^-1 omega."""
    try:
        return np.linalg.solve(T_euler(Th), np.asarray(omega, dtype=float))
    except np.linalg.LinAlgError:
        return np.zeros(3)


def T_dot(Th, dTh):
    """주어진 Euler rate 에서 d/dt T(Th)."""
    sx, cx = math.sin(Th[0]), math.cos(Th[0])
    sy, cy = math.sin(Th[1]), math.cos(Th[1])
    dx, dy = dTh[0], dTh[1]
    return np.array([[0.0, 0.0, -cy * dy],
                     [0.0, -sx * dx, cx * cy * dx - sx * sy * dy],
                     [0.0, -cx * dx, -sx * cy * dx - cx * sy * dy]])


def euler_rates_to_body(Th, dTh, ddTh):
    """(Theta, dTheta, ddTheta) 에서 (omega_d, omegadot_d). omega = T dTh, omegadot = T ddTh + Tdot dTh."""
    T = T_euler(Th)
    dTh = np.asarray(dTh, dtype=float)
    return T @ dTh, T @ np.asarray(ddTh, dtype=float) + T_dot(Th, dTh) @ dTh


def _Idiag(I_bar):
    I_bar = np.asarray(I_bar, dtype=float)
    if I_bar.ndim == 1:
        return I_bar[0], I_bar[1], I_bar[2]
    return I_bar[0, 0], I_bar[1, 1], I_bar[2, 2]


# 참고 구현의 식 그대로. 관성으로 (3,) 와 (3,3) 를 모두 받는다.
def compute_J(Th, I_bar):
    """Euler 좌표의 일반화 관성 J = T' I T."""
    Ixx, Iyy, Izz = _Idiag(I_bar)
    sp, cp = math.sin(Th[0]), math.cos(Th[0])
    st, ct = math.sin(Th[1]), math.cos(Th[1])
    return np.array([
        [Ixx, 0.0, -Ixx * st],
        [0.0, Iyy * cp ** 2 + Izz * sp ** 2, (Iyy - Izz) * sp * cp * ct],
        [-Ixx * st, (Iyy - Izz) * sp * cp * ct,
         Ixx * st ** 2 + Iyy * sp ** 2 * ct ** 2 + Izz * cp ** 2 * ct ** 2],
    ])


# 참고 구현의 식 그대로. 관성으로 (3,) 와 (3,3) 를 모두 받는다.
def compute_C(Th, Th_dot, I_bar):
    """J Th_ddot + C Th_dot = u_r 의 Coriolis / 구심 행렬 C(Th, Th_dot)."""
    Ixx, Iyy, Izz = _Idiag(I_bar)
    phi, th = Th[0], Th[1]
    dphi, dth = Th_dot[0], Th_dot[1]
    sp, cp, c2p = math.sin(phi), math.cos(phi), math.cos(2.0 * phi)
    st, ct = math.sin(th), math.cos(th)
    C11 = 0.0
    C12 = (Iyy - Izz) * sp * cp * dth
    C13 = -(Ixx + 0.5 * (Iyy - Izz) * c2p) * ct * dth
    C21 = 0.0
    C22 = 2.0 * (Izz - Iyy) * sp * cp * dphi
    C23 = ((Iyy - Izz) * c2p + 0.5 * Ixx) * ct * dphi \
        - 0.5 * (Iyy - Izz) * sp * cp * st * dth
    C31 = -Ixx * ct * dth
    C32 = (Iyy - Izz) * c2p * ct * dphi - (Iyy - Izz) * sp * cp * st * dth
    C33 = 2.0 * (Iyy - Izz) * sp * cp * ct ** 2 * dphi \
        + 2.0 * st * ct * (Ixx - Iyy * sp ** 2 - Izz * cp ** 2) * dth
    return np.array([[C11, C12, C13], [C21, C22, C23], [C31, C32, C33]])


def compute_C_exact(Th, Th_dot, I_bar):
    """J = T'IT 및 body 동역학 I omega_dot + omega x I omega = tau, tau = T^-T u_r 과 맞는 Coriolis 분해.

        C = T' I Tdot + T' [omega]x I T,   omega = T Th_dot
        이면 J Th_ddot + C Th_dot = u_r 이 body 동역학과 정확히 같다.

    참고 구현에서 옮긴 compute_C 는 이 항등식을 만족하지 않는다 (1-2 행이 다르고 3 행은 같다,
    tests/test_frames.py::test_euler_lagrange_ref_C 가 xfail 로 보여 준다). 그래서 따로 둔다.
    """
    Ixx, Iyy, Izz = _Idiag(I_bar)
    I = np.diag([Ixx, Iyy, Izz])
    T = T_euler(Th)
    om = T @ np.asarray(Th_dot, dtype=float)
    return T.T @ I @ T_dot(Th, Th_dot) + T.T @ skew(om) @ I @ T


# 참고 구현에서 옮김. 인자를 배열 q = [w, x, y, z] 로 받는다.
def quat_to_euler(q):
    """quaternion [w, x, y, z] (FRD 에서 NED) 를 ZYX Euler [roll, pitch, yaw] 로."""
    w, x, y, z = (float(c) for c in q)
    return np.array([
        math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)),
        math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))),
        math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))])


# 참고 구현에서 옮김. 인자를 배열로 받고 np.ndarray 를 돌려준다.
def euler_to_quat(e):
    """ZYX Euler [roll, pitch, yaw] 를 quaternion [w, x, y, z] (PX4 q_d 형식) 로."""
    r, p, y = float(e[0]), float(e[1]), float(e[2])
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    return np.array([cr * cp * cy + sr * sp * sy,
                     sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy,
                     cr * cp * sy - sr * sp * cy])


def quat_to_R(q):
    """q = [w, x, y, z] 의 회전 행렬 (FRD body 에서 NED). 안에서 정규화한다."""
    q = np.asarray(q, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def euler_to_R(e):
    """R = Rz(yaw) Ry(pitch) Rx(roll), FRD body 에서 NED."""
    sr, cr = math.sin(e[0]), math.cos(e[0])
    sp, cp = math.sin(e[1]), math.cos(e[1])
    sy, cy = math.sin(e[2]), math.cos(e[2])
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr]])


def R_to_quat(R):
    """회전 행렬을 w >= 0 인 quaternion [w, x, y, z] 로 (Shepperd 방법)."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0.0 else -q


def quat_mul(a, b):
    """Hamilton 곱 a (x) b, 둘 다 [w, x, y, z]."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz,
                     aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw])


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])
