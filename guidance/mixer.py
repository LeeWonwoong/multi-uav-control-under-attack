"""Mixer / allocation (ROS 비의존).

* px4_effectiveness / px4_normalized_mixer: PX4 v1.16.2 control_allocator 의 multicopter rotor 계산을 다시 짠 것
  (docs/reference/singleUAV_offboard_adp.py 의 IsaacPlatform._build_mixer, PX4 ActuatorEffectivenessRotors.cpp, ControlAllocationPseudoInverse.cpp).
  M (4x4) 의 열은 [roll, pitch, yaw, thrust(+)]: u = M [tau_n; thr_n] = motor 상대 추력 (actuator_motors).
* px4_allocate: u = M c 와 ControlAllocationSequentialDesaturation (MC_AIRMODE = 0 경로) 를 옮긴 것.
* physical_allocation: Pegasus rotor 물리, omega_i^2 에 대한 행 [tau_x, tau_y, tau_z, F].
* force_allocation / mix_physical: 같은 관계를 rotor 힘 f_i [N] 로 쓰고 간단한 우선순위 desaturation 을 붙인 자체 mixer.
* thr_inv / thr_fwd: PX4 THR_MDL_FAC 모델 u = f x^2 + (1-f) x (PX4 FunctionMotors.hpp).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MINIMUM_YAW_MARGIN = 0.15        # PX4 ControlAllocationSequentialDesaturation.hpp 의 상수


@dataclass
class RotorGeometry:
    xy: np.ndarray                       # (4,2) FRD [m], COM 기준
    km: np.ndarray                       # (4,) PX4 CA_ROTORi_KM (부호 = yaw 방향)
    ct: float = 6.5                      # CA_ROTORi_CT

    def __post_init__(self):
        self.xy = np.asarray(self.xy, dtype=float).reshape(-1, 2)
        self.km = np.asarray(self.km, dtype=float).ravel()


def px4_effectiveness(xy, km, ct=6.5) -> np.ndarray:
    """(6,4) PX4 effectiveness: moment = ct*(r x a) - ct*km*a, thrust = ct*a, a = (0,0,-1) FRD."""
    a = np.array([0.0, 0.0, -1.0])
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    B = np.zeros((6, len(xy)))
    for i, ((px, py), k) in enumerate(zip(xy, km)):
        p = np.array([px, py, 0.0])
        B[0:3, i] = ct * np.cross(p, a) - ct * k * a
        B[3:6, i] = ct * a
    return B


def px4_normalized_mixer(xy, km, ct=6.5) -> np.ndarray:
    """PX4 normalized mixer M (4,4), 열은 [roll, pitch, yaw, thrust(+)]."""
    mix = np.linalg.pinv(px4_effectiveness(xy, km, ct))
    rp = lambda c: np.sqrt(np.sum(mix[:, c] ** 2) / (np.sum(np.abs(mix[:, c]) > 1e-3) / 2.0))
    s_rp = max(rp(0), rp(1))
    s_y = mix[:, 2].max()
    s_t = np.sum(np.abs(mix[:, 5])) / np.sum(np.abs(mix[:, 5]) > 1e-7)
    return np.c_[mix[:, 0] / s_rp, mix[:, 1] / s_rp, mix[:, 2] / s_y, -mix[:, 5] / s_t]


def mixer_from_geometry(geom: RotorGeometry) -> np.ndarray:
    return px4_normalized_mixer(geom.xy, geom.km, geom.ct)


def physical_allocation(xy_phys, kf, km_coef, yaw_sign) -> np.ndarray:
    """A (4,4): [tau_x, tau_y, tau_z, F] = A @ omega^2  (FRD, rotor xy 는 COM 기준)."""
    xy = np.asarray(xy_phys, dtype=float).reshape(-1, 2)
    A = np.zeros((4, len(xy)))
    for i, (px, py) in enumerate(xy):
        A[:, i] = [-py * kf, px * kf, yaw_sign[i] * km_coef, kf]
    return A


def force_allocation(xy, km_ratio, yaw_sign) -> np.ndarray:
    """E (4,4): [tau_x, tau_y, tau_z, F] = E @ f, f = rotor 힘 [N], km_ratio = KM/KF [m]."""
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    return np.vstack([-xy[:, 1], xy[:, 0], np.asarray(yaw_sign, float) * km_ratio, np.ones(len(xy))])


def mix_physical(F, tau, E, f_min, f_max):
    """(F, tau) 에서 E^-1 과 우선순위 desaturation 으로 rotor 힘을 구한다. thrust 와 roll/pitch 를 지키고,
    yaw 를 먼저 줄이며, 이어서 collective 이동, roll/pitch 축소, 마지막 clip 순이다. (f (4,), info) 를 반환한다."""
    Einv = np.linalg.inv(E)
    tau = np.asarray(tau, dtype=float)
    f_rp = Einv @ np.array([tau[0], tau[1], 0.0, F])
    f_y = Einv @ np.array([0.0, 0.0, tau[2], 0.0])
    info = {"yaw_scale": 1.0, "shift": 0.0, "rp_scale": 1.0, "clipped": False}

    def ok(f):
        return np.all(f >= f_min - 1e-12) and np.all(f <= f_max + 1e-12)

    # 1) roll/pitch/thrust 부분: collective 를 옮긴다 (모든 rotor 에 +c 면 thrust +4c, E 의 열 구조)
    if not ok(f_rp):
        lo, hi = f_min - f_rp.min(), f_max - f_rp.max()
        if lo <= hi:
            c = min(max(0.0, lo), hi)
            f_rp = f_rp + c
            info["shift"] = float(c)
        else:   # 들어가지 않으면 평균을 중심으로 roll/pitch 를 줄인다
            mean = f_rp.mean()
            dev = f_rp - mean
            span = (f_max - f_min) / max(dev.max() - dev.min(), 1e-12)
            s = min(1.0, span)
            f_rp = np.clip(mean, f_min, f_max) + s * dev
            info["rp_scale"] = float(s)
    # 2) 들어가는 만큼만 yaw 를 더한다
    s = 1.0
    for i in range(len(f_y)):
        if f_y[i] > 1e-15:
            s = min(s, (f_max - f_rp[i]) / f_y[i])
        elif f_y[i] < -1e-15:
            s = min(s, (f_min - f_rp[i]) / f_y[i])
    s = max(0.0, s)
    info["yaw_scale"] = float(s)
    f = f_rp + s * f_y
    if not ok(f):
        info["clipped"] = True
        f = np.clip(f, f_min, f_max)
    return f, info


# ------------------------------------------------- PX4 ControlAllocationSequentialDesaturation (airmode disabled)
# PX4/src/lib/control_allocation/control_allocation/ControlAllocationSequentialDesaturation.cpp 를 옮긴 것
DESAT_MIN_EFFECTIVENESS = 0.2    # PX4 는 |desaturation_vector(i)| < 0.2f 인 actuator 를 건너뛴다


def _desat_gain(vec, sp, umin, umax):
    k_min, k_max = 0.0, 0.0
    for i in range(len(sp)):
        if abs(vec[i]) < DESAT_MIN_EFFECTIVENESS:
            continue
        if sp[i] < umin[i]:
            k = (umin[i] - sp[i]) / vec[i]
            k_min = min(k_min, k)
            k_max = max(k_max, k)
        if sp[i] > umax[i]:
            k = (umax[i] - sp[i]) / vec[i]
            k_min = min(k_min, k)
            k_max = max(k_max, k)
    return k_min + k_max


def _desaturate(sp, vec, umin, umax, increase_only=False):
    g = _desat_gain(vec, sp, umin, umax)
    if increase_only and g < 0.0:
        return sp
    sp = sp + g * vec
    g = 0.5 * _desat_gain(vec, sp, umin, umax)      # PX4 와 같이 두 번째 단계에는 increase_only 검사가 없다
    return sp + g * vec


def px4_allocate(c4, M, airmode=0, umin=0.0, umax=1.0):
    """u = M c 에 PX4 의 airmode-disabled sequential desaturation 을 적용하고 [umin, umax] 로 clip 한다.
    c4 = [tau_n roll, pitch, yaw, thr_n (+)]. (u (4,), info) 를 반환한다."""
    if airmode != 0:
        raise NotImplementedError("only MC_AIRMODE = 0 (PX4 default) is emulated")
    c4 = np.asarray(c4, dtype=float)
    n = M.shape[0]
    lo, hi = np.full(n, umin), np.full(n, umax)
    thrust_z = -M[:, 3]                      # PX4 THRUST_Z 열 (FRD z, 위로 향한 thrust 가 음수)
    u_lin = M @ c4
    sp = M[:, 0] * c4[0] + M[:, 1] * c4[1] + M[:, 3] * c4[3]
    sp = _desaturate(sp, thrust_z, lo, hi, increase_only=True)      # thrust 는 줄이기만 한다
    sp = _desaturate(sp, M[:, 0], lo, hi)
    sp = _desaturate(sp, M[:, 1], lo, hi)
    # mixYaw
    sp = sp + M[:, 2] * c4[2]
    hi_y = hi + (hi - lo) * MINIMUM_YAW_MARGIN
    sp = _desaturate(sp, M[:, 2], lo, hi_y)
    sp = _desaturate(sp, thrust_z, lo, hi, increase_only=True)
    u = np.clip(sp, umin, umax)
    info = {"saturated": bool(np.any(np.abs(u - u_lin) > 1e-9)), "u_lin": u_lin,
            "motor_sat": (u_lin < umin - 1e-12) | (u_lin > umax + 1e-12)}
    return u, info


def thr_inv(u, fac):
    """상대 추력 u 에서 u = f x^2 + (1-f) x 를 풀어 PX4 output x 를 구한다 (벡터화)."""
    u = np.asarray(u, dtype=float)
    if fac < 1e-6:
        return u.copy() if u.ndim else float(u)
    x = (-(1.0 - fac) + np.sqrt(np.maximum((1.0 - fac) ** 2 + 4.0 * fac * np.maximum(u, 0.0), 0.0))) / (2.0 * fac)
    return x if x.ndim else float(x)


def thr_fwd(x, fac):
    x = np.asarray(x, dtype=float)
    u = fac * x * x + (1.0 - fac) * x
    return u if u.ndim else float(u)
