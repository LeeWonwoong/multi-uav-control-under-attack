"""가속도에서 (thrust, attitude) 로의 역산, NED. 참고 구현 docs/reference/singleUAV_offboard_adp.py 의 accel_to_attitude 를 옮겼다.

중력 규칙: position controller 는 중력을 뺀 NED 운동학 가속도 a_cmd 를 낸다. 중력은 여기서만 더한다.
specific force (ENU) ue = [a_E, a_N, -a_D + g],  n = ||ue||.
    roll  = asin((ue0 S_psi - ue1 C_psi)/n),   pitch = -atan2(ue0 C_psi + ue1 S_psi, ue2),   psi = pi/2 - yaw_ned
    thr   = u_h * n / g   (정규화 thrust),   F = m * n  [N]
"""
from __future__ import annotations

import math

import numpy as np

from common.frames import euler_to_R
from common.types import GuidanceOut


# 크기(norm)만 줄이고 clip 여부 플래그도 반환한다
def clip_acc(a, acc_max):
    a = np.asarray(a, dtype=float)
    n = float(np.linalg.norm(a))
    if n > acc_max:
        return a * (acc_max / n), True
    return a.copy(), False


def _require_finite(a_ned, yaw_ned):
    a = np.asarray(a_ned, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)) or not math.isfinite(float(yaw_ned)):
        # Python min()/max() clamp 은 NaN 이 오면 NaN 이 아닌 쪽 한계를 돌려주므로, NaN 이 포화 명령(35 deg, thr_max)으로
        # 바뀌어 뒤의 NaN 검사에 걸리지 않는다. 그래서 여기서 바로 예외를 낸다(node 에서는 compute-error trip).
        raise FloatingPointError(f"inversion input not finite: a={a!r}, yaw={yaw_ned!r}")
    return a


# 참고 구현과 같은 식. g 는 veh.g 에서 읽고, F 와 clip 플래그도 반환한다. 유한하지 않은 입력은 예외,
# clamp 은 np.clip 이라 NaN 이 한계값으로 바뀌지 않고 그대로 전파된다.
def accel_to_attitude(a_ned, yaw_ned, veh, tilt_max_deg, thr_min, thr_max):
    """NED 가속도 명령(중력 제외) 에서 (theta_d (3,), thr, F [N], flags) 를 구한다.
    a_ned 나 yaw 가 유한하지 않으면 FloatingPointError."""
    a_ned = _require_finite(a_ned, yaw_ned)
    g = veh.g
    ue = np.array([a_ned[1], a_ned[0], -a_ned[2] + g])
    n = float(np.linalg.norm(ue))
    flags = {"tilt_clip_roll": False, "tilt_clip_pitch": False, "thr_clip": False, "degenerate": False}
    if n < 1e-6:
        flags["degenerate"] = True
        return np.array([0.0, 0.0, yaw_ned]), veh.hover_thrust, 0.0, flags
    psi = math.pi / 2.0 - yaw_ned
    sx = (ue[0] * math.sin(psi) - ue[1] * math.cos(psi)) / n
    thx = math.asin(float(np.clip(sx, -1.0, 1.0)))
    thy = math.atan2(ue[0] * math.cos(psi) + ue[1] * math.sin(psi), ue[2])
    lim = math.radians(tilt_max_deg)
    if abs(thx) > lim:
        flags["tilt_clip_roll"] = True
    if abs(thy) > lim:
        flags["tilt_clip_pitch"] = True
    thx = float(np.clip(thx, -lim, lim))
    thy = float(np.clip(thy, -lim, lim))
    thr = veh.hover_thrust * n / g
    if thr < thr_min or thr > thr_max:
        flags["thr_clip"] = True
    thr = float(np.clip(thr, thr_min, thr_max))
    return np.array([thx, -thy, yaw_ned]), thr, veh.mass * n, flags


def attitude_to_accel(F, euler, m, g):
    """역사상: a = g e3 - (F/m) R(euler) e3   (NED, 결과는 중력을 뺀 가속도 의미)."""
    R = euler_to_R(euler)
    return np.array([0.0, 0.0, g]) - (F / m) * R[:, 2]


def _roll_pitch_of_n(n, psi_ned):
    """n = g e3 - a_bar (NED) 에서 clip 없이 roll/pitch 를 구한다 (jacobian 보조)."""
    ue = np.array([-n[1], -n[0], n[2]])
    N = float(np.linalg.norm(ue))
    pe = math.pi / 2.0 - psi_ned
    s = (ue[0] * math.sin(pe) - ue[1] * math.cos(pe)) / N
    return np.array([math.asin(max(-1.0, min(1.0, s))),
                     -math.atan2(ue[0] * math.cos(pe) + ue[1] * math.sin(pe), ue[2])])


def inversion_jacobian(n, psi):
    """n = g e3 - a_bar (NED) 일 때 해석적 d(roll, pitch)/dn (2,3) 와 d(roll, pitch)/dpsi (2,).
    analytic 미분기 (docs/CMD_FILTER.md §3-4) 가 쓴다. 시험에서 유한 차분과 비교해 확인한다."""
    n = np.asarray(n, dtype=float)
    ue = np.array([-n[1], -n[0], n[2]])
    dUe_dn = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    N = float(np.linalg.norm(ue))
    pe = math.pi / 2.0 - psi
    sp, cp = math.sin(pe), math.cos(pe)
    num = ue[0] * sp - ue[1] * cp
    s = num / N
    ds_due = (np.array([sp, -cp, 0.0]) - s * ue / N) / N
    ds_dpe = (ue[0] * cp + ue[1] * sp) / N
    droll = 1.0 / math.sqrt(max(1e-12, 1.0 - s * s))
    A = ue[0] * cp + ue[1] * sp
    B = ue[2]
    dA_due = np.array([cp, sp, 0.0])
    dB_due = np.array([0.0, 0.0, 1.0])
    dA_dpe = -ue[0] * sp + ue[1] * cp
    den = A * A + B * B
    dq_due = (B * dA_due - A * dB_due) / den
    dq_dpe = (B * dA_dpe) / den
    d_due = np.vstack([droll * ds_due, -dq_due])
    d_dpe = np.array([droll * ds_dpe, -dq_dpe])
    return d_due @ dUe_dn, -d_dpe          # dpe/dpsi = -1


def build_guidance(t, a_bar, yaw, veh, pos_cfg) -> GuidanceOut:
    """position tick 에서 attack injector 다음 단계: |a_bar| 를 clip 한 뒤 역산한다.
    a_bar / yaw 가 유한하지 않으면 FloatingPointError. clip 전에 검사한다: clip_acc 도 NaN 을 그대로 두지만
    wiring A 는 a_lim 을 보내므로 유한하지 않은 값이 여기를 지나가면 안 된다."""
    lim = pos_cfg["limits"]
    _require_finite(a_bar, yaw)
    a_lim, acc_clip = clip_acc(a_bar, lim["acc_max"])
    th, thr, F, flags = accel_to_attitude(a_lim, yaw, veh, lim["tilt_max_deg"],
                                          veh.norm["thr_min"], veh.norm["thr_max"])
    flags["acc_clip"] = acc_clip
    return GuidanceOut(t=float(t), a_bar=np.asarray(a_bar, float).copy(), a_lim=a_lim, theta_d=th, F=float(F),
                       thr=float(thr), yaw=float(yaw), flags=flags)
