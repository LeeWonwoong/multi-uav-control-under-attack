"""numpy plant 용 PX4 inner loop 모사 (wiring A 'acc', handover 구간 'att', 'pos' hold).

근사 (numpy 전용):
  * PX4 loop 를 모두 plant step 마다 돌린다 (실제 PX4 는 rate loop 를 IMU 주기, position 을 EKF 주기로 돈다).
  * hover thrust 는 plant 기체의 hover_thrust 로 둔다 (수렴한 hover-thrust estimator, MPC_USE_HTE 대신).
  * D 항은 plant 각가속도를 유한 차분으로 쓴다 (PX4 D-term LPF 없음).
옮긴 PX4 로직:
  position/velocity  src/modules/mc_pos_control/PositionControl/PositionControl.cpp
  thrust 에서 attitude  ControlMath::bodyzToAttitude (body z = -thrust 방향, yaw)
  attitude P         src/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp (yaw weight)
  rate PID           src/lib/rate_control/rate_control.cpp (i_factor, integrator clamp)
"""
from __future__ import annotations

import math

import numpy as np

from common.frames import quat_conj, quat_mul, quat_to_R, R_to_quat

G_PX4 = 9.80665   # PX4 CONSTANTS_ONE_G (모사하는 펌웨어의 상수)


def _quat_between(a, b):
    """단위 벡터 a 를 b 로 돌리는 최단 호 quaternion (PX4 matrix::Quaternion(src, dst))."""
    c = np.cross(a, b)
    d = float(a @ b)
    if np.linalg.norm(c) < 1e-9 and d < 0.0:
        ax = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0.0, 1.0, 0.0])
        ax = ax / np.linalg.norm(ax)
        return np.array([0.0, ax[0], ax[1], ax[2]])
    q = np.array([1.0 + d, c[0], c[1], c[2]])
    return q / np.linalg.norm(q)


def _canonical(q):
    return q if q[0] >= 0.0 else -q


def bodyz_to_quat(body_z, yaw):
    """ControlMath::bodyzToAttitude. z 축 = body_z (NED), x 축은 yaw 방향."""
    z = body_z / np.linalg.norm(body_z)
    y_c = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    x = np.cross(y_c, z)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return R_to_quat(np.column_stack([x, y, z]))


class Px4InnerEmu:
    def __init__(self, veh_plant):
        p = veh_plant.px4_params
        self.hover = float(veh_plant.hover_thrust)
        self.att_p = np.array([p["MC_ROLL_P"], p["MC_PITCH_P"], p["MC_YAW_P"]], dtype=float)
        self.yaw_w = min(max(float(p["MC_YAW_WEIGHT"]), 0.0), 1.0)
        if self.yaw_w > 1e-4:
            self.att_p[2] /= self.yaw_w
        k = np.array([p["MC_ROLLRATE_K"], p["MC_PITCHRATE_K"], p["MC_YAWRATE_K"]], dtype=float)
        self.rp = k * np.array([p["MC_ROLLRATE_P"], p["MC_PITCHRATE_P"], p["MC_YAWRATE_P"]], dtype=float)
        self.ri = k * np.array([p["MC_ROLLRATE_I"], p["MC_PITCHRATE_I"], p["MC_YAWRATE_I"]], dtype=float)
        self.rd = k * np.array([p["MC_ROLLRATE_D"], p["MC_PITCHRATE_D"], p["MC_YAWRATE_D"]], dtype=float)
        self.int_lim = float(p["MC_RR_INT_LIM"])
        self.rate_max = np.radians(np.asarray(p["rate_max_deg"], dtype=float))
        self.decouple = bool(int(p["MPC_ACC_DECOUPLE"]))
        self.tilt = math.radians(float(p["MPC_TILTMAX_AIR_deg"]))
        self.thr_min, self.thr_max = float(p["MPC_THR_MIN"]), float(p["MPC_THR_MAX"])
        self.xy_marg = float(p["MPC_THR_XY_MARG"])
        self.pos_p = np.array([p["MPC_XY_P"], p["MPC_XY_P"], p["MPC_Z_P"]], dtype=float)
        self.vel_p = np.array([p["MPC_XY_VEL_P_ACC"], p["MPC_XY_VEL_P_ACC"], p["MPC_Z_VEL_P_ACC"]], dtype=float)
        self.vel_i = np.array([p["MPC_XY_VEL_I_ACC"], p["MPC_XY_VEL_I_ACC"], p["MPC_Z_VEL_I_ACC"]], dtype=float)
        self.vel_d = np.array([p["MPC_XY_VEL_D_ACC"], p["MPC_XY_VEL_D_ACC"], p["MPC_Z_VEL_D_ACC"]], dtype=float)
        self.reset()

    def reset(self):
        self.rate_int = np.zeros(3)
        self.vel_int = np.zeros(3)
        self.om_prev = None
        self.v_prev = None

    # ---- PositionControl (가속도 부분과 thrust 한계)
    def acc_to_thrust(self, acc_sp):
        acc_sp = np.asarray(acc_sp, dtype=float)
        z_sf = -G_PX4 + (0.0 if self.decouple else acc_sp[2])
        body_z = np.array([-acc_sp[0], -acc_sp[1], -z_sf])
        body_z = body_z / np.linalg.norm(body_z)
        ang = math.acos(max(-1.0, min(1.0, body_z[2])))
        if ang > self.tilt:                        # ControlMath::limitTilt
            rej = body_z - body_z[2] * np.array([0.0, 0.0, 1.0])
            rej = rej / max(np.linalg.norm(rej), 1e-12)
            body_z = math.cos(self.tilt) * np.array([0.0, 0.0, 1.0]) + math.sin(self.tilt) * rej
        thrust_ned_z = acc_sp[2] * (self.hover / G_PX4) - self.hover
        coll = min(thrust_ned_z / body_z[2], -self.thr_min)
        thr = body_z * coll
        # 수직 우선, 수평 여유 MPC_THR_XY_MARG 는 남긴다
        xy = np.linalg.norm(thr[:2])
        z_max2 = self.thr_max ** 2 - min(xy, self.xy_marg) ** 2
        thr[2] = max(thr[2], -math.sqrt(max(z_max2, 0.0)))
        xy_max2 = self.thr_max ** 2 - thr[2] ** 2
        xy_max = math.sqrt(xy_max2) if xy_max2 > 0.0 else 0.0
        if xy > xy_max:
            thr[:2] = thr[:2] / xy * xy_max
        return thr

    def pos_to_acc(self, p_sp, p, v, v_ff, a_ff, dt):
        vel_sp = (np.asarray(p_sp, float) - p) * self.pos_p + (np.zeros(3) if v_ff is None else np.asarray(v_ff, float))
        v_dot = np.zeros(3) if self.v_prev is None else (v - self.v_prev) / dt
        self.v_prev = v.copy()
        err = vel_sp - v
        acc = err * self.vel_p + self.vel_int - v_dot * self.vel_d
        if a_ff is not None:
            acc = acc + np.asarray(a_ff, float)
        self.vel_int = self.vel_int + err * self.vel_i * dt
        self.vel_int[2] = min(max(self.vel_int[2], -G_PX4), G_PX4)
        return acc

    # ---- AttitudeControl::update
    def att_rate_sp(self, q, qd):
        e_z = quat_to_R(q)[:, 2]
        e_z_d = quat_to_R(qd)[:, 2]
        qd_red = _quat_between(e_z, e_z_d)
        if abs(qd_red[1]) > 1 - 1e-5 or abs(qd_red[2]) > 1 - 1e-5:
            qd_red = qd.copy()
        else:
            qd_red = quat_mul(qd_red, q)
        q_dyaw = _canonical(quat_mul(quat_conj(qd_red), qd))
        w0 = min(max(q_dyaw[0], -1.0), 1.0)
        w3 = min(max(q_dyaw[3], -1.0), 1.0)
        qd_mix = quat_mul(qd_red, np.array([math.cos(self.yaw_w * math.acos(w0)), 0.0, 0.0,
                                            math.sin(self.yaw_w * math.asin(w3))]))
        qe = _canonical(quat_mul(quat_conj(q), qd_mix))
        rate_sp = 2.0 * qe[1:] * self.att_p
        return np.clip(rate_sp, -self.rate_max, self.rate_max)

    # ---- RateControl::update
    def rate_torque(self, rate_sp, om, dt):
        om_dot = np.zeros(3) if self.om_prev is None else (om - self.om_prev) / dt
        self.om_prev = om.copy()
        err = rate_sp - om
        tq = self.rp * err + self.rate_int - self.rd * om_dot
        i_f = np.maximum(0.0, 1.0 - (err / math.radians(400.0)) ** 2)
        self.rate_int = np.clip(self.rate_int + i_f * self.ri * err * dt, -self.int_lim, self.int_lim)
        return tq

    def __call__(self, cmd, q, om, p, v, dt):
        """cmd: kind 가 'pos' | 'acc' | 'att' 인 plant.quad.ActuatorInput. (tau_n (3,), thr_n) 을 돌려준다."""
        if cmd.kind == "att":
            qd = np.asarray(cmd.q_d, dtype=float)
            thr_n = float(cmd.thr_att)
        else:
            if cmd.kind == "pos":
                acc = self.pos_to_acc(cmd.p_sp, p, v, cmd.v_sp, cmd.a_ff, dt)
            elif cmd.kind == "acc":
                acc = np.asarray(cmd.acc_sp, dtype=float)
            else:
                raise ValueError(f"Px4InnerEmu: unsupported kind {cmd.kind!r}")
            thr = self.acc_to_thrust(acc)
            n = float(np.linalg.norm(thr))
            qd = bodyz_to_quat(-thr / max(n, 1e-9), float(cmd.yaw_sp))
            thr_n = n
        rate_sp = self.att_rate_sp(np.asarray(q, float), qd)
        tau_n = self.rate_torque(rate_sp, np.asarray(om, float), dt)
        return np.clip(tau_n, -1.0, 1.0), float(np.clip(thr_n, 0.0, 1.0))
