"""배선 확인용 cascaded PD 제어기 (설계 대상 제어기가 아니다).

reference, attack, 역산, TD, actuation chain, 정규화, plant, runner, logging 이 끝까지 이어지는지 확인하는 데 쓴다.
gain 은 config/position.yaml, config/attitude.yaml 의 baseline_pd 블록.
"""
from __future__ import annotations

import numpy as np

from common.frames import T_euler, compute_C, compute_C_exact, compute_J, euler_rates_to_body, wrap_pi
from common.types import AccelCmd

from .base import AttitudeController, PositionController

NOTE = "baseline_pd: harness check controller, not one of the compared designs"


class BaselinePositionPD(PositionController):
    """a_cmd = a_r - Kp (p - p_r) - Kd (v - v_r), 중력 제외."""
    name = "baseline_pd"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        g = cfg["baseline_pd"]
        self.kp = np.array([g["kp_xy"], g["kp_xy"], g["kp_z"]], dtype=float)
        self.kd = np.array([g["kd_xy"], g["kd_xy"], g["kd_z"]], dtype=float)

    def compute(self, st, ref, dt):
        ep = st.p - ref.p
        ev = st.v - ref.v
        u_fb = -self.kp * ep - self.kd * ev
        return AccelCmd(t=st.t, a_cmd=ref.a + u_fb, u_fb=u_fb, info={"e": np.r_[ep, ev]})

    def diagnostics(self):
        return {"note": NOTE, "kp": self.kp.tolist(), "kd": self.kd.tolist()}


class BaselineAttitudePD(AttitudeController):
    """output_frame 'euler':  u_r = J(Th)(z2dot - kp e - kd edot - ki int e) + C(Th, Th_dot) z2,
                              e = wrap(Th - Th_ref), edot = Th_dot - z2,  kp = wn^2, kd = 2 zeta wn
       output_frame 'body' :  omega_d, omegadot_d = euler_rates_to_body(Th_ref, z2, z2dot)
                              tau = I (omegadot_d - kp T(Th) e - kd (omega - omega_d) - T ki int e) + omega x I omega
       ki (기본 0) 는 일정한 토크 offset(실기 COM, K)이 있는 plant 용 선택 trim 적분기다."""
    name = "baseline_pd"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        g = cfg["baseline_pd"]
        wn = np.asarray(g["omega_n"], dtype=float)
        z = np.asarray(g["zeta"], dtype=float)
        self.kp = wn * wn
        self.kd = 2.0 * z * wn
        self.ki = np.asarray(g.get("ki", [0.0, 0.0, 0.0]), dtype=float)        # 선택 trim 적분기 gain
        self.i_max = np.asarray(g.get("i_max", [0.0, 0.0, 0.0]), dtype=float)  # ki ∫e 의 상한 [rad/s^2]
        self.I = np.asarray(veh.inertia, dtype=float)
        self.coriolis = str(g.get("coriolis", "exact"))
        self._C = compute_C_exact if self.coriolis == "exact" else compute_C
        self.ie = np.zeros(3)
        self.last = {}

    def reset(self, att, ref, trim_body=None):
        """trim 적분기를 0 으로 둔다. ki > 0 이고 trim_body 가 있으면 적분기 토크가 trim_body 와 같도록 시작한다."""
        self.ie = np.zeros(3)
        if trim_body is None or not np.any(self.ki):
            return
        trim = np.asarray(trim_body, dtype=float)
        T = T_euler(att.euler)
        if self.output_frame == "euler":       # 적분기 토크 = -W^T J vi 이므로 vi = -J^-1 T^T trim
            vi = -np.linalg.solve(compute_J(att.euler, self.I), T.T @ trim)
        else:                                  # 적분기 토크 = -I (T vi) 이므로 vi = -T^-1 (trim / I)
            vi = -np.linalg.solve(T, trim / self.I)
        lim = np.where(self.ki > 0, self.i_max / np.maximum(self.ki, 1e-12), 0.0)
        self.ie = np.clip(np.where(self.ki > 0, vi / np.maximum(self.ki, 1e-12), 0.0), -lim, lim)

    def _integral(self, e, dt):
        if not np.any(self.ki):
            return np.zeros(3)
        self.ie = self.ie + e * dt
        lim = np.where(self.ki > 0, self.i_max / np.maximum(self.ki, 1e-12), 0.0)
        self.ie = np.clip(self.ie, -lim, lim)
        return self.ki * self.ie

    def compute(self, att, ref, dt):
        Th, dTh = att.euler, att.euler_dot
        e = wrap_pi(Th - ref.theta_d)
        vi = self._integral(e, dt)
        if self.output_frame == "euler":
            ed = dTh - ref.dtheta_d
            J = compute_J(Th, self.I)
            C = self._C(Th, dTh, self.I)
            u_ff = J @ ref.ddtheta_d + C @ ref.dtheta_d
            u = J @ (ref.ddtheta_d - self.kp * e - self.kd * ed - vi) + C @ ref.dtheta_d
            self.last = {"e": e, "u_ff": u_ff}
            return u
        om = att.omega
        om_d, omd_d = euler_rates_to_body(ref.theta_d, ref.dtheta_d, ref.ddtheta_d)
        T = T_euler(Th)
        tau = self.I * (omd_d - self.kp * (T @ e) - self.kd * (om - om_d) - T @ vi) + np.cross(om, self.I * om)
        self.last = {"e": e, "u_ff": self.I * omd_d}
        return tau

    def diagnostics(self):
        return {"note": NOTE, "kp": self.kp.tolist(), "kd": self.kd.tolist(), "frame": self.output_frame}
