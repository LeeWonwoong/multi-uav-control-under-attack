from __future__ import annotations

import numpy as np

from common.frames import quat_to_R
from common.types import AccelCmd, Ref, State

from .base import PositionController
from .models import gains_file, load_gains


class LinearFeedback(PositionController):
    """LQR · LQI · H∞ 위치 제어기의 공통 부분: a_cmd = a_r + a_drag − K e.

    gain 파일 읽기, 오차 e 구성, 위치 오차 적분기(LQI), drag feed-forward 를 맡는다. 하위 클래스는 gains_key 로
    gain 블록만 고른다(H∞ 는 최악 공격 gain L 도 읽는다). veh 는 common.params.vehicle_params 가 만든 VehicleParams 다.
    """

    gains_key = None  # 하위 클래스가 "lqr" | "lqi" | "hinf" 로 정한다

    def __init__ (self,cfg,veh,dt):
        super().__init__(cfg, veh, dt)
        c = cfg[self.gains_key]
        g = load_gains(gains_file(c["gains_file"],self.dt),dt_expected = self.dt)  # 루프 주기 dt 로 설계한 gain 파일
        self.K = np.asarray(g["K"], dtype=float)       # (3, 6), 적분기가 있으면 (3, 9)
        self.integral = self.K.shape[1] == 9
        self.imax = float(c.get("integral_max", 2.0))

        # LQI 적분 상태 ξ = ∫ e_p dt
        self.xi = np.zeros(3)

        d = cfg.get("drag_ff", {})
        self.drag_ff = bool(d.get("enable", True))
        self.ff_vel = d.get("velocity", "measured")
        self.Kb_hat = np.diag(np.asarray(self.veh.plant["drag_body"], dtype=float)) * float(d.get("scale", 1.0))  # body 항력 계수 [N/(m/s)]
        self._e = np.zeros(self.K.shape[1])
        self._load_extra(g)

    def _load_extra(self, g):                          # PositionHinf 가 L 을 읽는다
        pass

    def reset(self, st:State, ref:Ref):
        self.xi = np.zeros(3)

    def error(self, st:State, ref:Ref):
        e_p = st.p - ref.p
        e_v = st.v - ref.v
        return np.concatenate([self.xi, e_p,e_v]) if self.integral else np.concatenate([e_p,e_v])

    def correction(self, e, st, ref):                  # 기본 0, 하위 클래스가 덧붙일 항
        return 0.0
    
    def drag_accel(self,st:State, ref:Ref):
        """body 항력 −R K_b R^T v 를 상쇄하는 가속 R K_b R^T v / m (3,) [m/s^2] NED."""
        if not self.drag_ff:
            return np.zeros(3)
        vel = st.v if self.ff_vel == "measured" else ref.v  # velocity: measured 면 추정 속도, 아니면 기준 속도
        
        R = quat_to_R(st.q)
        return R @ self.Kb_hat @ R.T @ vel /self.veh.mass
    
    def compute(self,st:State,ref:Ref, dt):
        e = self.error(st,ref)
        self._e = e  # PositionHinf.worst_case_w 가 쓰는 마지막 오차
        u_fb = -self.K @ e + self.correction(e,st,ref)
        a_drag = self.drag_accel(st,ref)
        if self.integral:                              # 위치 오차를 forward Euler 로 적분하고 ±integral_max 로 제한
            self.xi = np.clip(self.xi + (st.p - ref.p) * self.dt, -self.imax, self.imax)
        u_ff = a_drag + ref.a 
        return AccelCmd(t=st.t, a_cmd= u_ff + u_fb, u_fb = u_fb, info={"e":e, "a_drag":a_drag})
