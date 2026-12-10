from __future__ import annotations

import numpy as np

from common.frames import T_euler, compute_C_exact, compute_J, wrap_pi

from .base import AttitudeController
from .models import gains_file, load_gains

class AttitudeFeedback(AttitudeController) :
    
    """자세 LQR · LQI 의 공통 부분 (output_frame 'euler').

    u_r = -K e + J(Theta) z2dot + C(Theta, Theta_dot) z2 (feedback + feed-forward), e = [wrap(Theta - z1); Theta_dot - z2].
    LQI 는 e 앞에 적분 상태 xi 를 붙인다. tau = W^T u_r 변환은 actuation chain(guidance/actuation.py)이 한다."""

    gains_key = None
    
    def __init__ (self, cfg, veh, dt) :
        super().__init__(cfg,veh,dt)
        
        if self.output_frame != "euler":
            raise ValueError("AttitudeFeedback implements attitude.output_frame 'euler' only")
        
        c = cfg[self.gains_key]
        g = load_gains(gains_file(c["gains_file"],self.dt),dt_expected=self.dt)
        self.K = np.asarray(g["K"], dtype=float)       # (3, 6), 적분기가 있으면 (3, 9)
        self.integral = self.K.shape[1] == 9
        
        self.imax = float(c.get("integral_max", 1.5))
        self.I = np.asarray(veh.inertia, dtype=float)
        designed_for = g["meta"].get("inertia")
        if designed_for is not None and not np.allclose(designed_for, self.I, rtol=1e-6):
            raise ValueError(f"attitude gains were designed for inertia {designed_for}, this vehicle has "
                             f"{self.I.tolist()}: re-run scripts/design_gains.py with this profile")
        self.xi = np.zeros(3)
        
        self._e = np.zeros(self.K.shape[1]) 
        self.last = {}
        
    def error(self,att,ref):
        e_th = wrap_pi(att.euler - ref.theta_d)
        e_dth = att.euler_dot - ref.dtheta_d
        
        return np.concatenate([self.xi,e_th,e_dth]) if self.integral else np.concatenate([e_th,e_dth])
    
    def feedforward(self,att,ref):
        J = compute_J(att.euler,self.I)
        C = compute_C_exact(att.euler,att.euler_dot,self.I)
        u_ff = J @ ref.ddtheta_d  + C @ ref.dtheta_d
        return u_ff
    
    def reset (self,att,ref,trim_body=None):
        self.xi = np.zeros(3)
        if trim_body is not None and self.integral:    # handover 때 -K_i xi = u_trim 이 되도록 적분기를 시작한다
            u_trim = T_euler(att.euler).T @ np.asarray(trim_body, dtype=float)
            self.xi = np.clip(-np.linalg.solve(self.K[:, :3], u_trim), -self.imax, self.imax)

    def compute (self,att,ref,dt):
        e = self.error(att,ref)
        self._e = e
        u_ff = self.feedforward(att,ref);
        u_fb = -self.K @ e
        if self.integral:
            self.xi = np.clip(self.xi + wrap_pi(att.euler - ref.theta_d) * self.dt, -self.imax , self.imax)
        self.last = {"e":e , "u_ff": u_ff }
        
        return u_ff + u_fb
