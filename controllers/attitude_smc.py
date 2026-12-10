"""자세 SMC + DOB (output_frame 'euler').

모델             J(Theta) Theta_ddot + C(Theta, Theta_dot) Theta_dot = u_r + J d,   d [rad/s^2]
    오차            e = wrap(Theta - z1),   e_dot = Theta_dot - z2
    미끄럼 변수      s = e_dot + Lam e
    외란 추정        d_hat [rad/s^2] (controllers/dob.py, x = Theta_dot, u = J^-1 (u_r - C Theta_dot))
    제어            u_r = J z2dot + C z2                               피드포워드 (AttitudeFeedback 과 같다)
                        - J (Lam e_dot + K s + eta sat(s / phi) + d_hat)   피드백
    닫힌 식          s_dot = -K s - eta sat(s / phi) + (d - d_hat) - J^-1 C e_dot   (마지막 항은 섭동으로 둔다)
tau = W^T u_r 변환은 actuation chain(guidance/actuation.py)이 한다.
"""
from __future__ import annotations

import numpy as np

from common.frames import compute_C_exact, compute_J, wrap_pi

from .base import AttitudeController
from .dob import DisturbanceObserver
from .position_smc import sat


class AttitudeSMC(AttitudeController):
    name = "smc"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        if self.output_frame != "euler":
            raise ValueError("AttitudeSMC implements attitude.output_frame 'euler' only")
        c = cfg["smc"]
        self.lam = np.asarray(c["lambda"], float)        # 미끄럼면 기울기 [1/s]
        self.k = np.asarray(c["k"], float)               # 도달 이득 [1/s]
        self.eta = np.asarray(c["eta"], float)           # 스위칭 이득 [rad/s^2]
        self.phi = np.asarray(c["phi"], float)           # 경계층 폭 [rad/s]
        b = c.get("dob", {})
        self.use_dob = bool(b.get("enable", True))
        self.dob = DisturbanceObserver(b.get("l", 10.0), self.dt, b.get("d_max", [2.0, 2.0, 0.1]))
        self.I = np.asarray(veh.inertia, dtype=float)
        self._e = np.zeros(6)
        self.s = np.zeros(3)
        self.d_hat = np.zeros(3)
        self.last = {}

    def error(self, att, ref):
        return np.concatenate([wrap_pi(att.euler - ref.theta_d), att.euler_dot - ref.dtheta_d])

    def feedforward(self, att, ref, J, C):
        return J @ ref.ddtheta_d + C @ ref.dtheta_d

    def reset(self, att, ref, trim_body=None):
        self.dob.reset(att.euler_dot)
        self.d_hat = np.zeros(3)

    def compute(self, att, ref, dt):
        e = self.error(att, ref)
        self._e = e
        e_th, e_dth = e[:3], e[3:]
        J = compute_J(att.euler, self.I)
        C = compute_C_exact(att.euler, att.euler_dot, self.I)
        self.s = e_dth + self.lam * e_th
        self.d_hat = self.dob.update(att.euler_dot) if self.use_dob else np.zeros(3)
        u_ff = self.feedforward(att, ref, J, C)
        u_fb = -J @ (self.lam * e_dth + self.k * self.s + self.eta * sat(self.s / self.phi) + self.d_hat)
        u_r = u_ff + u_fb
        self.dob.set_input(np.linalg.solve(J, u_r - C @ att.euler_dot))   # 모델이 예상하는 각가속
        self.last = {"e": e, "u_ff": u_ff, "s": self.s.copy(), "d_hat": self.d_hat.copy()}
        return u_r

    def diagnostics(self):
        return {"s": self.s.tolist(), "d_hat": self.d_hat.tolist(), "dob": self.use_dob}
