"""비교군 ADP (HJI/HJB critic + IIR 학습).

연구실 동료의 ADP offboard 코드(docs/reference/singleUAV_offboard_adp.py)를 이 프로젝트의 controller 인터페이스로 옮겼다.
식과 수치는 원본과 같다.
    IIRLaw        dW/dt = -lr rho_bar (rho'W + U),  rho_bar = rho / (1 + rho'rho)^2
    PositionADP   (원본 PositionHJI)  V = W1 |e_p|^2 + W2 |e_v|^2 + W3 e_p.e_v,  u = -R^-1 B'grad V / 2,
                  w* = T^-1 B'grad V / (2 gamma^2),  rho = grad phi (A e + B u + B w*)
    AttitudeADP   (원본 AttitudeHJB)  같은 꼴의 critic, B_bar = [0; J^-1], u_t 를 ut_max 로 자르고 J z2dot + C z2 를 더한다
같은 조건으로 비교하려고 바꾼 것은 두 가지다. 항력 feed-forward(config/position.yaml drag_ff, 다른 제어기와 같다)와
C 행렬(frames.compute_C_exact, attitude.adp.coriolis: ref 면 원본 식)이다. 원본 클래스와 한 스텝씩 같은 값을 내는지는
tests/test_new_controllers.py 가 확인한다. MH-LA 학습법은 옮기지 않았다(원본 기본값이 iir).
"""
from __future__ import annotations

import numpy as np

from common.frames import compute_C, compute_C_exact, compute_J, quat_to_R, wrap_pi
from common.types import AccelCmd

from .base import AttitudeController, PositionController

NOTE = "adp: comparison baseline ported from the ADP offboard reference node"


class IIRLaw:
    def __init__(self, W0, dt, lr):
        self.W = np.asarray(W0, dtype=float).copy()
        self.dt = float(dt)
        self.lr = np.asarray(lr, dtype=float)
        self.xi = 0.0

    def step(self, rho, U):
        psi = np.asarray(rho, dtype=float)
        psi_bar = psi / (1.0 + float(psi @ psi)) ** 2
        xi = float(self.W @ psi) + float(U)
        self.W = self.W - self.dt * self.lr * psi_bar * xi
        self.xi = xi / (1.0 + float(psi @ psi))
        return self.W


def grad_phi(a, b):
    """phi = [|a|^2, |b|^2, a.b] 의 [a; b] 에 대한 Jacobian (3, 6)."""
    z = np.zeros(3)
    return np.vstack([np.hstack([2.0 * a, z]), np.hstack([z, 2.0 * b]), np.hstack([b, a])])


class PositionADP(PositionController):
    name = "adp"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        c = cfg["adp"]
        self.gamma = float(c["gamma"])
        self.Q = np.diag([float(c["Q_pos"])] * 3 + [float(c["Q_vel"])] * 3)
        self.R = float(c["R"]) * np.eye(3)
        self.T = float(c.get("T", 1.0)) * np.eye(3)
        self.A = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), np.zeros((3, 3))]])
        self.B = np.vstack([np.zeros((3, 3)), np.eye(3)])
        self.law = IIRLaw(c["W_init"], self.dt, c["alpha"])
        self.learn = bool(c.get("learn", True))
        d = cfg.get("drag_ff", {})
        self.drag_ff = bool(d.get("enable", True)) and bool(c.get("drag_ff", True))
        self.ff_vel = d.get("velocity", "measured")
        self.Kb_hat = np.diag(np.asarray(self.veh.plant["drag_body"], dtype=float)) * float(d.get("scale", 1.0))
        self._e = np.zeros(6)
        self._w = np.zeros(3)

    @property
    def W(self):
        return self.law.W

    def drag_accel(self, st, ref):
        if not self.drag_ff:
            return np.zeros(3)
        vel = st.v if self.ff_vel == "measured" else ref.v
        R = quat_to_R(st.q)
        return R @ self.Kb_hat @ R.T @ vel / self.veh.mass

    def compute(self, st, ref, dt):
        e = np.concatenate([st.p - ref.p, st.v - ref.v])
        Gphi = grad_phi(e[:3], e[3:])
        Bt_gV = self.B.T @ (Gphi.T @ self.W)
        u = -0.5 * np.linalg.solve(self.R, Bt_gV)
        w = 0.5 / self.gamma ** 2 * np.linalg.solve(self.T, Bt_gV)
        rho = Gphi @ (self.A @ e + self.B @ u + self.B @ w)
        U = float(e @ self.Q @ e + u @ self.R @ u - self.gamma ** 2 * (w @ self.T @ w))
        if self.learn:
            self.law.step(rho, U)
        self._e, self._w = e, w
        a_drag = self.drag_accel(st, ref)
        return AccelCmd(t=st.t, a_cmd=a_drag + ref.a + u, u_fb=u, info={"e": e, "a_drag": a_drag, "W": self.W.copy()})

    def worst_case_w(self, st, ref):
        return self._w

    def diagnostics(self):
        return {"note": NOTE, "W": self.W.tolist()}


class AttitudeADP(AttitudeController):
    name = "adp"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        if self.output_frame != "euler":
            raise ValueError("AttitudeADP implements attitude.output_frame 'euler' only")
        c = cfg["adp"]
        self.I = np.asarray(veh.inertia, dtype=float)
        self.Q_bar = np.diag([float(c["Q_att"])] * 3 + [float(c["Q_om"])] * 3)
        self.R_bar = float(c["R"]) * np.eye(3)
        self.ut_max = float(c["ut_max"])
        self.law = IIRLaw(c["W_init"], self.dt, c["beta"])
        self.learn = bool(c.get("learn", True))
        self.C_fn = compute_C if c.get("coriolis", "exact") == "ref" else compute_C_exact
        self.last = {}

    @property
    def W_bar(self):
        return self.law.W

    def compute(self, att, ref, dt):
        Th, Th_dot = att.euler, att.euler_dot
        e_Th = wrap_pi(Th - ref.theta_d)
        e_Om = Th_dot - ref.dtheta_d
        e_bar = np.hstack([e_Th, e_Om])
        J = compute_J(Th, self.I)
        C = self.C_fn(Th, Th_dot, self.I)
        A_bar = np.block([[np.zeros((3, 3)), np.eye(3)], [np.zeros((3, 3)), -np.linalg.solve(J, C)]])
        B_bar = np.vstack([np.zeros((3, 3)), np.linalg.inv(J)])
        Gphb = grad_phi(e_Th, e_Om)
        u_t = -0.5 * np.linalg.solve(self.R_bar, B_bar.T @ (Gphb.T @ self.W_bar))
        u_t = np.clip(u_t, -self.ut_max, self.ut_max)
        rho = Gphb @ (A_bar @ e_bar + B_bar @ u_t)
        U = float(e_bar @ self.Q_bar @ e_bar + u_t @ self.R_bar @ u_t)
        if self.learn:
            self.law.step(rho, U)
        u_ff = J @ ref.ddtheta_d + C @ ref.dtheta_d
        self.last = {"e": e_bar, "u_ff": u_ff, "W": self.W_bar.copy()}
        return u_t + u_ff

    def diagnostics(self):
        return {"note": NOTE, "W_bar": self.W_bar.tolist()}
