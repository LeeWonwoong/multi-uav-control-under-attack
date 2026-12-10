"""위치 SMC + DOB.

모델 (피드포워드를 뺀 오차 식):   e_p_dot = e_v,   e_v_dot = u + d        d = 공격 w + 모델 오차
    미끄럼 변수      s = e_v + lam e_p                        s = 0 위에서는 e_p_dot = -lam e_p (지수 수렴)
    외란 추정        d_hat (controllers/dob.py, x = v, u = a_r + u_fb 로 돌린다. x = e_v, u = u_fb 와 같은 식)
    제어            u = -lam e_v - k s - eta sat(s / phi) - d_hat
    닫힌 식          s_dot = -k s - eta sat(s / phi) + (d - d_hat)
DOB 가 외란의 느린 부분을 지우므로 스위칭 이득 eta 는 남은 추정 오차 |d - d_hat| 만 덮으면 된다.
sat 은 경계층(폭 phi)으로 chattering 을 막는다. 오차, 항력 FF, a_cmd = u_ff + u_fb 구성은 LinearFeedback 과 같다.
"""
from __future__ import annotations

import numpy as np

from common.frames import quat_to_R
from common.types import AccelCmd, Ref, State

from .base import PositionController
from .dob import DisturbanceObserver, InnerLoopModel


def sat(x):
    return np.clip(x, -1.0, 1.0)


class PositionSMC(PositionController):
    name = "smc"

    def __init__(self, cfg, veh, dt):
        super().__init__(cfg, veh, dt)
        c = cfg["smc"]
        self.lam = np.asarray(c["lambda"], float)        # 미끄럼면 기울기 [1/s]
        self.k = np.asarray(c["k"], float)               # 도달 이득 [1/s]
        self.eta = np.asarray(c["eta"], float)           # 스위칭 이득 [m/s^2]
        self.phi = np.asarray(c["phi"], float)           # 경계층 폭 [m/s]
        b = c.get("dob", {})
        self.use_dob = bool(b.get("enable", True))
        self.dob = DisturbanceObserver(b.get("l", 4.0), self.dt, b.get("d_max", 3.0), tau_in=b.get("tau_in", 0.0))

        d = cfg.get("drag_ff", {})
        self.drag_ff = bool(d.get("enable", True))
        self.ff_vel = d.get("velocity", "measured")
        self.Kb_hat = np.diag(np.asarray(self.veh.plant["drag_body"], dtype=float)) * float(d.get("scale", 1.0))
        self.gate = float(b.get("gate", np.inf))         # |s| 가 이보다 크면(접근 중) DOB 를 멈춘다 [m/s]
        mdl = b.get("inner_model")                       # 자세 루프 모델 (없으면 명령이 바로 가속이 된다고 본다)
        self.inner = InnerLoopModel(mdl["r"], mdl["h0"], self.dt) if mdl else None
        self._sat = False                                # 지난 스텝에 명령이 포화했는가
        self.acc_max = float(cfg["limits"]["acc_max"])   # actuation chain 이 자르는 a_cmd 노름 상한 (flight/pipeline.py)
        self._e = np.zeros(6)
        self.s = np.zeros(3)
        self.d_hat = np.zeros(3)
        # 선택: u_fb 에 1차 저역 필터 (차단 u_lpf_hz [Hz], 0 이면 끔). 실기 센서 잡음으로 명령이 거칠 때 쓴다.
        # DOB 모델 입력도 필터를 거쳐 실제로 나간 명령을 쓴다.
        fc = float(c.get("u_lpf_hz", 0.0) or 0.0)
        self.u_alpha = 1.0 - np.exp(-2.0 * np.pi * fc * self.dt) if fc > 0.0 else 1.0
        self.u_f = None

    def reset(self, st: State, ref: Ref):
        self.u_f = None
        self.dob.reset(st.v)
        if self.inner:
            self.inner.reset()
        self.d_hat = np.zeros(3)
        self._sat = False

    def error(self, st: State, ref: Ref):
        return np.concatenate([st.p - ref.p, st.v - ref.v])

    def drag_accel(self, st: State, ref: Ref):
        if not self.drag_ff:
            return np.zeros(3)
        vel = st.v if self.ff_vel == "measured" else ref.v
        R = quat_to_R(st.q)
        return R @ self.Kb_hat @ R.T @ vel / self.veh.mass

    def compute(self, st: State, ref: Ref, dt):
        e = self.error(st, ref)
        self._e = e
        e_p, e_v = e[:3], e[3:]
        self.s = e_v + self.lam * e_p
        hold = (np.abs(self.s) > self.gate) | self._sat   # 접근 중이거나 포화했으면 추정을 멈춘다
        self.d_hat = self.dob.update(st.v, hold) if self.use_dob else np.zeros(3)
        u_fb = -self.lam * e_v - self.k * self.s - self.eta * sat(self.s / self.phi) - self.d_hat
        if self.u_alpha < 1.0:                           # 선택: 거친 명령을 부드럽게 (기본 꺼짐)
            self.u_f = u_fb.copy() if self.u_f is None else self.u_f + self.u_alpha * (u_fb - self.u_f)
            u_fb = self.u_f.copy()
        a_drag = self.drag_accel(st, ref)
        u_ff = a_drag + ref.a
        a_cmd = u_ff + u_fb
        n = float(np.linalg.norm(a_cmd))
        self._sat = n > self.acc_max
        if self._sat:                             # 포화: 실제로 나갈 크기로 줄이고, DOB 에도 그 값을 알린다
            a_cmd = a_cmd * (self.acc_max / n)
            u_fb = a_cmd - u_ff
        a_model = a_cmd - a_drag                         # 모델: v_dot = (a_r + u_fb) + d  (항력은 FF 가 지운다)
        self.dob.set_input(self.inner.step(a_model) if self.inner else a_model)
        return AccelCmd(t=st.t, a_cmd=a_cmd, u_fb=u_fb,
                        info={"e": e, "a_drag": a_drag, "s": self.s.copy(), "d_hat": self.d_hat.copy()})

    def diagnostics(self):
        return {"s": self.s.tolist(), "d_hat": self.d_hat.tolist(), "dob": self.use_dob}
