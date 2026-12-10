"""position loop 가 되먹임하는 속도를 저주파에서 EKF position 과 일치하도록 맞춘다.

    v_fb = v_hat + LPF_fc( dp_hat/dt - v_hat )        선택한 축에서 (기본 N, E)

이유: 실기 수준의 IMU 잡음에 optical flow 가 없으면(Isaac) PX4 EKF2 의 수평 속도 추정에 느린 오차
(Isaac 참값 대비 0.1 Hz 아래에서 5-20 cm/s)가 생기고, 같은 오차가 position 추정에는 없다. PD 꼴 위치 법칙
Kp e_p + Kd e_v 는 그러면 e_p = -(Kd/Kp) dv 에 머문다(H-inf 50 Hz 는 Kd/Kp = 1.83 s 라 20-50 cm).
fc 위에서는 EKF 속도를 그대로(매끄러움), fc 아래에서는 EKF position 의 미분(제어기가 맞추는 position 과 일치)을 쓴다.
튐(EKF position reset, 오래된 sample)은 건너뛴다. innovation 이 jump_mps 를 넘으면 무시하고, 미분은 새 position
sample 두 개(PX4 stamp 기준) 사이에서만 구한다.

node / runner 의 상태 전처리이며 제어기의 일부가 아니다. config/position.yaml vel_blend (기본 꺼짐), profile 마다 켠다.
"""
from __future__ import annotations

import math

import numpy as np


class VelBlend:
    def __init__(self, cfg: dict | None):
        c = dict(cfg or {})
        self.enabled = bool(c.get("enabled", False))
        self.fc = float(c.get("fc_hz", 0.3))
        self.axes = [int(a) for a in c.get("axes", [0, 1])]
        self.jump = float(c.get("jump_mps", 1.0))
        if self.enabled and not (self.fc > 0.0 and math.isfinite(self.fc)):
            raise ValueError(f"position.vel_blend.fc_hz must be > 0, got {self.fc}")
        self.tau = 1.0 / (2.0 * math.pi * self.fc) if self.fc > 0 else float("inf")
        self.reset()

    def reset(self):
        self.b = np.zeros(3)
        self.p_prev = None
        self.t_prev = None
        self.n_skip = 0

    def update(self, t_pos_s: float | None, p, v) -> np.ndarray:
        """t_pos_s: position sample 의 PX4 stamp [s] (None 이면 갱신하지 않는다). v_fb (3,) 를 반환한다."""
        p = np.asarray(p, dtype=float)
        v = np.asarray(v, dtype=float)
        if not self.enabled:
            return v.copy()
        if t_pos_s is not None and self.t_prev is not None and self.p_prev is not None:
            dt = float(t_pos_s) - self.t_prev
            if dt > 1e-4:
                inn = (p - self.p_prev) / dt - v
                if np.all(np.isfinite(inn)) and np.all(np.abs(inn[self.axes]) < self.jump):
                    a = dt / (self.tau + dt)
                    for k in self.axes:
                        self.b[k] += a * (inn[k] - self.b[k])
                else:
                    self.n_skip += 1
        if t_pos_s is not None and (self.t_prev is None or float(t_pos_s) > self.t_prev):
            self.t_prev, self.p_prev = float(t_pos_s), p.copy()
        return v + self.b
