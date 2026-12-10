"""8 자 궤적 (lemniscate of Gerono).  p, v, a, j 는 해석식이다.

    f(theta) = [R sin(theta), (R/2) sin(2 theta), -hk theta]   (north, east, down), 시작점 기준
    theta(t) = omega * S_k(t), 양 끝에 C2 smootherstep 속도 프로파일 (te = theta_end/omega + ramp).
"""
from __future__ import annotations

import math

import numpy as np

from .base import Trajectory, _ramp_profile2


class Figure8(Trajectory):
    name = "figure8"

    def __init__(self, cfg: dict):
        super().__init__()
        self.R = float(cfg["radius"])
        self.omega = float(cfg["omega"])
        self.turns = float(cfg["turns"])
        self.ramp = float(cfg["ramp"])
        self.theta_end = 2.0 * math.pi * self.turns
        self.te = self.theta_end / self.omega + self.ramp
        # climb [m, 위로]: 8 자 전체에 걸쳐 theta 에 비례해 올라가 교차점을 지나는 두 번의 높이가 달라진다.  0 = 평면.
        self.climb = float(cfg.get("climb", 0.0))
        self.hk = self.climb / self.theta_end

    def ref(self, t):
        k, kd, kdd, Sk = _ramp_profile2(t, self.ramp, self.te)
        th = self.omega * Sk
        td, tdd, tddd = self.omega * k, self.omega * kd, self.omega * kdd
        R = self.R
        s1, c1, s2, c2 = math.sin(th), math.cos(th), math.sin(2 * th), math.cos(2 * th)
        hk = self.hk                                        # NED 에서 위쪽은 -z: z = -hk theta
        f0 = np.array([R * s1, 0.5 * R * s2, -hk * th])
        f1 = np.array([R * c1, R * c2, -hk])
        f2 = np.array([-R * s1, -2.0 * R * s2, 0.0])
        f3 = np.array([-R * c1, -4.0 * R * c2, 0.0])
        p = self.home + f0
        v = f1 * td
        a = f2 * td * td + f1 * tdd
        j = f3 * td ** 3 + 3.0 * f2 * td * tdd + f1 * tddd
        return self._mk(t, p, v, a, j)

    def done(self, t):
        return t >= self.te

    def end_point(self):
        th = self.theta_end
        return self.home + np.array([self.R * math.sin(th), 0.5 * self.R * math.sin(2 * th), -self.climb])

    def duration(self):
        return self.te

    def describe(self):
        return f"figure8 R={self.R:.2f} m, omega {self.omega:.2f} rad/s, {self.turns:g} turns, {self.te:.0f} s"
