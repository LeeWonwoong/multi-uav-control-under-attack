"""원 / 나선 궤적.  docs/reference/singleUAV_offboard_adp.py 의 CircleHelix 에 해석적 jerk 를 더했다.

시작점은 원 위 각도 0 이고 중심 = start - R (north).  속도는 C2 smootherstep 으로 올리고 끝 ramp 는 없다.
각도가 2*pi*turns 에 닿으면 done() 이 참이 된다.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Trajectory, _ramp_profile, _ramp_profile2


class CircleHelix(Trajectory):
    name = "circle"

    def __init__(self, cfg: dict):
        super().__init__()
        self.R = float(cfg["radius"])
        self.period = float(cfg["period"])
        self.turns = float(cfg["turns"])
        self.ramp = float(cfg["ramp"])
        self.rate = float(cfg.get("helix_rate", 0.0))
        self.w = 2.0 * math.pi / self.period
        self.theta_end = 2.0 * math.pi * self.turns
        self.c = np.zeros(2)

    def start(self, home, yaw):
        super().start(home, yaw)
        self.c = np.array([self.home[0] - self.R, self.home[1]])

    # 참고 구현 CircleHelix.ref 를 옮김, _ramp_profile2 의 kdd 로 해석적 jerk 를 더함
    def ref(self, t):
        k, kd, kdd, Sk = _ramp_profile2(t, self.ramp, None)
        th = min(self.w * Sk, self.theta_end)
        we, wd, wdd = self.w * k, self.w * kd, self.w * kdd
        if th >= self.theta_end:
            we = wd = wdd = 0.0
        hz, hv, ha, hj = -self.rate * th / self.w, -self.rate * k, -self.rate * kd, -self.rate * kdd
        ct, st = math.cos(th), math.sin(th)
        R = self.R
        p = [self.c[0] + R * ct, self.c[1] + R * st, self.home[2] + hz]
        v = [-R * we * st, R * we * ct, hv]
        a = [-R * (wd * st + we * we * ct), R * (wd * ct - we * we * st), ha]
        j = [-R * (wdd * st + 3.0 * we * wd * ct - we ** 3 * st),
             R * (wdd * ct - 3.0 * we * wd * st - we ** 3 * ct), hj]
        return self._mk(t, p, v, a, j)

    def done(self, t):
        return self.w * _ramp_profile(t, self.ramp, None)[2] >= self.theta_end

    def end_point(self):
        th = self.theta_end
        return np.array([self.c[0] + self.R * math.cos(th), self.c[1] + self.R * math.sin(th),
                         self.home[2] - self.rate * th / self.w])

    def duration(self):
        return self.theta_end / self.w + 0.5 * self.ramp

    def describe(self):
        return (f"{'helix' if self.rate else 'circle'} R={self.R:.1f} m, period {self.period:.0f} s, "
                f"{self.turns:g} turns" + (f", climb {self.rate:.3f} m/s" if self.rate else ""))
