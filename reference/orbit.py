"""Orbit: 시작점을 중심으로 하는 평면 원.  부드러운 나선으로 들어가고 나온다 (방 · 실외 비행용).

원의 중심은 임무 시작 때 기체가 hover 하는 자리이고, 반지름 · 바퀴 수 · 속도는 비행마다 정한다 (실외 공간이 좁다).
CircleHelix 는 원 위 (중심에서 R) 에서 출발해 최고 속도로 끝나지만, 이 궤적은 중심에서 정지 상태로 출발하고 끝난다:

    theta(t) = w * S(t)            각도, w = speed / R, S = 양 끝 C2 smootherstep ramp (reference/base.py)
    r(theta) = R * g(theta / th_in)                       처음 th_in rad 동안 나선으로 나간다
             = R                                          laps 바퀴 원
             = R * g((theta_end - theta) / th_out)        마지막 th_out rad 동안 나선으로 들어온다
    p        = home + r * [cos theta, sin theta]          (north, east), climb 이 없으면 고도 유지

g = smootherstep 6u^5 - 15u^4 + 10u^3 (C2) 라 위치 · 속도 · 가속도가 연속이다.  v, a 는 r(theta), theta(t) 를 거치는
연쇄법칙으로 해석적으로 구하고, jerk 는 reference/waypoint.py 처럼 해석적 가속도의 중심차분 (h = 1e-3 s) 이다.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Trajectory, _ramp_profile

JERK_FD_H = 1e-3   # s, jerk 중심차분 간격 (수치 상수, 튜닝 값 아님)


def _g(u):
    """u 에 대한 smootherstep 과 1 · 2 차 미분 (u 는 [0, 1] 로 자른다)."""
    if u <= 0.0:
        return 0.0, 0.0, 0.0
    if u >= 1.0:
        return 1.0, 0.0, 0.0
    return (u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u), 30.0 * u * u * (1.0 - u) ** 2,
            60.0 * u * (1.0 - u) * (1.0 - 2.0 * u))


class Orbit(Trajectory):
    name = "orbit"

    def __init__(self, cfg: dict):
        super().__init__()
        self.R = float(cfg["radius"])
        self.speed = float(cfg["speed"])
        self.laps = float(cfg["laps"])
        self.ramp = float(cfg["ramp"])
        self.th_in = 2.0 * math.pi * float(cfg.get("lead_laps", 0.5))   # 나선 진입 · 이탈 각도, 기본 각각 반 바퀴
        # spiral_in false: 나선 복귀 없이 원 위에서 멈춘다.  긴 나선 진입 (lead_laps) 과 climb_total 을 함께 쓰면
        # 넓어지며 올라가는, 자기 자신과 겹치지 않는 소용돌이가 된다
        self.th_out = self.th_in if bool(cfg.get("spiral_in", True)) else 0.0
        if self.R <= 0.0 or self.speed <= 0.0 or self.laps <= 0.0 or self.th_in <= 0.0:
            raise ValueError(f"orbit needs radius, speed, laps, lead_laps > 0 (got {cfg})")
        self.w = self.speed / self.R
        self.theta_end = self.th_in + 2.0 * math.pi * self.laps + self.th_out
        self.te = self.theta_end / self.w + self.ramp          # S(te) = te - ramp = theta_end / w
        # climb_per_lap: 한 바퀴에 올라가는 높이 [m] (나선).  원 바퀴 구간에만 적용하고 나선 진입 · 이탈에는 없다.
        # 상승의 시작과 끝은 1/4 바퀴에 걸쳐 C2 로 부드럽게 바꾼다
        self.climb = float(cfg.get("climb_per_lap", 0.0)) * self.laps
        self.c_start = self.th_in                                 # 상승은 나선 진입이 끝난 뒤 시작한다 ...
        self.c_span = 2.0 * math.pi * self.laps
        if cfg.get("climb_total"):                                # ... climb_total 이면 경로 전체에 걸친다
            self.climb = float(cfg["climb_total"])
            self.c_start, self.c_span = 0.0, self.theta_end
        self.c_ramp = min(0.5 * math.pi, 0.5 * self.c_span)
        self.c_rate = self.climb / (self.c_span - self.c_ramp) if self.climb else 0.0

    def _r(self, th):
        """반환 r, dr/dtheta, d2r/dtheta2."""
        if th < self.th_in:
            g, gd, gdd = _g(th / self.th_in)
            return self.R * g, self.R * gd / self.th_in, self.R * gdd / self.th_in ** 2
        if th > self.theta_end - self.th_out:
            g, gd, gdd = _g((self.theta_end - th) / self.th_out)
            return self.R * g, -self.R * gd / self.th_out, self.R * gdd / self.th_out ** 2
        return self.R, 0.0, 0.0

    def _height(self, th):
        """상승 높이 h(theta) [m, 위로] 와 theta 에 대한 1 · 2 차 미분.  climb 이 없으면 0."""
        if not self.climb:
            return 0.0, 0.0, 0.0
        k, kd, S = _ramp_profile(th - self.c_start, self.c_ramp, self.c_span)
        if th - self.c_start <= 0.0:
            return 0.0, 0.0, 0.0
        return self.c_rate * S, self.c_rate * k, self.c_rate * kd

    def _pva(self, t):
        k, kd, S = _ramp_profile(t, self.ramp, self.te)
        th = min(self.w * S, self.theta_end)
        thd, thdd = self.w * k, self.w * kd
        r, rd, rdd = self._r(th)
        c, s = math.cos(th), math.sin(th)
        dp = np.array([rd * c - r * s, rd * s + r * c])                       # dp / dtheta
        ddp = np.array([rdd * c - 2.0 * rd * s - r * c, rdd * s + 2.0 * rd * c - r * s])
        h, hd, hdd = self._height(th)                                        # NED 에서 위쪽은 -z
        p = np.array([self.home[0] + r * c, self.home[1] + r * s, self.home[2] - h])
        v = np.array([dp[0] * thd, dp[1] * thd, -hd * thd])
        a = np.array([ddp[0] * thd * thd + dp[0] * thdd, ddp[1] * thd * thd + dp[1] * thdd,
                      -(hdd * thd * thd + hd * thdd)])
        return p, v, a

    def ref(self, t):
        p, v, a = self._pva(t)
        h = JERK_FD_H
        j = (self._pva(t + h)[2] - self._pva(t - h)[2]) / (2.0 * h)
        return self._mk(t, p, v, a, j)

    def done(self, t):
        return t >= self.te

    def end_point(self):
        if self.th_out == 0.0:                                    # spiral_in false: 원 위에서 멈춘다
            return self._pva(self.te)[0]
        return self.home - np.array([0.0, 0.0, self.climb])

    def duration(self):
        return self.te

    def describe(self):
        return (f"orbit R={self.R:.1f} m around the start, {self.speed:.2f} m/s, {self.laps:g} laps "
                + (f"climbing {self.climb:.2f} m, " if self.climb else "") + f"(+ spiral in / out), {self.te:.0f} s")
