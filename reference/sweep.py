"""Sweep: 공간을 한 번 가로지르는 궤적.  앞으로 가며 좌우로 흔들고 올라간다 (논문 꼴 3D 그림용).

Yang et al. (IEEE T-Cyb 2025) Figs. 4 / 14 처럼 대형이 열린 곡선을 따라 움직여, 기체 셋과 가상 리더 셋의 경로가
서로 교차하지 않는 평행한 여섯 곡선이 된다.  시작점 (multi.swarm.centre: hover 이면 hover 중심) 기준:

    u(t) = S(t) / T                                  0 에서 1, 양 끝 C2 smootherstep 속도 ramp
    p(u) = [L u cos(a) - A sin(pi m u) sin(a),       heading a 방향으로 L 전진, 옆으로 A sin(pi m u)
            L u sin(a) + A sin(pi m u) cos(a),       (m 은 반파 수, 정수면 직선 위에서 끝난다)
            -(c u + B sin(pi n u))]                  상승 c [m, 위로] + n 반파의 상하 파동 B, NED

p, v, a, jerk 는 u(t) 를 거치는 연쇄법칙으로 구한 해석식이다.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Trajectory, _ramp_profile2


class Sweep(Trajectory):
    name = "sweep"

    def __init__(self, cfg: dict):
        super().__init__()
        self.L = float(cfg["length"])
        self.A = float(cfg.get("amp", 0.0))
        self.m = float(cfg.get("half_waves", 2.0))
        self.c = float(cfg.get("climb", 0.0))
        self.B = float(cfg.get("zamp", 0.0))                   # m, 상하 파동 진폭 (0 = 없음)
        self.n = float(cfg.get("zhalf_waves", 1.0))
        self.T = float(cfg["time"])
        self.ramp = float(cfg["ramp"])
        self.a = math.radians(float(cfg.get("heading_deg", 0.0)))
        # back: heading 방향으로 시작점보다 `back` m 뒤에서 출발한다.  back = length / 2 면 hover 중심이 직선의 가운데,
        # 0 이면 hover 중심에서 출발
        self.back = float(cfg.get("back", 0.0))
        if self.L <= 0.0 or self.T <= 0.0:
            raise ValueError(f"sweep needs length, time > 0 (got {cfg})")
        self.te = self.T + self.ramp                      # S(te) = te - ramp = T

    def _f(self, u):
        """f(u) 와 u 에 대한 1 · 2 · 3 차 미분, 각각 (3,)."""
        w = math.pi * self.m
        s, c = math.sin(w * u), math.cos(w * u)
        ca, sa = math.cos(self.a), math.sin(self.a)
        side = [self.A * s, self.A * w * c, -self.A * w * w * s, -self.A * w ** 3 * c]
        fwd = [self.L * u - self.back, self.L, 0.0, 0.0]
        wz = math.pi * self.n
        sz, cz = math.sin(wz * u), math.cos(wz * u)
        B = self.B
        up = [self.c * u + B * sz, self.c + B * wz * cz, -B * wz * wz * sz, -B * wz ** 3 * cz]
        return [np.array([fwd[i] * ca - side[i] * sa, fwd[i] * sa + side[i] * ca, -up[i]]) for i in range(4)]

    def ref(self, t):
        k, kd, kdd, S = _ramp_profile2(t, self.ramp, self.te)
        u = min(max(S / self.T, 0.0), 1.0)
        ud, udd, uddd = k / self.T, kd / self.T, kdd / self.T
        f0, f1, f2, f3 = self._f(u)
        p = self.home + f0
        v = f1 * ud
        a = f2 * ud * ud + f1 * udd
        j = f3 * ud ** 3 + 3.0 * f2 * ud * udd + f1 * uddd
        return self._mk(t, p, v, a, j)

    def done(self, t):
        return t >= self.te

    def end_point(self):
        return self.home + self._f(1.0)[0]

    def duration(self):
        return self.te

    def describe(self):
        return (f"sweep {self.L:.1f} m forward (heading {math.degrees(self.a):.0f} deg), sideways {self.A:.1f} m x "
                f"{self.m:g} half waves, climb {self.c:.1f} m, {self.te:.0f} s")
