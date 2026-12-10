"""Lawnmower (docs/reference/singleUAV_offboard_adp.py 의 Boustrophedon).  north 방향 leg 길이 `leg`, `legs` 줄,
줄 간격 `spacing` (east), 곡률 연속 모서리.  같은 꼭짓점 목록으로 PolylinePath 를 쓴다 (90 deg 모서리)."""
from __future__ import annotations

import numpy as np

from .waypoint import PolylinePath


class Lawnmower(PolylinePath):
    name = "lawnmower"

    def __init__(self, cfg: dict):
        self.L = float(cfg["leg"])
        self.S = float(cfg["spacing"])
        self.n = int(cfg["legs"])
        # 꼭짓점 목록: north leg 와 east 간격을 번갈아 둔다
        wp = [np.zeros(2)]
        for i in range(self.n):
            sgn = 1.0 if i % 2 == 0 else -1.0
            wp.append(wp[-1] + np.array([sgn * self.L, 0.0]))
            if i < self.n - 1:
                wp.append(wp[-1] + np.array([0.0, self.S]))
        super().__init__(wp, cfg["speed"], cfg["ramp"], cfg["corner_r"], cfg["blend"])
        d = self._table(np.pi / 2)["d"]
        if 2.0 * d > self.S + 1e-9:   # 양쪽 모서리 접선 거리가 줄 간격 안에 들어가야 한다
            raise ValueError(f"corner tangent distance {d:.3f} m does not fit spacing {self.S} m")

    def describe(self):
        return (f"lawnmower {self.L:.1f} m x {self.n} legs, spacing {self.S:.1f} m, {self.v:.2f} m/s, "
                f"corner R={self.R:.2f} m + blend {self.blend:.2f} m, path {self.plen:.1f} m, {self.te:.0f} s")
