"""부드러운 위치 step: p = home + dp * s(tau), tau = (t - t_step)/t_rise, 5차 smootherstep s = 10tau^3-15tau^4+6tau^5.
p, v, a, j 는 해석식이다 (jerk 는 유한하지만 상승 구간 양 끝에서 불연속)."""
from __future__ import annotations

import numpy as np

from .base import Trajectory


class Step(Trajectory):
    name = "step"

    def __init__(self, cfg: dict):
        super().__init__()
        self.dp = np.asarray(cfg["dp"], dtype=float)
        self.t_step = float(cfg["t_step"])
        self.t_rise = float(cfg["t_rise"])
        self.T = float(cfg["duration"])

    def ref(self, t):
        T = self.t_rise
        u = min(max((t - self.t_step) / T, 0.0), 1.0)
        inside = 0.0 < (t - self.t_step) < T
        s = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
        s1 = 30.0 * u * u * (1.0 - u) ** 2 / T if inside else 0.0
        s2 = 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / T ** 2 if inside else 0.0
        s3 = 60.0 * (1.0 - 6.0 * u + 6.0 * u * u) / T ** 3 if inside else 0.0
        return self._mk(t, self.home + self.dp * s, self.dp * s1, self.dp * s2, self.dp * s3)

    def done(self, t):
        return t >= self.T

    def end_point(self):
        return self.home + self.dp

    def duration(self):
        return self.T

    def describe(self):
        return f"step dp={self.dp.tolist()} m at {self.t_step:g} s over {self.t_rise:g} s"
