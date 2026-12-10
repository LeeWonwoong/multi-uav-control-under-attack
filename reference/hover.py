"""제자리 hover.  docs/reference/singleUAV_offboard_adp.py 의 Hover 를 옮겼다."""
from __future__ import annotations

import numpy as np

from .base import Trajectory


class Hover(Trajectory):
    name = "hover"

    def __init__(self, cfg: dict):
        super().__init__()
        self.T = float(cfg["duration"])

    def ref(self, t):
        z = np.zeros(3)
        return self._mk(t, self.home.copy(), z, z, z)

    def done(self, t):
        return t >= self.T

    def end_point(self):
        return self.home.copy()

    def duration(self):
        return self.T

    def describe(self):
        return f"hover {self.T:.0f} s"
