"""위치 LQI: e = [∫e_p; e_p; e_v] 에 대한 u_fb = −K e."""
from __future__ import annotations

from .linear_feedback import LinearFeedback

class PositionLQI(LinearFeedback):
    name = "lqi"
    gains_key = "lqi"
