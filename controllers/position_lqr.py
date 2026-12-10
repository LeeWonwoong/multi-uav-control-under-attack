"""위치 LQR: e = [e_p; e_v] 에 대한 u_fb = −K e."""
from __future__ import annotations

from .linear_feedback import LinearFeedback

class PositionLQR(LinearFeedback):

    name = "lqr"
    gains_key = "lqr"  # config/position.yaml 의 gain 블록 이름