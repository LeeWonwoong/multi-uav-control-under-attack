"""위치 H∞ (zero-sum game): u* = −K e, 최악 공격 w* = L e. K, L 은 design.game_riccati 의 안장점 해."""
from __future__ import annotations

from .linear_feedback import LinearFeedback

import numpy as np

class PositionHinf(LinearFeedback):

    name = "hinf"
    gains_key = "hinf"  # config/position.yaml 의 gain 블록 이름

    def _load_extra(self,g):  # 최악 공격 gain L (q, n)
        self.L = np.asarray(g["L"], dtype=float)
        
    def worst_case_w(self,st,ref):
        return self.L @ self._e  # w* = L e, 마지막 compute() 의 오차
        

