"""자세 LQR: 호버 선형화 모델로 설계한 고정 gain (config/attitude.yaml 'lqr')."""
from __future__ import annotations


from .attitude_feedback import AttitudeFeedback

class AttitudeLQR(AttitudeFeedback):
    name = "lqr"
    gains_key = "lqr"
