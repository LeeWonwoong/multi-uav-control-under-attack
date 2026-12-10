"""자세 LQI: 자세 LQR 에 Theta 오차 적분 상태를 더한 것.

config/attitude.yaml 'lqi' 블록, gain 파일 config/gains/attitude_lqi_{hz}hz.npz (scripts/design_gains.py --att-kind lqi).
gain 읽기, 오차, feed-forward, 적분기, compute 는 부모 controllers/attitude_feedback.py 에 있다.
"""
from __future__ import annotations

from .attitude_feedback import AttitudeFeedback

class AttitudeLQI(AttitudeFeedback):
    name = "lqi"
    gains_key = "lqi"
