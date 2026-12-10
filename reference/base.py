"""궤적 기반 클래스와 공용 속도 프로파일 함수 (NED).  docs/reference/singleUAV_offboard_adp.py 의 궤적 코드를 옮겼다.

모든 궤적은 start(home, yaw) 뒤 t 만의 순수 함수다:  ref(t) = Ref(p, v, a, j, yaw, 0, 0).
yaw 는 시작 heading 을 유지하고 yaw_rate = yaw_acc = 0 이다.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from common.types import Ref


def _smoothstep(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _ramp_profile(t, ramp, te):
    """속도 배율 k(t) (0 에서 1, 다시 0. smootherstep 6u^5-15u^4+10u^3), 그 미분 kd, 적분 S_k(t) 를 낸다.
    te=None 이면 끝 ramp 가 없다."""
    if ramp <= 0.0:
        k, kd = (1.0, 0.0) if (te is None or t < te) else (0.0, 0.0)
        return k, kd, (t if te is None else min(t, te))
    k_ = lambda u: u**3 * (10.0 - 15.0*u + 6.0*u*u)
    kd_ = lambda u: 30.0 * u*u * (1.0 - u)**2 / ramp
    S_ = lambda u: ramp * u**4 * (2.5 - 3.0*u + u*u)
    if t < ramp:
        u = max(t, 0.0) / ramp
        return k_(u), kd_(u), S_(u)
    if te is None or t <= te - ramp:
        return 1.0, 0.0, 0.5*ramp + (t - ramp)
    if t < te:
        u = (te - t) / ramp
        return k_(u), -kd_(u), (te - ramp) - S_(u)
    return 0.0, 0.0, te - ramp


def _ramp_profile2(t, ramp, te):
    """_ramp_profile 에 kdd = d^2k/dt^2 (해석적 jerk 용) 를 더한다.  반환 (k, kd, kdd, S)."""
    k, kd, S = _ramp_profile(t, ramp, te)
    if ramp <= 0.0:
        return k, kd, 0.0, S
    kdd_ = lambda u: 60.0 * u * (1.0 - u) * (1.0 - 2.0 * u) / (ramp * ramp)
    if t < ramp:
        return k, kd, kdd_(max(t, 0.0) / ramp), S
    if te is None or t <= te - ramp:
        return k, kd, 0.0, S
    if t < te:
        return k, kd, kdd_((te - t) / ramp), S
    return k, kd, 0.0, S


def corner_table(R, Lb, turn=math.pi / 2, ds=1e-3):
    """곡률이 연속인 모서리 (blend Lb, 원호, blend Lb). 시작 (0,0) heading 0, 끝 heading `turn`.
    표 s, x, y, psi, k, S (전체 길이), d (= x_end) 를 반환한다."""
    kmax = 1.0 / R
    La = turn / kmax - Lb
    if La < 0.0:
        raise ValueError(f"blend too long: must be <= R*turn = {R*turn:.3f} m")
    S = 2.0 * Lb + La
    n = int(round(S / ds)) + 1
    s = np.linspace(0.0, S, n)
    k = np.full(n, kmax)
    if Lb > 0.0:
        m1 = s <= Lb
        k[m1] = kmax * _smoothstep(s[m1] / Lb)
        m3 = s >= Lb + La
        k[m3] = kmax * _smoothstep((S - s[m3]) / Lb)
    psi = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(s))])
    cx, cy = np.cos(psi), np.sin(psi)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (cx[1:] + cx[:-1]) * np.diff(s))])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (cy[1:] + cy[:-1]) * np.diff(s))])
    return dict(s=s, x=x, y=y, psi=psi, k=k, S=S, d=float(x[-1]))


class Trajectory(ABC):
    """기준궤적 기반 클래스.  참고 구현 Trajectory 에 ABC 를 씌우고 Ref 에 t, j, yaw_rate, yaw_acc 를 더했다."""
    name = "base"

    def __init__(self):
        self.home = np.zeros(3)
        self.yaw = 0.0

    def start(self, home, yaw):
        self.home = np.asarray(home, dtype=float).copy()
        self.yaw = float(yaw)

    @abstractmethod
    def ref(self, t) -> Ref: ...

    @abstractmethod
    def done(self, t) -> bool: ...

    @abstractmethod
    def end_point(self) -> np.ndarray: ...

    def duration(self) -> float:
        """궤적의 명목 길이 [s].  numpy 시뮬레이션 기본 길이로 쓴다."""
        return float("nan")

    def describe(self) -> str:
        return self.name

    def _mk(self, t, p, v, a, j):
        return Ref(t=float(t), p=np.asarray(p, float), v=np.asarray(v, float), a=np.asarray(a, float),
                   j=np.asarray(j, float), yaw=self.yaw, yaw_rate=0.0, yaw_acc=0.0)
