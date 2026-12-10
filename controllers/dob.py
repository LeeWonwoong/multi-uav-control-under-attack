"""외란 관측기 (DOB). 위치 · 자세 SMC 가 같이 쓴다.

모델이  x_dot = u + d  꼴일 때 (위치: x = e_v, u = u_fb.  자세: x = Theta_dot, u = J^-1 (u_r - C Theta_dot)):

    d_hat = z + l x                    z 는 관측기 안의 상태, l 은 관측기 이득 [rad/s]
    z_dot = -l (u + d_hat)             =>  d_hat_dot = l (d - d_hat)   (1차 지연: 대역 l 까지의 외란을 따라간다)

x 를 미분하지 않고 "실제로 생긴 가속 - 명령한 가속"을 1차 저역통과한 값을 얻는다. 한 스텝(주기 h)은
오일러 전진으로 푼다(l h < 1 이어야 한다).  추정값은 d_max 로 자른다(포화했을 때 계속 쌓이지 않게).
"""
from __future__ import annotations

import numpy as np


def fhan(x1, x2, r, h0):
    """Han 의 최속 추종 함수 (guidance/cmd_filter.py 의 TD 와 같은 식): |출력| <= r, 작은 신호에서는 2차 (1/h0, 감쇠 1)."""
    d = r * h0
    d0 = h0 * d
    y = x1 + h0 * x2
    a0 = np.sqrt(d * d + 8.0 * r * np.abs(y))
    a = np.where(np.abs(y) > d0, x2 + 0.5 * (a0 - d) * np.sign(y), x2 + y / h0)
    return np.where(np.abs(a) > d, -r * np.sign(a), -r * a / d)


class InnerLoopModel:
    """명령한 가속 u 가 실제 가속이 되기까지를 흉내 낸다 (위치 DOB 의 모델 입력).
    자세 명령은 TD 를 거치며 각가속이 r_td 로 묶인다(config/cmd_filter.yaml).  가속으로 보면 a = g tan(theta) 이므로
    가속의 2차 미분이 r = g r_td 로 묶인다: 작은 명령은 거의 바로(지연 약 2 h0), 큰 명령은 느리게 따라간다.
        x1 += h x2,   x2 += h fhan(x1 - u, x2, r, h0),   출력 x1"""

    def __init__(self, r, h0, dt, n=3):
        self.r = np.broadcast_to(np.asarray(r, float), (n,)).copy()
        self.h0, self.dt = float(h0), float(dt)
        self.x1 = None
        self.x2 = np.zeros(n)

    def reset(self):
        self.x1 = None
        self.x2 = np.zeros_like(self.x2)

    def step(self, u):
        u = np.asarray(u, float)
        if self.x1 is None:
            self.x1 = u.copy()
            return self.x1.copy()
        self.x1 = self.x1 + self.dt * self.x2
        self.x2 = self.x2 + self.dt * fhan(self.x1 - u, self.x2, self.r, self.h0)
        return self.x1.copy()


class DisturbanceObserver:
    def __init__(self, l, dt, d_max, n=3, tau_in=0.0):
        self.l = np.broadcast_to(np.asarray(l, float), (n,)).copy()
        self.dt = float(dt)
        self.d_max = np.broadcast_to(np.asarray(d_max, float), (n,)).copy()
        if np.any(self.l * self.dt >= 1.0):
            raise ValueError(f"DOB gain l = {self.l.tolist()} rad/s is too high for dt = {self.dt:g} s (needs l dt < 1)")
        self.z = np.zeros(n)
        self.d_hat = np.zeros(n)
        self.tau_in = float(tau_in)                      # 명령이 실제 가속이 되기까지의 지연 (안쪽 루프) [s]
        self._u = None                                   # 지난 스텝에 실제로 낸 u (tau_in 만큼 늦춘 값)

    def reset(self, x):
        self.z = -self.l * np.asarray(x, float)          # d_hat = 0 에서 시작
        self.d_hat = np.zeros_like(self.z)
        self._u = None

    def update(self, x, hold=None):
        """이번 스텝의 측정 x 로 d_hat 을 갱신해 돌려준다.  지난 스텝의 u 는 set_input 이 넣어 둔 값이다.
        hold (축마다 bool): 참인 축은 추정을 멈추고 d_hat 을 같은 시정수(1/l)로 0 으로 되돌린다.  큰 과도나 포화처럼
        모델(x_dot = u + d)이 맞지 않는 구간에서 쓴다."""
        x = np.asarray(x, float)
        if self._u is None:                              # 첫 스텝: 아직 낸 명령이 없다
            self.z = -self.l * x
        else:
            self.z = self.z - self.dt * self.l * (self._u + self.d_hat)
        d_new = self.z + self.l * x
        if hold is not None:
            d_new = np.where(hold, (1.0 - self.l * self.dt) * self.d_hat, d_new)
        self.d_hat = np.clip(d_new, -self.d_max, self.d_max)
        self.z = self.d_hat - self.l * x                 # 자르거나 멈춘 값과 z 를 맞춘다 (쌓임 방지)
        return self.d_hat.copy()

    def set_input(self, u):
        """이번 스텝에 내보내는 u (다음 update 가 쓴다).  tau_in > 0 이면 1차 지연을 거친 값을 모델 입력으로 쓴다:
        안쪽 루프가 늦는 만큼은 외란이 아니므로 추정에서 뺀다."""
        u = np.asarray(u, float)
        if self.tau_in <= 0.0 or self._u is None:
            self._u = u.copy()
        else:
            self._u = self._u + (1.0 - np.exp(-self.dt / self.tau_in)) * (u - self._u)
