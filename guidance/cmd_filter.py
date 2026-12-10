"""목표 각도 미분기 (docs/CMD_FILTER.md §2-3). 축마다 따로, 순서는 [roll, pitch, yaw].

update(theta_d_k, dt) 는 (z1, z2, z2dot) 을 반환한다: z1 ~ Theta_d [rad], z2 ~ dTheta_d [rad/s], z2dot ~ ddTheta_d [rad/s^2].
입력은 attitude tick 에서 유지(zoh)하거나 보간(foh)한 Theta_d 다(guidance/attitude_ref.py 가 만든다).

  td       Han tracking differentiator, 이산 fhan (기본값)
  lin3     선형 3차 미분기 (docs/reference/singleUAV_offboard_adp.py 의 AttitudeDiff), 정확한 ZOH, 구간 평균 출력
  cf       2차 command filter (Farrell et al., command-filtered backstepping), exact 또는 semi-implicit + 한계
  analytic flatness 기반 미분, 미구현(NotImplementedError, position controller 의 미분이 필요하다)
  fd       단순 차분, 비교용
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod

import numpy as np

from common.frames import wrap_pi


def _arr3(x):
    a = np.asarray(x, dtype=float).ravel()
    return np.repeat(a, 3) if a.size == 1 else a.copy()


def _expm(M):
    """행렬 지수 (scaling-squaring + 16 항 Taylor). 작은 행렬 전용. docs/reference/singleUAV_offboard_adp.py 의 _expm 과 같다."""
    nrm = float(np.max(np.sum(np.abs(M), axis=1)))
    k = int(math.ceil(math.log2(nrm / 0.5))) if nrm > 0.5 else 0
    A = M / (2.0 ** k)
    E = np.eye(len(M)); T = np.eye(len(M))
    for i in range(1, 17):
        T = T @ A / i; E = E + T
    for _ in range(k):
        E = E @ E
    return E


class DerivGen(ABC):
    name = "base"

    def __init__(self, cfg: dict):
        self.wrap = np.asarray(cfg.get("wrap", [False, False, True]), dtype=bool)

    @abstractmethod
    def reset(self, theta0, dtheta0=None) -> None: ...

    @abstractmethod
    def update(self, theta_d_k, dt: float): ...

    def _unwrap_input(self, v):
        """선형 미분기용으로 입력을 연속값으로 펼친다 (yaw 의 ±pi 경계)."""
        v = np.asarray(v, dtype=float)
        if not hasattr(self, "_v_c") or self._v_c is None:
            self._v_c = v.copy()
        else:
            d = v - self._v_c
            d = np.where(self.wrap, wrap_pi(d), d)
            self._v_c = self._v_c + d
        return self._v_c

    def _wrap_out(self, z1):
        return np.where(self.wrap, wrap_pi(z1), z1)


# ---------------------------------------------------------------- Han TD
def fhan(x1, x2, r, h0):
    """Han 의 time-optimal synthesis function (축마다 벡터화).
       d = r h0, d0 = h0 d, y = x1 + h0 x2, a0 = sqrt(d^2 + 8 r |y|)
       a = x2 + (a0 - d)/2 sign(y)  if |y| > d0  else  x2 + y/h0
       fhan = -r sign(a)            if |a| > d   else  -r a/d"""
    d = r * h0
    d0 = h0 * d
    y = x1 + h0 * x2
    a0 = np.sqrt(d * d + 8.0 * r * np.abs(y))
    a = np.where(np.abs(y) > d0, x2 + 0.5 * (a0 - d) * np.sign(y), x2 + y / h0)
    return np.where(np.abs(a) > d, -r * np.sign(a), -r * a / d)


class TrackingDifferentiator(DerivGen):
    """축마다 이산 Han TD. tick 마다 (dt = 직전 tick 부터 지난 시간):
        전파   x1 += dt x2,  x2 += dt fh_prev        (yaw 는 x1 을 다시 wrap. 첫 tick 과 reset 직후는 건너뛴다)
        평가   fh = fhan(x1 - v, x2, r, h0)          (yaw 는 wrap_pi(x1 - v))
        출력   (z1, z2, z2dot) = (x1, x2, fh)
    dt 가 일정하면 교과서의 재귀식과 같다. 실제 지난 dt 로 전파하므로 attitude sample 이 흔들려도 정확하다.
    성질: 늘 |z2dot| <= r, step 에 overshoot 없음, 선형 영역은 2차 (omega = 1/h0, zeta = 1),
    기울기 s 인 ramp 에서 z2 = s 정확, z1 지연 2 h0 s."""
    name = "td"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        p = cfg["td"]
        self.r = _arr3(p["r"])
        self.h0 = _arr3(p["h0"])
        self.x1 = None
        self.x2 = np.zeros(3)
        self.fh = np.zeros(3)
        self._fresh = True

    def reset(self, theta0, dtheta0=None):
        self.x1 = self._wrap_out(np.asarray(theta0, dtype=float).copy())
        self.x2 = np.zeros(3) if dtheta0 is None else np.asarray(dtheta0, dtype=float).copy()
        self.fh = np.zeros(3)
        self._fresh = True

    def update(self, theta_d_k, dt):
        v = np.asarray(theta_d_k, dtype=float)
        if self.x1 is None:
            self.reset(v)
        if not self._fresh:
            self.x1 = self._wrap_out(self.x1 + dt * self.x2)
            self.x2 = self.x2 + dt * self.fh
        self._fresh = False
        e = self.x1 - v
        e = np.where(self.wrap, wrap_pi(e), e)
        self.fh = fhan(e, self.x2, self.r, self.h0)
        return self.x1.copy(), self.x2.copy(), self.fh.copy()


# ---------------------------------------------------------------- lin3
class Linear3(DerivGen):
    """선형 3차 미분기 AttitudeDiff: 축마다 x''' = wn^3 (v - x) - 3 wn^2 x' - 3 wn x'', wn = 2 pi fn.
    확장 행렬 지수로 정확한 ZOH 이산화. 출력은 구간 평균
    z2 = (x_{k+1} - x_k)/h, z2dot = (x'_{k+1} - x'_k)/h, z1 = x_{k+1}.
    첫 입력에서 x = v, x' = x'' = 0. dt 가 공칭값과 다르면 행렬을 다시 계산한다(cache)."""
    name = "lin3"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.fn = float(cfg["lin3"]["fn_hz"])
        self.dt_nom = float(cfg.get("dt_nominal", 0.01))
        self._cache = {}
        self.z = None
        self._v_c = None

    def _mats(self, dt):
        key = round(float(dt), 9)
        if key not in self._cache:
            wn = 2.0 * math.pi * self.fn
            M = np.zeros((4, 4))
            M[0, 1] = 1.0; M[1, 2] = 1.0
            M[2, :3] = [-wn ** 3, -3.0 * wn ** 2, -3.0 * wn]
            M[2, 3] = wn ** 3
            E = _expm(M * float(dt))
            self._cache[key] = (E[:3, :3], E[:3, 3])
        return self._cache[key]

    def reset(self, theta0, dtheta0=None):
        th = np.asarray(theta0, dtype=float)
        self._v_c = th.copy()
        self.z = np.zeros((3, 3))
        self.z[:, 0] = th
        if dtheta0 is not None:
            self.z[:, 1] = np.asarray(dtheta0, dtype=float)

    def update(self, theta_d_k, dt):
        u = self._unwrap_input(theta_d_k)
        if self.z is None:
            self.z = np.zeros((3, 3)); self.z[:, 0] = u
        Ad, Bd = self._mats(dt)
        z0 = self.z
        self.z = z0 @ Ad.T + np.outer(u, Bd)
        return (self._wrap_out(self.z[:, 0].copy()), (self.z[:, 0] - z0[:, 0]) / dt,
                (self.z[:, 1] - z0[:, 1]) / dt)


# ---------------------------------------------------------------- 2차 command filter
class CommandFilter2(DerivGen):
    """z1' = z2,  z2' = 2 zeta wn [ S_R((wn/(2 zeta)) (S_M(v) - z1)) - z2 ]  (선택: |z2'| <= acc_lim).
    포화가 없으면 wn^2/(s^2 + 2 zeta wn s + wn^2) 를 정확히 이산화한다(입력 ZOH).
    포화가 있으면(saturate: true) `substeps` 개의 sub-step 으로 semi-implicit Euler.
    TD 처럼 이전 입력으로 실제 지난 dt 만큼 전파한 뒤 (z1, z2, z2dot(v_k)) 를 출력한다."""
    name = "cf"

    def __init__(self, cfg: dict, tilt_max_deg: float | None = None):
        super().__init__(cfg)
        p = cfg["cf"]
        self.wn = _arr3(p["omega_n"])
        self.zeta = _arr3(p["zeta"])
        self.saturate = bool(p.get("saturate", False))
        self.method = "semi_implicit" if self.saturate else str(p.get("method", "exact"))
        mag = p.get("mag_lim_deg")
        if mag is None:
            mag = tilt_max_deg if tilt_max_deg is not None else 180.0
        self.mag = np.radians(_arr3(mag))
        self.mag[2] = np.inf                      # yaw 에는 크기 한계를 두지 않는다
        self.rate = _arr3(p["rate_lim"])
        self.acc = _arr3(p["acc_lim"])
        self.nsub = int(p.get("substeps", 4))
        self.z1 = None
        self.z2 = np.zeros(3)
        self.v_prev = None
        self._fresh = True
        self._cache = {}
        self._v_c = None

    def _mats(self, dt):
        key = round(float(dt), 9)
        if key not in self._cache:
            out = []
            for i in range(3):
                wn, z = self.wn[i], self.zeta[i]
                M = np.zeros((3, 3))
                M[0, 1] = 1.0
                M[1, 0] = -wn * wn; M[1, 1] = -2.0 * z * wn; M[1, 2] = wn * wn
                E = _expm(M * float(dt))
                out.append((E[:2, :2], E[:2, 2]))
            self._cache[key] = out
        return self._cache[key]

    def reset(self, theta0, dtheta0=None):
        self._v_c = np.asarray(theta0, dtype=float).copy()
        self.z1 = self._v_c.copy()
        self.z2 = np.zeros(3) if dtheta0 is None else np.asarray(dtheta0, dtype=float).copy()
        self.v_prev = self.z1.copy()
        self._fresh = True

    def _accel(self, v, z1, z2):
        if self.saturate:
            v = np.clip(v, -self.mag, self.mag)
            zd = np.clip((self.wn / (2.0 * self.zeta)) * (v - z1), -self.rate, self.rate)
            return np.clip(2.0 * self.zeta * self.wn * (zd - z2), -self.acc, self.acc)
        return self.wn ** 2 * (v - z1) - 2.0 * self.zeta * self.wn * z2

    def update(self, theta_d_k, dt):
        """이전 입력을 유지한 채 실제 지난 dt 만큼 전파하고(exact ZOH), 새 입력에서 평가한다."""
        v = self._unwrap_input(theta_d_k)
        if self.z1 is None:
            self.z1 = v.copy(); self.z2 = np.zeros(3); self.v_prev = v.copy(); self._fresh = True
        if not self._fresh:
            u = self.v_prev
            if self.method == "exact":
                mats = self._mats(dt)
                for i in range(3):
                    Ph, G = mats[i]
                    x = Ph @ np.array([self.z1[i], self.z2[i]]) + G * u[i]
                    self.z1[i], self.z2[i] = x
            else:
                h = dt / self.nsub
                for _ in range(self.nsub):
                    a = self._accel(u, self.z1, self.z2)
                    self.z2 = self.z2 + h * a
                    if self.saturate:
                        self.z2 = np.clip(self.z2, -self.rate, self.rate)
                    self.z1 = self.z1 + h * self.z2
        self._fresh = False
        self.v_prev = v.copy()
        return self._wrap_out(self.z1.copy()), self.z2.copy(), self._accel(v, self.z1, self.z2)


# ---------------------------------------------------------------- analytic (미구현)
class AnalyticDeriv(DerivGen):
    """flatness 기반 미분. 아직 구현하지 않은 자리 (docs/CMD_FILTER.md §3-4).

    Theta_d(1:2) = g(n, psi_d),  n = g e3 - a_bar  (NED, guidance/inversion.py)
    dTheta_d     = (dg/dn) n_dot + (dg/dpsi) psi_d_dot,         n_dot = -(a_cmd_dot + w_dot),  a_cmd_dot = j_r + u_fb_dot
    ddTheta_d    = d2g[n_dot, n_dot] + (dg/dn) n_ddot + ...      (needs snap s_r and u_fb_ddot)
    inversion.inversion_jacobian(n, psi) 가 dg/dn, dg/dpsi 를 준다(유한 차분으로 시험함).
    걸림돌: (1) u_fb_dot 은 position controller 에 따라 다르므로 PositionController.d_accel_cmd() 가 필요하다,
    (2) 실제 가속도 측정은 잡음이 크다, (3) site=accel_cmd 이면 공격의 미분 w_dot 을 모른다,
    (4) acc / tilt clip 이 걸리면 미분 불가능하다. (1) 이 구현되면 켤 수 있다."""
    name = "analytic"

    def reset(self, theta0, dtheta0=None):
        self.theta0 = np.asarray(theta0, dtype=float)

    def update(self, theta_d_k, dt):
        raise NotImplementedError("analytic Theta_d derivative needs PositionController.d_accel_cmd() "
                                  "(see docs/CMD_FILTER.md §3-4)")


# ---------------------------------------------------------------- 유한 차분
class FiniteDiff(DerivGen):
    """z1 = v_k, z2 = wrap(v_k - v_{k-1})/h, z2dot = (z2_k - z2_{k-1})/h. 비교용."""
    name = "fd"

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.v = None
        self.z2 = np.zeros(3)

    def reset(self, theta0, dtheta0=None):
        self.v = np.asarray(theta0, dtype=float).copy()
        self.z2 = np.zeros(3) if dtheta0 is None else np.asarray(dtheta0, dtype=float).copy()

    def update(self, theta_d_k, dt):
        v = np.asarray(theta_d_k, dtype=float)
        if self.v is None:
            self.reset(v)
        d = v - self.v
        d = np.where(self.wrap, wrap_pi(d), d)
        z2 = d / dt
        z2dot = (z2 - self.z2) / dt
        self.v, self.z2 = v.copy(), z2
        return v.copy(), z2, z2dot


GENERATORS = {"td": TrackingDifferentiator, "lin3": Linear3, "cf": CommandFilter2,
              "analytic": AnalyticDeriv, "fd": FiniteDiff}


def make_deriv_gen(cfg_cmd_filter: dict, tilt_max_deg: float | None = None) -> DerivGen:
    name = cfg_cmd_filter["generator"]
    if name not in GENERATORS:
        raise ValueError(f"unknown generator {name!r}; choose from {sorted(GENERATORS)}")
    if name == "cf":
        return CommandFilter2(cfg_cmd_filter, tilt_max_deg)
    return GENERATORS[name](cfg_cmd_filter)
