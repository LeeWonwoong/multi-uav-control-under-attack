"""Attack 신호 profile w(t) [m/s^2, NED]. docs/reference/singleUAV_offboard_adp.py 의 FDIAttack 을 옮기고
step / pulse / ramp / OU 를 더했다.

모든 profile 은 sample(t_rel, st, w_opt) -> (3,) 이고 t_rel = t - window.t0 (attack window 가 열린 뒤의 초)이다.
window (t0, t1, ramp, gain) 를 profile 에 곱하고, injector 가 |w| <= w_max 로 자른다.
"""
from __future__ import annotations

import math
import warnings
from abc import ABC, abstractmethod

import numpy as np


# 참고 FDIAttack 의 window 계산을 별도 클래스로 뺐다. gain*g 를 돌려준다.
class Window:
    def __init__(self, t0: float, t1: float, ramp: float, gain: float):
        self.t0, self.t1, self.ramp, self.gain = float(t0), float(t1), float(ramp), float(gain)

    def factor(self, t: float):
        """trajectory 시각 t 의 (gain * ramp 계수, on)."""
        if t < self.t0 or t > self.t1:
            return 0.0, False
        r = max(self.ramp, 1e-6)
        return self.gain * min(1.0, (t - self.t0) / r, (self.t1 - t) / r), True


class AttackProfile(ABC):
    name = "base"

    @abstractmethod
    def sample(self, t_rel: float, st=None, w_opt=None) -> np.ndarray: ...

    def reset(self):
        pass


# 참고 FDIAttack 의 다중 주파수 sine
class SineProfile(AttackProfile):
    name = "sine"

    def __init__(self, cfg):
        self.amp = np.asarray(cfg["amp"], dtype=float)
        self.freq = [list(f) for f in cfg["freq"]]
        self.phase_step = float(cfg.get("phase_step", 1.3))
        self.phase0 = float(cfg.get("phase0", 0.0))      # rad, 모든 성분에 더한다 (다중 기체는 기체마다 다르게)

    def sample(self, t_rel, st=None, w_opt=None):
        ua = np.zeros(3)
        for k in range(3):
            fs = self.freq[k]
            if fs:
                ua[k] = self.amp[k] / len(fs) * sum(
                    math.sin(2.0 * math.pi * fq * t_rel + self.phase_step * j + self.phase0) for j, fq in enumerate(fs))
        return ua


# 참고 FDIAttack 의 opt 모드. 제어기에 worst_case_w 가 없으면 0 을 내고 경고를 한 번 낸다.
class OptProfile(AttackProfile):
    name = "opt"

    def __init__(self, cfg):
        self.scale = float(cfg.get("scale", 1.0))
        self._warned = False

    def sample(self, t_rel, st=None, w_opt=None):
        if w_opt is None:
            if not self._warned:
                warnings.warn("attack 'opt' disabled: the position controller provides no worst_case_w() "
                              "(use the H-inf position controller, controllers/position_hinf.py)", RuntimeWarning, stacklevel=2)
                self._warned = True
            return np.zeros(3)
        return self.scale * np.asarray(w_opt, dtype=float)


class StepProfile(AttackProfile):
    name = "step"

    def __init__(self, cfg):
        self.w = np.asarray(cfg["w"], dtype=float)

    def sample(self, t_rel, st=None, w_opt=None):
        return self.w.copy()


class PulseProfile(AttackProfile):
    """burst 열. 주기마다 처음 duty*period 동안 w."""
    name = "pulse"

    def __init__(self, cfg):
        self.w = np.asarray(cfg["w"], dtype=float)
        self.period = float(cfg["period"])
        self.duty = float(cfg["duty"])

    def sample(self, t_rel, st=None, w_opt=None):
        ph = math.fmod(max(t_rel, 0.0), self.period)
        return self.w.copy() if ph < self.duty * self.period else np.zeros(3)


class RampProfile(AttackProfile):
    """w_i = clip(slope_i * t_rel, -|w_max_i|, |w_max_i|)."""
    name = "ramp"

    def __init__(self, cfg):
        self.slope = np.asarray(cfg["slope"], dtype=float)
        self.wmax = np.abs(np.asarray(cfg["w_max"], dtype=float))

    def sample(self, t_rel, st=None, w_opt=None):
        return np.clip(self.slope * max(t_rel, 0.0), -self.wmax, self.wmax)


class OUProfile(AttackProfile):
    """Ornstein-Uhlenbeck w' = -w/tau + noise, 정상 상태 표준편차 sigma. 호출 사이를 정확히 이산화하고 seed 를 쓴다.
    같은 호출 시각 열이면 결과가 같다. 시각이 뒤로 가면 처음부터 다시 시작한다."""
    name = "ou"

    def __init__(self, cfg, seed: int | None = None):
        self.sigma = np.asarray(cfg["sigma"], dtype=float)
        self.tau = float(cfg["tau"])
        self.seed = int(cfg.get("seed", 0) if seed is None else seed)
        self.reset()

    def reset(self):
        self.rng = np.random.default_rng(self.seed)
        self.t_last = None
        self.x = np.zeros(3)

    def sample(self, t_rel, st=None, w_opt=None):
        if self.t_last is None or t_rel < self.t_last:
            self.reset()
            self.t_last = t_rel
            return self.x.copy()
        dt = t_rel - self.t_last
        if dt > 0.0:
            a = math.exp(-dt / self.tau)
            self.x = a * self.x + self.sigma * math.sqrt(max(1.0 - a * a, 0.0)) * self.rng.standard_normal(3)
            self.t_last = t_rel
        return self.x.copy()


PROFILES = {"sine": SineProfile, "sinusoid": SineProfile, "opt": OptProfile, "step": StepProfile,
            "pulse": PulseProfile, "burst": PulseProfile, "ramp": RampProfile, "ou": OUProfile}
_CFG_KEY = {"sinusoid": "sine", "burst": "pulse"}


def make_profile(cfg_attack: dict, seed: int | None = None) -> AttackProfile:
    name = cfg_attack["profile"]
    if name not in PROFILES:
        raise ValueError(f"unknown attack profile {name!r}; choose from {sorted(PROFILES)}")
    sub = cfg_attack.get(_CFG_KEY.get(name, name), {})
    if name == "ou":
        return OUProfile(sub, seed)
    return PROFILES[name](sub)
