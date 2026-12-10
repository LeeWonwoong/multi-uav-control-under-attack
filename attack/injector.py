"""Attack injector. position controller 와 guidance/actuation 사이에 놓인다.

site 'accel_cmd' (기본): position tick 마다 a_bar = a_cmd + w. 제어기는 w 를 보지 못한다.
site 'ext_force' (numpy 전용): a_bar = a_cmd 그대로 두고, plant 가 plant 주기로 ext_accel(t, st) 를 통해
                 m*w 를 외력으로 받는다 (QuadPlant.step(..., ext_accel_ned)).
"""
from __future__ import annotations

import numpy as np

from common.types import AttackSample

from .profiles import Window, make_profile

SITES = ("accel_cmd", "ext_force")


class AttackInjector:
    def __init__(self, cfg_attack: dict, controller=None, seed: int | None = None):
        self.cfg = cfg_attack
        self.enabled = bool(cfg_attack.get("enabled", False))
        self.site = str(cfg_attack.get("site", "accel_cmd"))
        if self.site not in SITES:
            raise ValueError(f"attack site must be one of {SITES}, got {self.site!r}")
        w = cfg_attack["window"]
        self.window = Window(w["t0"], w["t1"], w["ramp"], cfg_attack.get("gain", 1.0))
        self.profile = make_profile(cfg_attack, seed)
        self.w_max = float(cfg_attack.get("w_max", np.inf))
        self.controller = controller
        self.last = AttackSample(site=self.site)

    def w_at(self, t: float, st=None, w_opt=None):
        """trajectory 시각 t 의 (w (3,), on). w = window x profile, |w| 는 w_max 로 자른다."""
        if not self.enabled:
            return np.zeros(3), False
        g, on = self.window.factor(t)
        if not on:
            return np.zeros(3), False
        w = g * self.profile.sample(t - self.window.t0, st, w_opt)
        n = float(np.linalg.norm(w))
        if n > self.w_max:
            w = w * (self.w_max / n)
        return w, True

    def apply(self, t_traj: float, a_cmd, st=None, w_opt=None):
        """position tick 한 번. (a_bar (3,), AttackSample) 을 돌려준다. a_cmd 는 바꾸지 않는다."""
        a_cmd = np.asarray(a_cmd, dtype=float)
        w, on = self.w_at(t_traj, st, w_opt)
        if self.site == "accel_cmd":
            a_bar = a_cmd + w
        else:
            a_bar = a_cmd.copy()
        self.last = AttackSample(t=float(t_traj), w=w, site=self.site, on=on)
        return a_bar, self.last

    def ext_accel(self, t_traj: float, st=None) -> np.ndarray:
        """plant 주기 외부 가속 [m/s^2 NED]. site ext_force 일 때만 0 이 아니다."""
        if self.site != "ext_force" or not self.enabled:
            return np.zeros(3)
        return self.w_at(t_traj, st, None)[0]
