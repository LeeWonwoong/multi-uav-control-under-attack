"""간단한 바람 모델 (numpy 전용, 기본 꺼짐). 풍속 W = mean + OU 난류 (축마다 표준편차 sigma, 시정수 tau).
기체에 걸리는 힘 F = c_drag |W - v| (W - v) [N, NED]. c_drag = 0.0314 는 RHUKF simulator (연구실 Isaac 시뮬레이터,
run_sim.py) 의 항력식 F = 0.5 rho Cd A V^2 에 A 0.04, Cd 1.28, rho 1.225 를 넣은 값이다.
선택 구간 t0 / t1 [s] (sim 시각): t0 <= t < t1 에서만 분다 (돌풍 시나리오). 생략하면 항상 분다."""
from __future__ import annotations

import math

import numpy as np


class OUWind:
    def __init__(self, cfg: dict, seed: int = 0):
        cfg = cfg or {}
        self.enable = bool(cfg.get("enable", False))
        self.mean = np.asarray(cfg.get("mean_ned", [0.0, 0.0, 0.0]), dtype=float)
        self.sigma = np.asarray(cfg.get("sigma", [0.0, 0.0, 0.0]), dtype=float)
        self.tau = float(cfg.get("tau", 1.0))
        self.c = float(cfg.get("c_drag", 0.0))
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(3)
        self.t0 = None if cfg.get("t0") is None else float(cfg["t0"])
        self.t1 = None if cfg.get("t1") is None else float(cfg["t1"])

    def force_ned(self, t: float, dt: float, v_ned=None) -> np.ndarray:
        if not self.enable:
            return np.zeros(3)
        a = math.exp(-dt / self.tau)
        self.x = a * self.x + self.sigma * math.sqrt(max(1.0 - a * a, 0.0)) * self.rng.standard_normal(3)
        if (self.t0 is not None and t < self.t0) or (self.t1 is not None and t >= self.t1):
            return np.zeros(3)
        rel = self.mean + self.x - (np.zeros(3) if v_ned is None else np.asarray(v_ned, float))
        return self.c * float(np.linalg.norm(rel)) * rel
