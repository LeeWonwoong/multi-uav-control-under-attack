"""numpy plant 의 rotor 모델.

PegasusRotorModel (isaac 대상): PX4 상대 추력 u 에 THR_MDL_FAC 역함수를 씌워 x 를 얻고, Pegasus 회전수 명령
  w_cmd = w_scale x + w_zero ([w_min, w_max] 로 clip) 에 1차 지연 w += dt/(tau+dt)(w_cmd - w) 를 건다
  (docs/reference/isaac_pegasus_q250.py 의 LaggedQuadraticThrustCurve). 추력 f = kf w^2, 토크 q = km w^2 * yaw_sign.
  yaw_sign (FRD) = -rot_dir_flu (Pegasus rolling moment 는 FLU z 축 기준).
LinearRotorModel (real_q250 근사): u 에 tau 지연, f = (C_F/4) u (THR_MDL_FAC 0), q = yaw_km_eff_m f yaw_sign.
"""
from __future__ import annotations

import numpy as np

from guidance.mixer import thr_inv


class PegasusRotorModel:
    def __init__(self, plant_cfg: dict):
        p = plant_cfg
        self.kf, self.km = float(p["kf"]), float(p["km"])
        self.ws, self.wz = float(p["w_scale"]), float(p["w_zero"])
        self.wmin, self.wmax = float(p.get("w_min", 0.0)), float(p["w_max"])
        self.fac = float(p["thr_mdl_fac"])
        self.tau = float(p["motor_tau"])
        self.yaw_sign = -np.asarray(p["rot_dir_flu"], dtype=float)
        self.w = None

    def w_cmd(self, u):
        x = thr_inv(np.clip(np.asarray(u, dtype=float), 0.0, 1.0), self.fac)
        return np.clip(self.ws * x + self.wz, self.wmin, self.wmax)

    def reset_to_forces(self, f):
        self.w = np.sqrt(np.maximum(np.asarray(f, dtype=float), 0.0) / self.kf)

    def step(self, u, dt):
        wc = self.w_cmd(u)
        if self.w is None or self.tau <= 0.0:
            self.w = wc.copy()
        else:
            self.w = self.w + dt / (self.tau + dt) * (wc - self.w)
        w2 = self.w * self.w
        return self.kf * w2, self.km * w2 * self.yaw_sign

    @property
    def km_ratio(self):
        return self.km / self.kf


class LinearRotorModel:
    def __init__(self, plant_cfg: dict):
        p = plant_cfg
        self.C_F = float(p["C_F"])
        self.fac = float(p.get("thr_mdl_fac", 0.0))
        self.tau = float(p["motor_tau"])
        self.kmr = float(p["yaw_km_eff_m"])
        self.yaw_sign = np.where(np.asarray(p["rotor_km"], dtype=float) > 0, 1.0, -1.0)
        self.u = None
        self.w = None

    def reset_to_forces(self, f):
        self.u = np.asarray(f, dtype=float) / (0.25 * self.C_F)

    def step(self, u, dt):
        uc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        if self.u is None or self.tau <= 0.0:
            self.u = uc.copy()
        else:
            self.u = self.u + dt / (self.tau + dt) * (uc - self.u)
        f = 0.25 * self.C_F * self.u
        return f, self.kmr * f * self.yaw_sign

    @property
    def km_ratio(self):
        return self.kmr
