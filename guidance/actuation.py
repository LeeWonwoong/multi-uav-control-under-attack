"""Actuation chain: attitude controller 출력을 body torque 로, 다시 PX4 정규화 값 (tau_n, thr_n) 과 motor 예측으로 바꾼다.

  1. u_att 를 body torque 로: frame 'euler' 면 tau = W^T u_r = T^-T u_r, 'body' 면 tau = u_att. tau_body_max 로 clip.
  2. Normalizer.normalize(tau, thr) 가 (tau_n [-1,1]^3, thr_n [0,1]) 을 만든다. VehicleTorque/ThrustSetpoint 로 나간다.
  3. wiring C: Normalizer.predict(tau_n, thr_n) 가 CA geometry 위에서 PX4 allocation 을 흉내 내 u_i (actuator_motors),
     x_i, omega_i, f_i [N] 를 예측한다(기록, 한계 검사, ulog 와 비교용).
  4. wiring D: Normalizer.own_motor_command(tau, thr) 가 자체 mixer 로 motor 명령을 만든다.
     f = mix_physical(F, I_ratio*tau, E_phys) (물리 rotor geometry, 우선순위 desaturation), omega = sqrt(f/kf),
     x = (omega - w_zero)/w_scale, u = THR_MDL_FAC forward(x). u 가 /fmu/in/actuator_motors 에 실리는 값이고
     PX4 output module 이 이를 역변환한다. rotor geometry 는 isaac_phys normalizer 에만 있으므로
     ActuationChain(own_mixer=True) 는 다른 normalizer 를 거부한다.
Normalizer.denormalize(tau_n, thr_n) 는 body torque 로 되돌리는 역변환이다(handover trim, PX4 torque setpoint 평균).

frame 규칙: 일률 등가 tau^T omega = u_r^T dTheta 에 dTheta = W omega 를 넣으면 tau = W^T u_r 이다.
W 는 회전 행렬이 아니다(W^T != W^-1). hover 에서 W = I 이므로 시험은 기울어진 자세로 한다.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from common.frames import T_euler
from common.types import TorqueCmd

from .mixer import (force_allocation, mix_physical, physical_allocation, px4_allocate, px4_normalized_mixer, thr_fwd,
                    thr_inv)


def euler_to_body_torque(u_r, euler):
    """tau = T(Theta)^-T u_r  (= W^T u_r). LinAlgError (pitch +-90 deg) 이면 0 벡터."""
    try:
        return np.linalg.solve(T_euler(euler).T, np.asarray(u_r, dtype=float))
    except np.linalg.LinAlgError:
        return np.zeros(3)


class Normalizer(ABC):
    mode = "base"

    @abstractmethod
    def normalize(self, tau_body, thr):
        """(body torque [N m] FRD, 정규화 thrust) 를 받아 (tau_n (3,), thr_n, info) 를 반환한다."""

    @abstractmethod
    def predict(self, tau_n, thr_n) -> dict:
        """PX4 allocation 예측: dict(u (4,) actuator_motors, x (4,) output, w (4,) rad/s, f (4,) N, sat)."""

    @abstractmethod
    def denormalize(self, tau_n, thr_n) -> np.ndarray:
        """normalize 의 torque 부분 역변환: (tau_n (3,), thr_n) 에서 body torque (3,) N m FRD."""

    has_motor_geometry = False

    def own_motor_command(self, tau_body, thr) -> dict:
        """wiring D 의 자체 mixer. predict() 와 같은 꼴의 dict 를 반환한다. rotor geometry 가 있는 normalizer 만 구현한다."""
        raise ValueError(f"normalizer '{self.mode}' has no rotor geometry: wiring D (our own mixer) needs isaac_phys")


class IsaacPhysNormalizer(Normalizer):
    """Isaac Q250 기체용 정규화. docs/reference/singleUAV_offboard_adp.py 의 IsaacPlatform.normalize 와 같은 식이고 상수는 YAML 에서 읽는다:
        tau_r = (I_TOTAL/I_nom) tau,  F = 4 kf (w_scale thr_inv(thr) + w_zero)^2,  w^2 = A_phys^-1 [tau_r; F],
        x = (w - w_zero)/w_scale,  u = f x^2 + (1-f) x,  c = M^-1 u, 마지막에 clip."""
    mode = "isaac_phys"

    def __init__(self, veh):
        p = veh.norm["isaac_phys"]
        self.kf, self.km = float(p["kf"]), float(p["km"])
        self.ws, self.wz = float(p["w_scale"]), float(p["w_zero"])
        self.fac = float(p["thr_mdl_fac"])
        self.ct = float(p.get("ct", 6.5))
        self.xy_ca = np.asarray(p["rotor_xy_ca"], float)
        self.rkm = np.asarray(p["rotor_km"], float)
        self.xy_phys = np.asarray(p["rotor_xy_phys"], float)
        self.sgn = np.where(self.rkm > 0, 1.0, -1.0)
        self.M = px4_normalized_mixer(self.xy_ca, self.rkm, self.ct)
        self.Minv = np.linalg.inv(self.M)
        self.A = physical_allocation(self.xy_phys, self.kf, self.km, self.sgn)
        self.Ainv = np.linalg.inv(self.A)
        self.iratio = np.asarray(p["inertia_total"], float) / np.asarray(veh.inertia, float)
        self.w_max = float(veh.plant.get("w_max", np.inf)) if veh.plant else np.inf
        self.airmode = int(veh.plant.get("airmode", 0)) if veh.plant else 0

    def normalize(self, tau_b, thr):
        tau_r = self.iratio * np.asarray(tau_b, dtype=float)
        w_h = self.ws * thr_inv(float(thr), self.fac) + self.wz
        F = 4.0 * self.kf * w_h * w_h
        w2_raw = self.Ainv @ np.r_[tau_r, F]
        w2 = np.maximum(w2_raw, 0.0)
        x = (np.sqrt(w2) - self.wz) / self.ws
        t_mot = self.fac * x * x + (1.0 - self.fac) * x
        c = self.Minv @ t_mot
        info = {"F": float(F), "w2_neg": bool(np.any(w2_raw < 0.0)), "x": x, "u": t_mot,
                "c_raw": c.copy(), "c_clip": bool(np.any(np.abs(c[:3]) > 1.0) or c[3] < 0.0 or c[3] > 1.0)}
        return np.clip(c[:3], -1.0, 1.0), float(np.clip(c[3], 0.0, 1.0)), info

    def predict(self, tau_n, thr_n):
        u, ainfo = px4_allocate(np.r_[tau_n, thr_n], self.M, self.airmode)
        x = thr_inv(u, self.fac)
        w = np.clip(self.ws * x + self.wz, 0.0, self.w_max)
        return {"u": u, "x": x, "w": w, "f": self.kf * w * w, "sat": ainfo["motor_sat"]}

    def denormalize(self, tau_n, thr_n):
        """(tau_n, thr_n) 를 PX4 allocation 으로 Pegasus omega 로 바꾸고, A_phys omega^2 = [tau_r; F] 에서
        tau_b = tau_r / ratio 를 구한다. motor 가 포화되지 않는 동안 normalize() 의 정확한 역이다
        (tests/test_mixer_actuation.py)."""
        w = self.predict(np.asarray(tau_n, float), float(thr_n))["w"]
        return (self.A @ (w * w))[:3] / self.iratio

    has_motor_geometry = True

    def own_motor_command(self, tau_body, thr):
        """wiring D 의 자체 mixer: 물리 geometry 로 rotor 힘을 나눈 뒤 thrust curve 를 적용한다.
            F = 4 kf (w_scale thr_inv(thr) + w_zero)^2 (wiring C 와 같은 총 추력), tau_r = (I_TOTAL/I_nom) tau
            f = mix_physical(F, tau_r, E_phys, f_min, f_max),  E_phys = force_allocation(xy_phys, km/kf, yaw sign)
            omega = sqrt(f/kf), x = (omega - w_zero)/w_scale, u = THR_MDL_FAC forward(x) 를 actuator_motors.control 로 보낸다.
        f_min = kf w_zero^2 (u = 0), f_max = kf min(w_max, w_scale + w_zero)^2 (u = 1). motor i = CA_ROTORi 이며
        rotor_xy_phys / rotor_km 의 순서를 따른다(yaw sign = sign(CA_ROTORi_KM) = Pegasus FLU 의 -rot_dir)."""
        tau_r = self.iratio * np.asarray(tau_body, dtype=float)
        w_h = self.ws * thr_inv(float(thr), self.fac) + self.wz
        F = 4.0 * self.kf * w_h * w_h
        E = force_allocation(self.xy_phys, self.km / self.kf, self.sgn)
        w_top = min(self.w_max, self.ws + self.wz)
        f_min, f_max = self.kf * self.wz ** 2, self.kf * w_top ** 2
        f, minfo = mix_physical(F, tau_r, E, f_min, f_max)
        w = np.sqrt(np.maximum(f, 0.0) / self.kf)
        x = np.clip((w - self.wz) / self.ws, 0.0, 1.0)
        u = np.clip(thr_fwd(x, self.fac), 0.0, 1.0)
        sat = (f <= f_min + 1e-12) | (f >= f_max - 1e-12)
        return {"u": u, "x": x, "w": w, "f": f, "sat": sat, "mix": minfo, "E": E}


class RealGNormalizer(Normalizer):
    """실기용 정규화 (docs/reference/singleUAV_offboard_adp.py 의 RealPlatform.normalize):
    tau_n = clip((tau/I)/G), thr_n = clip(thr) (thrust 는 이미 u_h 로 정규화된 값)."""
    mode = "real_G"

    def __init__(self, veh):
        if veh.G is None:
            raise ValueError("real_G normalization needs vehicle G")
        self.G = np.asarray(veh.G, float)
        self.I = np.asarray(veh.inertia, float)
        g = veh.norm.get("real_G", {})
        self.fac = float(g.get("thr_mdl_fac", 0.0))
        self.C_F = float(veh.C_F) if veh.C_F else np.nan
        self.M = px4_normalized_mixer(np.asarray(g["rotor_xy_ca"], float), np.asarray(g["rotor_km"], float),
                                      float(g.get("ct", 6.5))) if "rotor_xy_ca" in g else None

    def normalize(self, tau_b, thr):
        alpha = np.asarray(tau_b, dtype=float) / self.I
        c = alpha / self.G
        info = {"c_raw": np.r_[c, thr], "c_clip": bool(np.any(np.abs(c) > 1.0)), "w2_neg": False}
        return np.clip(c, -1.0, 1.0), float(np.clip(thr, 0.0, 1.0)), info

    def predict(self, tau_n, thr_n):
        if self.M is None:
            z = np.full(4, np.nan)
            return {"u": z, "x": z, "w": z, "f": z, "sat": np.zeros(4, bool)}
        u, ainfo = px4_allocate(np.r_[tau_n, thr_n], self.M, 0)
        x = thr_inv(u, self.fac)
        return {"u": u, "x": x, "w": np.full(4, np.nan), "f": 0.25 * self.C_F * thr_fwd(x, 0.0), "sat": ainfo["motor_sat"]}

    def denormalize(self, tau_n, thr_n):
        return np.asarray(tau_n, dtype=float) * self.G * self.I


class LinearNormalizer(RealGNormalizer):
    """tau_n = tau/tau_max (1차 근사, 비교용. Isaac 에는 쓰지 않는다)."""
    mode = "linear"

    def __init__(self, veh, tau_max):
        self.tau_max = np.asarray(tau_max, dtype=float)
        self.M, self.C_F, self.fac = None, np.nan, 0.0
        if veh.G is not None and "real_G" in veh.norm:
            super().__init__(veh)

    def normalize(self, tau_b, thr):
        c = np.asarray(tau_b, dtype=float) / self.tau_max
        return np.clip(c, -1.0, 1.0), float(np.clip(thr, 0.0, 1.0)), {"c_raw": c, "c_clip": bool(np.any(np.abs(c) > 1)),
                                                                       "w2_neg": False}

    def denormalize(self, tau_n, thr_n):
        return np.asarray(tau_n, dtype=float) * self.tau_max


def make_normalizer(veh, mode: str | None = None, tau_max=None) -> Normalizer:
    mode = mode or veh.norm["mode"]
    if mode == "isaac_phys":
        return IsaacPhysNormalizer(veh)
    if mode == "real_G":
        return RealGNormalizer(veh)
    if mode == "linear":
        if tau_max is None:
            raise ValueError("linear normalization needs tau_max")
        return LinearNormalizer(veh, tau_max)
    raise ValueError(f"unknown normalization mode {mode!r}")


class ActuationChain:
    """u_att 에서 TorqueCmd 를 만든다(모듈 docstring 참고). attitude tick 마다 한 번 부른다."""

    def __init__(self, veh, att_cfg: dict, normalizer: Normalizer | None = None, own_mixer: bool = False):
        """own_mixer=True (wiring D): TorqueCmd.u_motor_pred/x/w/f 를 자체 mixer (Normalizer.own_motor_command) 가
        만들고, u_motor_pred 가 wiring D 가 보내는 값 그대로다. False (C): PX4 allocation 예측 (Normalizer.predict)."""
        self.veh = veh
        self.tau_max = np.asarray(att_cfg["limits"]["tau_body_max"], dtype=float)
        self.norm = normalizer or make_normalizer(veh)
        self.thr_min, self.thr_max = float(veh.norm["thr_min"]), float(veh.norm["thr_max"])
        self.own_mixer = bool(own_mixer); self.tau_bias = np.zeros(3)   # tau_bias [N m FRD]: handover 때 PX4 에서 잰 hover trim
        if self.own_mixer and not self.norm.has_motor_geometry:
            raise ValueError(f"wiring D (our own mixer) needs rotor geometry: normalization '{self.norm.mode}' has none "
                             "(only isaac_phys targets); use wiring C")

    def __call__(self, t, u_att, frame, euler, thr, F=None) -> TorqueCmd:
        u_att = np.asarray(u_att, dtype=float)
        if frame == "euler":
            tau = euler_to_body_torque(u_att, euler)
        elif frame == "body":
            tau = u_att.copy()
        else:
            raise ValueError(f"output_frame must be 'euler' or 'body', got {frame!r}")
        tau_c = np.clip(tau, -self.tau_max, self.tau_max) + self.tau_bias    # clip 은 제어기 자체 torque 에만 걸고 trim 은 그 뒤에 더한다
        tau_n, thr_n, info = self.norm.normalize(tau_c, thr)
        pred = self.norm.own_motor_command(tau_c, thr) if self.own_mixer else self.norm.predict(tau_n, thr_n)
        sat = {"tau_clip": np.abs(tau) > self.tau_max + 1e-15,
               "thr_clip": bool(thr <= self.thr_min + 1e-12 or thr >= self.thr_max - 1e-12),
               "norm_clip": bool(info.get("c_clip", False)), "motor": np.asarray(pred["sat"], bool),
               "w2_neg": bool(info.get("w2_neg", False))}
        return TorqueCmd(t=float(t), u_att=u_att.copy(), frame=frame, tau_body=tau_c, tau_norm=np.asarray(tau_n, float),
                         thr_norm=float(thr_n), u_motor_pred=np.asarray(pred["u"], float),
                         x_pred=np.asarray(pred["x"], float), w_pred=np.asarray(pred["w"], float),
                         f_pred=np.asarray(pred["f"], float), sat=sat)
