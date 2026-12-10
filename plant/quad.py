"""Isaac Q250 구성 (docs/reference/isaac_pegasus_q250.py) 을 모사 PX4 뒤에 둔 numpy 6-DOF 검증 plant.

ActuatorInput.kind 별 명령 경로:
  'tq'  (wiring C): Px4AllocEmu (CA geometry + 순차 desaturation) 가 (tau_n, thr_n) 를 u 로 바꾸고 다음 명령까지
                    유지한다 (PX4 allocator 는 torque setpoint 가 올 때마다 돈다, ControlAllocator.cpp)
  'mot' (wiring D): u 를 그대로 쓴다
  'acc' / 'att' / 'pos': plant step 마다 Px4InnerEmu (PositionControl / AttitudeControl / RateControl) 뒤 allocator
rotor: Pegasus 모델 (u 에 THR_MDL_FAC 역함수, w = 1000 x + 100, 1차 지연, kf w^2) 또는 선형 모델 (실기 근사).
강체 (RK4, step 동안 wrench 유지): NED 위치/속도, quaternion FRD 에서 NED, body rate FRD.
  m v_dot = R [0,0,-sum f] + R F_drag_body + m g e3 + F_ext + F_wind,   F_drag_body = -drag (.) R^T v  (대지 속도)
  I w_dot = tau - w x I w,  tau = sum r_i x [0,0,-f_i] + [0,0,sum q_i] + K_couple * sum f + tau_dist
"""
from __future__ import annotations

import collections
import math
from dataclasses import dataclass, field

import numpy as np

from common.frames import euler_to_quat, quat_to_euler
from common.types import NAV_OFFBOARD, VehicleState

from .px4_alloc import Px4AllocEmu
from .px4_inner import Px4InnerEmu
from .rotor import LinearRotorModel, PegasusRotorModel
from .wind import OUWind


@dataclass
class ActuatorInput:
    kind: str = "tq"                                       # 'tq' | 'mot' | 'acc' | 'att' | 'pos'
    tau_n: np.ndarray = field(default_factory=lambda: np.zeros(3))
    thr_n: float = 0.0
    u_motor: np.ndarray = field(default_factory=lambda: np.zeros(4))
    acc_sp: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw_sp: float = 0.0
    q_d: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    thr_att: float = 0.0
    p_sp: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v_sp: np.ndarray | None = None
    a_ff: np.ndarray | None = None


def _qmul_vec(q, w):
    """q (x) [0, w] (quaternion 곱)."""
    qw, qx, qy, qz = q
    wx, wy, wz = w
    return np.array([-qx * wx - qy * wy - qz * wz,
                     qw * wx + qy * wz - qz * wy,
                     qw * wy - qx * wz + qz * wx,
                     qw * wz + qx * wy - qy * wx])


def _R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class QuadPlant:
    def __init__(self, veh_plant, sim_cfg: dict | None = None, seed: int = 0):
        sim_cfg = sim_cfg or {}
        self.veh = veh_plant
        pl = veh_plant.plant
        self.model = str(pl["model"])
        if self.model == "pegasus_px4":
            self.rotor = PegasusRotorModel(pl)
        elif self.model == "linear_px4":
            self.rotor = LinearRotorModel(pl)
        else:
            raise ValueError(f"unknown plant model {self.model!r}")
        self.m = float(veh_plant.mass)
        self.g = float(pl.get("g", veh_plant.g))
        self.I = np.asarray(pl.get("inertia_total", veh_plant.inertia), dtype=float)
        self.xy = np.asarray(pl["rotor_xy_phys"], dtype=float)
        self.drag = np.asarray(pl.get("drag_body", [0.0, 0.0, 0.0]), dtype=float)
        self.K = np.asarray(pl.get("coupling_K", [0.0, 0.0, 0.0]), dtype=float)
        self.tau_dist = (np.asarray(pl.get("hover_tau_dist_obs", [0, 0, 0]), dtype=float)
                         if bool(pl.get("apply_tau_dist", False)) else np.zeros(3))
        self.alloc = Px4AllocEmu(veh_plant)
        self.inner = Px4InnerEmu(veh_plant)
        sens = veh_plant.sensor or {}
        self.att_period = 1.0 / float(sens.get("att_rate_hz", 1000.0))
        self.pos_period = 1.0 / float(sens.get("pos_rate_hz", 1000.0))
        self.gyro_sigma = np.asarray(sens.get("gyro_sigma", [0, 0, 0]), dtype=float)
        self.euler_sigma = np.asarray(sens.get("euler_sigma", [0, 0, 0]), dtype=float)
        self.pos_sigma = np.asarray(sens.get("pos_sigma", [0, 0, 0]), dtype=float)
        self.vel_sigma = np.asarray(sens.get("vel_sigma", [0, 0, 0]), dtype=float)
        self.delay = float(sens.get("delay_s", 0.0))
        # 백색 잡음 위에 얹는 느린 추정 오차 (1차 Gauss-Markov): n_{k+1} = phi n_k + sigma sqrt(1 - phi^2) w,
        # phi = exp(-dt/tau), dt = 실제 샘플 간격. t = 0 부터 정상 상태로 시작한다.
        # 키는 <pos|vel|euler>_gm_sigma / _gm_tau (config/sensor_noise.yaml). RNG 를 따로 써서 이 항을 켜고 꺼도
        # 같은 run 의 백색 잡음 값은 바뀌지 않는다.
        self._gm_par = {}
        for key in ("pos", "vel", "euler"):
            sig = np.asarray(sens.get(f"{key}_gm_sigma", [0, 0, 0]), dtype=float)
            if np.any(sig > 0.0):
                tau = np.asarray(sens.get(f"{key}_gm_tau", [0, 0, 0]), dtype=float)
                if sig.shape != (3,) or tau.shape != (3,) or np.any(tau[sig > 0.0] <= 0.0):
                    raise ValueError(f"sensor.{key}_gm_sigma/_gm_tau must be (3,) with tau > 0 where sigma > 0")
                self._gm_par[key] = (sig, np.where(tau > 0.0, tau, 1.0))
        self.rng = np.random.default_rng(seed)
        self.rng_gm = np.random.default_rng(seed + 2)
        self.wind = OUWind(sim_cfg.get("wind"), seed + 1)
        self._last_cmd = None
        self._u_hold = np.zeros(4)
        self.reset(np.zeros(3), 0.0)

    # ---------------------------------------------------------------- state
    def reset(self, p0, yaw0: float = 0.0, hover: bool = True):
        self.t = 0.0
        self.p = np.asarray(p0, dtype=float).copy()
        self.v = np.zeros(3)
        self.q = euler_to_quat([0.0, 0.0, yaw0])
        self.om = np.zeros(3)
        self.f = np.zeros(4)
        self.qr = np.zeros(4)
        self.inner.reset()
        self._hist = collections.deque()
        self._meas = {"att": None, "pos": None}
        self._t_meas = {"att": -1e9, "pos": -1e9}
        self._gm_n = {k: sig * self.rng_gm.standard_normal(3) for k, (sig, _) in self._gm_par.items()}
        if hover:
            T = self.m * self.g
            E = self.force_alloc()
            tau0 = -self.K * T - self.tau_dist
            f = np.linalg.solve(E, np.r_[tau0, T])
            self.rotor.reset_to_forces(f)
            self.f = f.copy()
            self.qr = self.rotor.yaw_sign * self.rotor.km_ratio * f
            self._u_hold = np.full(4, float(self.veh.hover_thrust))

    def force_alloc(self):
        """[tau; F] = E f 의 E. PX4 CA geometry 가 아니라 물리 rotor 위치 (COM 기준) 와 rotor yaw 비를 쓴다."""
        return np.vstack([-self.xy[:, 1], self.xy[:, 0], self.rotor.yaw_sign * self.rotor.km_ratio,
                          np.ones(len(self.xy))])

    def wrench(self, f, qr):
        T = float(np.sum(f))
        tau = np.array([np.sum(-self.xy[:, 1] * f), np.sum(self.xy[:, 0] * f), np.sum(qr)])
        return T, tau + self.K * T + self.tau_dist

    # ---------------------------------------------------------------- dynamics
    def _deriv(self, p, v, q, om, T, tau, F_ext):
        R = _R(q)
        vb = R.T @ v
        Fb = np.array([0.0, 0.0, -T]) - self.drag * vb
        a = (R @ Fb + F_ext) / self.m
        a[2] += self.g
        qd = 0.5 * _qmul_vec(q, om)
        Iom = self.I * om
        omd = (tau - np.cross(om, Iom)) / self.I
        return v, a, qd, omd

    def motor_command(self, cmd: ActuatorInput, dt: float):
        if cmd.kind == "tq":
            if cmd is not self._last_cmd:
                self._u_hold = self.alloc(cmd.tau_n, cmd.thr_n)
                self._last_cmd = cmd
            return self._u_hold
        if cmd.kind == "mot":
            return np.clip(np.asarray(cmd.u_motor, dtype=float), 0.0, 1.0)
        tau_n, thr_n = self.inner(cmd, self.q, self.om, self.p, self.v, dt)
        self._last_cmd = cmd
        self._u_hold = self.alloc(tau_n, thr_n)
        return self._u_hold

    def step(self, dt: float, cmd: ActuatorInput, ext_accel_ned=None):
        u = self.motor_command(cmd, dt)
        self.f, self.qr = self.rotor.step(u, dt)
        T, tau = self.wrench(self.f, self.qr)
        F_ext = np.zeros(3) if ext_accel_ned is None else self.m * np.asarray(ext_accel_ned, dtype=float)
        F_ext = F_ext + self.wind.force_ned(self.t, dt, self.v)
        p, v, q, om = self.p, self.v, self.q, self.om
        k1 = self._deriv(p, v, q, om, T, tau, F_ext)
        h2 = 0.5 * dt
        k2 = self._deriv(p + h2 * k1[0], v + h2 * k1[1], q + h2 * k1[2], om + h2 * k1[3], T, tau, F_ext)
        k3 = self._deriv(p + h2 * k2[0], v + h2 * k2[1], q + h2 * k2[2], om + h2 * k2[3], T, tau, F_ext)
        k4 = self._deriv(p + dt * k3[0], v + dt * k3[1], q + dt * k3[2], om + dt * k3[3], T, tau, F_ext)
        s = dt / 6.0
        self.p = p + s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        self.v = v + s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        q = q + s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        self.q = q / math.sqrt(float(q @ q))
        self.om = om + s * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        self.t += dt
        self.last_u = u
        if self.delay > 0.0:
            self._hist.append((self.t, self.p.copy(), self.v.copy(), self.q.copy(), self.om.copy()))
            while len(self._hist) > 2 and self._hist[1][0] <= self.t - self.delay:
                self._hist.popleft()

    # ---------------------------------------------------------------- outputs
    def accel(self, cmd_u=None):
        """현재 선가속도와 각가속도 (시험용)."""
        T, tau = self.wrench(self.f, self.qr)
        _, a, _, omd = self._deriv(self.p, self.v, self.q, self.om, T, tau, np.zeros(3))
        return a, omd

    def _snapshot(self, t):
        if self.delay <= 0.0 or not self._hist:
            return self.p, self.v, self.q, self.om
        for rec in reversed(self._hist):
            if rec[0] <= t - self.delay + 1e-12:
                return rec[1], rec[2], rec[3], rec[4]
        rec = self._hist[0]
        return rec[1], rec[2], rec[3], rec[4]

    def _gm(self, key: str, dt: float):
        """`key` 의 느린 오차를 dt 만큼 진행해 돌려준다 ((3,), 그 GM 항이 꺼져 있으면 0.0)."""
        if key not in self._gm_par:
            return 0.0
        sig, tau = self._gm_par[key]
        phi = np.exp(-max(float(dt), 0.0) / tau)
        self._gm_n[key] = phi * self._gm_n[key] + sig * np.sqrt(1.0 - phi * phi) * self.rng_gm.standard_normal(3)
        return self._gm_n[key]

    def measure(self, t: float) -> VehicleState:
        """센서 모델. sensor.att_rate_hz / pos_rate_hz 로 sample-and-hold, 백색 잡음 + 선택 Gauss-Markov 잡음,
        선택 지연."""
        p, v, q, om = self._snapshot(t)
        if t - self._t_meas["att"] >= self.att_period - 1e-9 or self._meas["att"] is None:
            dt = self.att_period if self._meas["att"] is None else t - self._t_meas["att"]
            eul = quat_to_euler(q) + self.euler_sigma * self.rng.standard_normal(3) + self._gm("euler", dt)
            self._meas["att"] = (eul, q.copy(), om + self.gyro_sigma * self.rng.standard_normal(3), t)
            self._t_meas["att"] = t
        if t - self._t_meas["pos"] >= self.pos_period - 1e-9 or self._meas["pos"] is None:
            dt = self.pos_period if self._meas["pos"] is None else t - self._t_meas["pos"]
            self._meas["pos"] = (p + self.pos_sigma * self.rng.standard_normal(3) + self._gm("pos", dt),
                                 v + self.vel_sigma * self.rng.standard_normal(3) + self._gm("vel", dt), t)
            self._t_meas["pos"] = t
        eul, qm, omm, ta = self._meas["att"]
        pm, vm, tp = self._meas["pos"]
        st = VehicleState(ok=True, p=pm.copy(), v=vm.copy(), Th=eul.copy(), q=qm.copy(), omega=omm.copy(),
                          nav_state=NAV_OFFBOARD, nav_state_user_intention=NAV_OFFBOARD, armed=True,
                          xy_valid=True, z_valid=True, heading=float(eul[2]),
                          t_att_us=int(round(ta * 1e6)), t_pos_us=int(round(tp * 1e6)), t_rx=t, t_att_rx=t)
        return st

    def truth(self) -> dict:
        return {"p": self.p.copy(), "v": self.v.copy(), "q": self.q.copy(), "omega": self.om.copy(),
                "euler": quat_to_euler(self.q), "w_rotor": None if self.rotor.w is None else np.array(self.rotor.w),
                "f_rotor": self.f.copy()}
