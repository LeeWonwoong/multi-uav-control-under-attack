"""loop 사이를 오가는 내부 신호 (docs/TOPICS.md §2).

배열은 모두 np.ndarray float64, SI 단위, 관성 NED / body FRD, Euler ZYX [roll, pitch, yaw] rad.
"참고 구현" 은 docs/reference/singleUAV_offboard_adp.py 를 뜻한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# PX4 protocol 상수. 튜닝 값이 아니다.
NAV_OFFBOARD, NAV_LOITER, NAV_TAKEOFF, NAV_LAND = 14, 4, 17, 18
ARMING_ARMED = 2
NAV_NAMES = {0: "MANUAL", 1: "ALTCTL", 2: "POSCTL", 3: "AUTO.MISSION", 4: "AUTO.LOITER",
             5: "AUTO.RTL", 10: "ACRO", 12: "DESCEND", 13: "TERMINATION", 14: "OFFBOARD",
             15: "STAB", 17: "AUTO.TAKEOFF", 18: "AUTO.LAND", 19: "AUTO.FOLLOW_TARGET",
             20: "AUTO.PRECLAND", 21: "ORBIT", 22: "AUTO.VTOL_TAKEOFF"}
SAMPLE_KEYS = ("pos", "att", "rate")


def _z3():
    return np.zeros(3)


@dataclass
class State:
    """제어기 입력 (numpy sim 과 ROS 공통)."""
    t: float = 0.0                                   # s (PX4 timestamp_sample/1e6 또는 sim 시각)
    p: np.ndarray = field(default_factory=_z3)       # m NED
    v: np.ndarray = field(default_factory=_z3)       # m/s NED
    euler: np.ndarray = field(default_factory=_z3)   # rad
    omega: np.ndarray = field(default_factory=_z3)   # rad/s FRD
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    valid: bool = True

    @property
    def x(self):
        return np.hstack([self.p, self.v])


# 참고 구현 VehicleState 를 옮기고 q, nav_state_user_intention, reset counter, sample 시각을 더했다
@dataclass
class VehicleState:
    ok: bool = False
    p: np.ndarray = field(default_factory=_z3)
    v: np.ndarray = field(default_factory=_z3)
    Th: np.ndarray = field(default_factory=_z3)
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    omega: np.ndarray = field(default_factory=_z3)
    nav_state: int = -1
    nav_state_user_intention: int = -1
    armed: bool = False
    failsafe: bool = False
    xy_valid: bool = False
    z_valid: bool = False
    heading: float = 0.0
    ref_alt: float = 0.0
    ref_lat: float = float('nan')     # EKF local 원점 (WGS84 deg). xy_global 일 때 유효 (swarm 공통 좌표계용)
    ref_lon: float = float('nan')
    xy_global: bool = False
    z_global: bool = False
    xy_reset_counter: int = 0
    z_reset_counter: int = 0
    delta_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    delta_z: float = 0.0
    t_att_us: int | None = None      # 마지막 vehicle_attitude timestamp_sample [us] (attitude tick 시각)
    t_pos_us: int | None = None      # 마지막 local_position timestamp_sample [us]
    t_rx: float | None = None        # position 수신 시각 (monotonic s), stale 판정용
    t_att_rx: float | None = None    # attitude 수신 시각 (monotonic s)
    ts: dict = field(default_factory=lambda: {k: None for k in SAMPLE_KEYS})
    lag: dict = field(default_factory=lambda: {k: 0 for k in SAMPLE_KEYS})
    rx: dict = field(default_factory=lambda: {k: None for k in SAMPLE_KEYS})
    cnt: dict = field(default_factory=lambda: {k: 0 for k in SAMPLE_KEYS})
    # SYNCT 튐을 없앤 timestamp_sample 연속 사본 (common/stamp_clock.py) 과 튐 횟수.
    # 출처가 채우지 않으면 (numpy plant, fake link) None / 0 이고, 쓰는 쪽은 t_att_us / t_pos_us 로 대신한다.
    tc: dict = field(default_factory=lambda: {k: None for k in SAMPLE_KEYS})
    jumps: dict = field(default_factory=lambda: {k: 0 for k in SAMPLE_KEYS})
    t_att_c_us: int | None = None    # 연속 attitude stamp [us], node 의 tick 시각
    t_pos_c_us: int | None = None    # 연속 position stamp [us]

    @property
    def x(self):
        return np.hstack([self.p, self.v])

    def state(self) -> State:
        t = (self.t_att_us if self.t_att_us is not None else (self.t_pos_us or 0)) * 1e-6
        return State(t=t, p=self.p.copy(), v=self.v.copy(), euler=self.Th.copy(), omega=self.omega.copy(),
                     q=self.q.copy(), valid=bool(self.ok and self.xy_valid and self.z_valid))


@dataclass
class Ref:
    """기준 궤적 값. 참고 구현 Ref 에 jerk 와 yaw 미분을 더했다. NED."""
    t: float = 0.0
    p: np.ndarray = field(default_factory=_z3)
    v: np.ndarray = field(default_factory=_z3)
    a: np.ndarray = field(default_factory=_z3)
    j: np.ndarray = field(default_factory=_z3)
    yaw: float = 0.0
    yaw_rate: float = 0.0
    yaw_acc: float = 0.0

    @property
    def x_r(self):
        return np.hstack([self.p, self.v])


@dataclass
class AccelCmd:
    """position controller 출력. a_cmd = a_r + u_fb, m/s^2 NED, 중력 제외."""
    t: float = 0.0
    a_cmd: np.ndarray = field(default_factory=_z3)
    u_fb: np.ndarray = field(default_factory=_z3)
    info: dict = field(default_factory=dict)


@dataclass
class AttackSample:
    t: float = 0.0
    w: np.ndarray = field(default_factory=_z3)       # m/s^2 NED
    site: str = "accel_cmd"
    on: bool = False


@dataclass
class GuidanceOut:
    """position tick 결과 (attack, clip, inversion 순서)."""
    t: float = 0.0
    a_bar: np.ndarray = field(default_factory=_z3)   # a_cmd + w (accel_cmd) 또는 a_cmd (ext_force), clip 전
    a_lim: np.ndarray = field(default_factory=_z3)   # clip_acc 뒤 (wiring A 로 보내는 값, inversion 입력)
    theta_d: np.ndarray = field(default_factory=_z3)
    F: float = 0.0                                   # N, m*||n||
    thr: float = 0.0                                 # 기준 정규화 thrust u_h*||n||/g, clip 적용
    yaw: float = 0.0
    flags: dict = field(default_factory=dict)


@dataclass
class AttState:
    t: float = 0.0
    euler: np.ndarray = field(default_factory=_z3)
    euler_dot: np.ndarray = field(default_factory=_z3)   # T(Theta)^-1 omega
    omega: np.ndarray = field(default_factory=_z3)
    q: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))


@dataclass
class AttRef:
    t: float = 0.0
    theta_d: np.ndarray = field(default_factory=_z3)     # z1 (z1_source=filtered) 또는 유지한 raw Theta_d
    dtheta_d: np.ndarray = field(default_factory=_z3)    # z2 ~ dTheta_d
    ddtheta_d: np.ndarray = field(default_factory=_z3)   # z2dot ~ ddTheta_d
    F: float = 0.0
    thr: float = 0.0
    theta_d_raw: np.ndarray = field(default_factory=_z3)
    z1: np.ndarray = field(default_factory=_z3)


@dataclass
class TorqueCmd:
    t: float = 0.0
    u_att: np.ndarray = field(default_factory=_z3)
    frame: str = "euler"
    tau_body: np.ndarray = field(default_factory=_z3)    # N m FRD, W^T 와 clip 뒤
    tau_norm: np.ndarray = field(default_factory=_z3)
    thr_norm: float = 0.0
    u_motor_pred: np.ndarray = field(default_factory=lambda: np.zeros(4))
    x_pred: np.ndarray = field(default_factory=lambda: np.zeros(4))
    w_pred: np.ndarray = field(default_factory=lambda: np.zeros(4))
    f_pred: np.ndarray = field(default_factory=lambda: np.zeros(4))
    sat: dict = field(default_factory=dict)
