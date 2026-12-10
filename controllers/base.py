"""위치 · 자세 제어기가 구현해야 할 인터페이스와 이름으로 제어기를 만드는 함수."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from common.types import AccelCmd, AttRef, AttState, Ref, State

FRAMES = ("euler", "body")
ATT_CONTROLLERS = ("px4", "baseline_pd", "lqr", "lqi", "sdre", "sdre_lqi", "smc", "adp")
PX4_ATT_WIRINGS = ("px4", "A", "att")   # PX4 자체 attitude/rate loop 가 자세를 잡는 wiring


class PositionController(ABC):
    name = "base"

    def __init__(self, cfg: dict, veh, dt: float):
        self.cfg = cfg
        self.veh = veh
        self.dt = float(dt)
        if not self.dt > 0.0:
            raise ValueError("dt must be > 0")

    def reset(self, st: State, ref: Ref) -> None:
        """자체 제어기가 제어를 넘겨받을 때(TRACK 시작, trip 뒤) 호출한다. 적분기는 여기서 초기화한다."""

    @abstractmethod
    def compute(self, st: State, ref: Ref, dt: float) -> AccelCmd:
        """a_cmd = a_r + u_fb (3,) [m/s^2], NED, 중력 제외. dt = 위치 루프 공칭 주기 1/rate_hz [s]."""

    def worst_case_w(self, st: State, ref: Ref):
        """H∞ 전용. attack profile 'opt' 가 쓰는 최악 공격 w* (3,) [m/s^2] NED. 그 밖의 제어기는 None."""
        return None

    def d_accel_cmd(self, st: State, ref: Ref):
        """선택. Θ_d 해석 미분에 쓰는 d/dt a_cmd (3,) (docs/CMD_FILTER.md §3-4). 없으면 None."""
        return None

    def on_ekf_reset(self, dxy: np.ndarray, dz: float) -> None:
        """PX4 EKF 위치 reset (VehicleLocalPosition.delta_xy/z, new = old + delta).

        node 가 기준(trajectory home, start/hold 점)을 같은 delta 만큼 이미 옮기므로 e = p - p_r 은 변하지 않는다.
        제어기가 절대 위치로 들고 있는 상태만 옮긴다. e_p 적분기는 옮길 필요가 없다."""

    def diagnostics(self) -> dict:
        return {}


class AttitudeController(ABC):
    name = "base"
    output_frame = "euler"

    def __init__(self, cfg: dict, veh, dt: float):
        self.cfg = cfg
        self.veh = veh
        self.dt = float(dt)
        frame = cfg.get("output_frame", self.output_frame)
        if frame not in FRAMES:
            raise ValueError(f"attitude output_frame must be one of {FRAMES}, got {frame!r}")
        self.output_frame = frame

    def reset(self, att: AttState, ref: AttRef, trim_body: np.ndarray | None = None) -> None:
        """wiring att 에서 C/D 로 넘어갈 때 호출한다. 적분기와 trim 을 초기화한다.

        trim_body: (3,) [N m] body FRD. handover 직전 PX4 rate controller 가 평균으로 낸 토크
        (/fmu/out/vehicle_torque_setpoint 평균, Normalizer.denormalize) 또는 None. LQI 는 적분기 초기값으로 쓸 수 있고,
        'euler' 출력 제어기는 u_r = T(Θ)^T τ (frames.T_euler) 로 바꿔 쓴다."""

    @abstractmethod
    def compute(self, att: AttState, ref: AttRef, dt: float) -> np.ndarray:
        """self.output_frame 좌표의 토크 (3,) [N m], feed-forward 포함."""

    def diagnostics(self) -> dict:
        return {}


class Px4Attitude(AttitudeController):
    """att_controller 'px4'. PX4 자체 attitude + rate controller 가 자세를 잡는다(wiring px4 | A | att).

    compute() 는 0 을 낸다. 로그 열 ua*, tb* 는 0 이고, tn* 에는 0 토크를 정규화한 값(일정한 COM offset)만 남는다.
    이 wiring 들에서는 기체에 전달되지 않는다. C/D 에서는 자체 토크가 곧 명령이므로 make_controllers 가 거부한다."""
    name = "px4"

    def compute(self, att, ref, dt):
        return np.zeros(3)

    def diagnostics(self):
        return {"note": "PX4 flies the attitude; our attitude loop is off"}


def attitude_controller_name(cfg: dict) -> str:
    """실제로 쓰는 자세 제어기 이름.

    cfg['att_controller'](main.py --att-controller 또는 profile 키: px4 | baseline_pd | lqr | lqi | sdre | sdre_lqi | smc | adp)
    가 있으면 그 값, 없으면 위치 제어기 cfg['controller'] 에 따른 기본값이다. baseline_pd 는 baseline_pd,
    lqr | lqi | hinf | mpc 는 lqr, smc 는 smc, adp 는 adp. 자세 LQI · SDRE 는 기본값으로 고르지 않고 명시할 때만 쓴다."""
    explicit = cfg.get("att_controller")
    if explicit:
        return str(explicit)
    name = cfg["controller"]
    return "lqr" if name in ("lqi", "hinf", "mpc") else name


def att_wiring_conflict(cfg: dict) -> str | None:
    """이 wiring 에서 자세 제어기를 쓸 수 없는 이유. 문제가 없으면 None."""
    if attitude_controller_name(cfg) == "px4" and cfg.get("wiring") not in PX4_ATT_WIRINGS:
        return (f"att_controller px4 needs a wiring in which PX4 flies the attitude {PX4_ATT_WIRINGS}; "
                f"wiring {cfg.get('wiring')} sends OUR torque/motor command, so it needs baseline_pd | lqr | lqi | sdre | sdre_lqi | smc | adp")
    return None


def make_position_controller(name: str, cfg_position: dict, veh, dt: float) -> PositionController:
    if name == "baseline_pd":
        from .baseline_pd import BaselinePositionPD
        return BaselinePositionPD(cfg_position, veh, dt)
    if name == "lqr":
        from .position_lqr import PositionLQR
        return PositionLQR(cfg_position, veh, dt)
    if name == "lqi":
        from .position_lqi import PositionLQI
        return PositionLQI(cfg_position, veh, dt)
    if name == "hinf":
        from .position_hinf import PositionHinf
        return PositionHinf(cfg_position, veh, dt)
    if name == "mpc":
        from .position_mpc import PositionMPC
        return PositionMPC(cfg_position, veh, dt)
    if name == "smc":
        from .position_smc import PositionSMC
        return PositionSMC(cfg_position, veh, dt)
    if name == "adp":
        from .adp_reference import PositionADP
        return PositionADP(cfg_position, veh, dt)
    raise ValueError(f"unknown position controller {name!r} ({' | '.join(POS_CONTROLLERS)})")


def make_controllers(cfg: dict, veh=None):
    """조합된 profile 의 (위치, 자세) 제어기. dt 는 검증한 루프 주기에서 온다.

    위치는 cfg['controller'], 자세는 attitude_controller_name(cfg) 로 고른다."""
    from common.params import validate_rates, vehicle_params
    rates = validate_rates(cfg)
    why = att_wiring_conflict(cfg)
    if why:
        raise ValueError(why)
    veh = veh or vehicle_params(cfg["vehicle"], cfg.get("sources", {}).get("vehicle"))
    pos = make_position_controller(cfg["controller"], cfg["position"], veh, rates["dt_pos"])
    att = make_attitude_controller(attitude_controller_name(cfg), cfg["attitude"], veh, rates["dt_att"])
    return pos, att


def make_attitude_controller(name: str, cfg_attitude: dict, veh, dt: float) -> AttitudeController:
    """'px4' 는 PX4 가 자세를 잡는다. lqr | lqi 는 호버 선형화 설계(config/attitude.yaml, DARE 한 번으로 이득 계산),
    sdre | sdre_lqi 는 같은 Q, R 로 매 tick Riccati 식을 다시 푼다."""
    if name == "px4":
        return Px4Attitude(cfg_attitude, veh, dt)
    if name == "baseline_pd":
        from .baseline_pd import BaselineAttitudePD
        return BaselineAttitudePD(cfg_attitude, veh, dt)
    if name == "lqr":
        from .attitude_lqr import AttitudeLQR
        return AttitudeLQR(cfg_attitude, veh, dt)
    if name == "lqi":
        from .attitude_lqi import AttitudeLQI
        return AttitudeLQI(cfg_attitude, veh, dt)
    if name in ("sdre", "sdre_lqi"):
        from .attitude_sdre import AttitudeSDRE, AttitudeSDRELQI
        return (AttitudeSDRE if name == "sdre" else AttitudeSDRELQI)(cfg_attitude, veh, dt)
    if name == "smc":
        from .attitude_smc import AttitudeSMC
        return AttitudeSMC(cfg_attitude, veh, dt)
    if name == "adp":
        from .adp_reference import AttitudeADP
        return AttitudeADP(cfg_attitude, veh, dt)
    raise ValueError(f"unknown attitude controller {name!r} ({' | '.join(ATT_CONTROLLERS)})")


POS_CONTROLLERS = ("baseline_pd", "lqr", "lqi", "hinf", "mpc", "smc", "adp")
