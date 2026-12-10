"""제어 틱 하나. numpy runner(sim/runner.py)와 ROS node(ros2_pegasus_isaac/node.py)가 같이 쓴다.

틱 안의 순서(docs/TOPICS.md §2): scheduler 가 정한 틱이면 position step, 이어서 attitude step.
  position: Ref, PositionController.compute, AttackInjector.apply (a_bar = a_cmd + w), clip, inversion,
            AttitudeRefBuilder.set_command (Theta_d, F, thr 는 다음 position step 까지 유지)
  attitude: DerivGen (기본 TD), AttRef, AttitudeController.compute, ActuationChain, TorqueCmd
`ours` 가 False 이면(IDLE / ALIGN / HOLD / px4 baseline) position controller 를 부르지 않는다. a_cmd = a_r,
공격 없음. attitude 경로는 그림자로 계속 돌려 handover 가 bumpless 가 되게 한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from attack.injector import AttackInjector
from common.frames import euler_rate, wrap_pi
from common.params import effective_cmd_filter, validate_rates
from common.types import AccelCmd, AttackSample, AttRef, AttState, GuidanceOut, State, TorqueCmd
from guidance.actuation import ActuationChain
from guidance.attitude_ref import AttitudeRefBuilder
from guidance.cmd_filter import make_deriv_gen
from guidance.inversion import build_guidance

from .scheduler import LoopScheduler
from .vel_blend import VelBlend


@dataclass
class TickOut:
    t: float
    pos_step: bool
    acmd: AccelCmd
    atk: AttackSample
    go: GuidanceOut
    attref: AttRef
    att: AttState
    u_att: np.ndarray
    tq: TorqueCmd
    e_att: np.ndarray
    dt_att: float                 # 미분기가 쓰는 attitude 주기 측정값 (timestamp 차)
    dt_pos: float                 # position controller 에 넘기는 공칭 주기 1/pos_hz
    state: State = field(default_factory=State)
    dt_pos_meas: float = float("nan")   # 직전 position step 부터 잰 시간 (기록용), position step 이 아니면 nan
    v_fb: np.ndarray | None = None      # position loop 가 받은 속도 (position.vel_blend). None 이면 EKF 속도


def _finite3(x, what: str) -> np.ndarray:
    """(3,) float array 를 돌려주거나 FloatingPointError 를 낸다(node 의 compute-error trip, runner 의 발산 정지로 이어진다)."""
    a = np.asarray(x, dtype=float)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise FloatingPointError(f"{what} is not a finite (3,) vector: {a!r}")
    return a


class ControlPipeline:
    def __init__(self, cfg: dict, veh, pos_ctrl, att_ctrl, injector: AttackInjector | None = None, seed: int = 0):
        self.cfg = cfg
        self.veh = veh
        self.rates = validate_rates(cfg)
        self.sched = LoopScheduler(self.rates["att_hz"], self.rates["pos_hz"],
                                   float(cfg["position"].get("resync_gap_slots", 1.5)))
        self.cf = effective_cmd_filter(cfg)
        self.deriv = make_deriv_gen(self.cf, cfg["position"]["limits"]["tilt_max_deg"])
        self.refb = AttitudeRefBuilder(self.deriv, self.cf, self.rates["hold_ticks"], self.rates["dt_att"])
        self.chain = ActuationChain(veh, cfg["attitude"], own_mixer=(cfg.get("wiring") == "D"))
        self.pos_ctrl = pos_ctrl
        self.att_ctrl = att_ctrl
        self.vblend = VelBlend(cfg["position"].get("vel_blend"))     # profile 이 켜지 않으면 꺼짐
        self.v_fb = None
        self.injector = injector if injector is not None else AttackInjector(cfg["attack"], pos_ctrl, seed)
        self.use_w_opt = cfg["attack"].get("profile") == "opt"
        self.own_attacker = None                 # attack.opt.source 가 'own' | 'game' 일 때의 attacker
        if self.use_w_opt:
            from attack.worst_case import make_attacker
            # 'own': 이 제어기의 최악 공격 w = L_K e.  'game': game 설계의 L e, 모든 제어기에 같다
            self.own_attacker = make_attacker(pos_ctrl, cfg, self.rates["dt_pos"])      # source 'controller' 이면 None
        self.t_prev_us = None
        self.t_pos_prev_us = None
        self.was_ours = False
        self.go = None
        self.acmd = AccelCmd()
        self.atk = AttackSample(site=self.injector.site)
        self.last = None

    def reset(self, st_v, F0: float | None = None, thr0: float | None = None):
        """미분기와 hold 를 현재 자세로 초기화한다(첫 틱 전에 한 번 부른다)."""
        th = np.asarray(st_v.Th, float)
        self.refb.reset(th, euler_rate(th, st_v.omega),
                        self.veh.mass * self.veh.g if F0 is None else F0,
                        self.veh.hover_thrust if thr0 is None else thr0)
        self.sched.reset()
        self.t_prev_us = None
        self.t_pos_prev_us = None
        self.was_ours = False
        self.vblend.reset()

    def trim_body_from_px4(self, tau_n_mean, thr_n: float | None = None):
        """PX4 torque setpoint 평균(정규화 값, /fmu/out/vehicle_torque_setpoint)을 normalizer 역변환
        (Normalizer.denormalize)으로 body torque [N m, FRD] 로 바꾼다. 입력이 None 이면 None."""
        if tau_n_mean is None:
            return None
        thr = float(self.refb.thr if thr_n is None else thr_n)
        tau = np.asarray(self.chain.norm.denormalize(np.asarray(tau_n_mean, float), thr), dtype=float)
        return tau if tau.shape == (3,) and np.all(np.isfinite(tau)) else None

    def handover(self, st_v, trim_body=None):
        """att 에서 C/D 로 넘어갈 때 미분기를 현재 Theta, Theta_dot 에 맞추고 attitude controller 를 reset 한다
        (bumpless, docs/TOPICS.md §6).
        trim_body: trim_body_from_px4() 의 (3,) N m FRD 또는 None (AttitudeController.reset 인터페이스)."""
        th = np.asarray(st_v.Th, float)
        dth = euler_rate(th, st_v.omega)
        self.deriv.reset(th, dth)
        att = AttState(t=st_v.state().t, euler=th, euler_dot=dth, omega=np.asarray(st_v.omega, float), q=st_v.q)
        self.att_ctrl.reset(att, self.refb.last, trim_body=None if trim_body is None else np.asarray(trim_body, float))

    def tick(self, st_v, ref, ours: bool, t_traj: float, t_us: int | None = None) -> TickOut:
        """t_us: 틱 시각 [us], 기본값은 st_v.t_att_us (PX4 attitude timestamp_sample). node 의 timer 모드는
        link 상태를 고치지 않고 자기 시계를 여기로 넘긴다."""
        t_us = int(st_v.t_att_us if t_us is None else t_us)
        t = t_us * 1e-6
        dt_att = self.rates["dt_att"] if self.t_prev_us is None else min(max((t_us - self.t_prev_us) * 1e-6, 1e-6), 3.0 * self.rates["dt_att"])  # 3 주기 이하로 자른다(timestamp 가 크게 튀어도 att_ctrl 에 그대로 가지 않게)
        self.t_prev_us = t_us
        s = st_v.state()
        pos_step = self.sched.on_att_sample(t_us)
        dt_pos = self.rates["dt_pos"]          # 공칭값: 이산 이득을 이 주기로 설계했다
        dt_pos_meas = float("nan")
        if pos_step:
            if self.t_pos_prev_us is not None:
                dt_pos_meas = max((t_us - self.t_pos_prev_us) * 1e-6, 1e-6)
            self.t_pos_prev_us = t_us
            if self.vblend.enabled:            # OFFBOARD 전에도 매 position step 돌려 미리 수렴시킨다
                tp = getattr(st_v, "t_pos_c_us", None) or getattr(st_v, "t_pos_us", None)
                self.v_fb = self.vblend.update(None if tp is None else tp * 1e-6, s.p, s.v)
                s = replace(s, v=self.v_fb)
            if ours:
                if not self.was_ours:
                    self.pos_ctrl.reset(s, ref)
                acmd = self.pos_ctrl.compute(s, ref, dt_pos)
                acmd.a_cmd = _finite3(acmd.a_cmd, f"{type(self.pos_ctrl).__name__}.compute a_cmd")
                w_opt = None
                if self.own_attacker is not None:
                    w_opt = self.own_attacker.w(self.pos_ctrl, s, ref)       # 이번 틱의 e
                elif self.use_w_opt:
                    try:
                        w_opt = self.pos_ctrl.worst_case_w(s, ref)
                    except NotImplementedError:
                        w_opt = None
                a_bar, atk = self.injector.apply(t_traj, acmd.a_cmd, s, w_opt)
                a_bar = _finite3(a_bar, "attack injector a_bar")
            else:
                acmd = AccelCmd(t=t, a_cmd=np.asarray(ref.a, float).copy(), u_fb=np.zeros(3), info={})
                a_bar, atk = acmd.a_cmd.copy(), AttackSample(t=t_traj, site=self.injector.site)
            self.was_ours = ours
            self.acmd, self.atk = acmd, atk
            self.go = build_guidance(t, a_bar, ref.yaw, self.veh, self.cfg["position"])
            self.refb.set_command(self.go)
        attref = self.refb.step(t, dt_att)
        th = np.asarray(st_v.Th, float)
        att = AttState(t=t, euler=th, euler_dot=euler_rate(th, st_v.omega), omega=np.asarray(st_v.omega, float),
                       q=np.asarray(st_v.q, float))
        u_att = _finite3(self.att_ctrl.compute(att, attref, dt_att), f"{type(self.att_ctrl).__name__}.compute")
        tq = self.chain(t, u_att, self.att_ctrl.output_frame, th, self.go.thr, self.go.F)
        e_att = wrap_pi(th - attref.theta_d)
        self.last = TickOut(t=t, pos_step=pos_step, acmd=self.acmd, atk=self.atk, go=self.go, attref=attref, att=att,
                            u_att=u_att, tq=tq, e_att=np.asarray(e_att, float), dt_att=dt_att, dt_pos=dt_pos, state=s,
                            dt_pos_meas=dt_pos_meas, v_fb=self.v_fb)
        return self.last

    def set_attack(self, cfg_attack: dict, injector):
        """실행 중에 고른 다른 공격 신호로 바꾼다(지상국이 고른 종류, 공격이 꺼져 있을 때만). injector 와
        worst-case attacker 를 cfg_attack (node 의 attack 블록 + preset) 로 다시 만든다."""
        self.cfg = dict(self.cfg, attack=cfg_attack)
        self.injector = injector
        self.use_w_opt = cfg_attack.get("profile") == "opt"
        self.own_attacker = None
        if self.use_w_opt:
            from attack.worst_case import make_attacker
            self.own_attacker = make_attacker(self.pos_ctrl, self.cfg, self.rates["dt_pos"])


def row_from_tick(out: TickOut, st_v, ref, ctrl_mode: str, phase: str, t_log: float, t_traj: float, tick: int,
                  gt_p=None, att_ctrl=None, extra: dict | None = None) -> dict:
    """틱 하나의 CSV 행 (common.logging.LOG_COLUMNS). numpy runner 와 ROS node 가 같은 형식을 쓴다."""
    from common.logging import put
    row = {"t": t_log, "state": phase, "ctrl_mode": ctrl_mode, "nav": st_v.nav_state, "armed": int(st_v.armed),
           "err": float(np.linalg.norm(np.asarray(st_v.p) - ref.p)), "mode": int(ctrl_mode not in ("px4",)),
           "thr": out.go.thr, "tqon": int(ctrl_mode in ("C", "D")), "t_traj": t_traj, "tick": tick,
           "pos_step": int(out.pos_step), "F": out.go.F, "frame": out.tq.frame, "thr_n": out.tq.thr_norm,
           "sat_tau": int(np.any(out.tq.sat["tau_clip"])), "sat_thr": int(out.tq.sat["thr_clip"]),
           "sat_mot": int(np.any(out.tq.sat["motor"])), "acc_clip": int(out.go.flags.get("acc_clip", False)),
           "tilt_clip": int(out.go.flags.get("tilt_clip_roll", False) or out.go.flags.get("tilt_clip_pitch", False)),
           "trip": "", "atk_on": int(out.atk.on), "ts_att": st_v.t_att_us, "ts_pos": st_v.t_pos_us,
           "dt_att": out.dt_att, "dt_pos_meas": out.dt_pos_meas}
    put(row, ("x", "y", "z"), st_v.p); put(row, ("ref_x", "ref_y", "ref_z"), ref.p)
    put(row, ("vx", "vy", "vz"), st_v.v); put(row, ("ref_vx", "ref_vy", "ref_vz"), ref.v)
    if out.v_fb is not None:
        put(row, ("vfb_x", "vfb_y", "vfb_z"), out.v_fb)
    put(row, ("ax", "ay", "az"), out.go.a_lim); put(row, ("ufb_x", "ufb_y", "ufb_z"), out.acmd.u_fb)
    put(row, ("acmd_x", "acmd_y", "acmd_z"), out.acmd.a_cmd); put(row, ("abar_x", "abar_y", "abar_z"), out.go.a_bar)
    put(row, ("thd1", "thd2", "thd3"), out.attref.theta_d); put(row, ("th1", "th2", "th3"), st_v.Th)
    put(row, ("thdraw1", "thdraw2", "thdraw3"), out.attref.theta_d_raw); put(row, ("z1_1", "z1_2", "z1_3"), out.attref.z1)
    put(row, ("dthd1", "dthd2", "dthd3"), out.attref.dtheta_d); put(row, ("ddthd1", "ddthd2", "ddthd3"), out.attref.ddtheta_d)
    put(row, ("ua1", "ua2", "ua3"), out.u_att); put(row, ("tb1", "tb2", "tb3"), out.tq.tau_body)
    put(row, ("eth1", "eth2", "eth3"), out.e_att); put(row, ("tn1", "tn2", "tn3"), out.tq.tau_norm)
    put(row, ("atk_x", "atk_y", "atk_z"), out.atk.w)
    put(row, ("um1", "um2", "um3", "um4"), out.tq.u_motor_pred); put(row, ("f1", "f2", "f3", "f4"), out.tq.f_pred)
    last = getattr(att_ctrl, "last", None)
    if isinstance(last, dict) and last.get("u_ff") is not None:
        put(row, ("uff1", "uff2", "uff3"), last["u_ff"])
    if isinstance(last, dict) and last.get("d_hat") is not None:     # DOB 추정값 (포화 한계 d_max)
        put(row, ("dhat1", "dhat2", "dhat3"), last["d_hat"])
    if gt_p is not None:
        put(row, ("gt_x", "gt_y", "gt_z"), gt_p)
    row.update(extra or {})
    return row
