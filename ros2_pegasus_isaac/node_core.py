"""제어기 node 의 ROS 없는 핵심. ros2_pegasus_isaac/node.py 는 rclpy callback/timer 를 여기에 잇기만 하므로
tick 로직 전체 (procedure, safety, scheduler, pipeline, publish 순서, stream gate) 를 가짜 link 로 시험할 수 있다.

새 vehicle_attitude sample 마다 attitude tick 한 번 (docs/TOPICS.md §2):
  0. EKF reset 처리 (start/hold/trajectory 를 delta_xy/delta_z 만큼 옮김), 마지막 유한 상태 기억, IDLE 에서 sample 주기 검사
  1. safety (stale position / angular velocity, NaN, bounds), 이어서 fsm.update(st, dt = timestamp_sample 차이)
  2. handover (PX4 torque setpoint 평균으로 trim 계산)
  3. ControlPipeline.tick: [attitude tick hold_ticks 번마다 position step (50|100 Hz)], 그다음 attitude step
  4. attitude 오차 abort (C/D 만) 와 non-finite command 검사
  5. publish. 이 node 가 arm 되어 있고 OFFBOARD 가 아닌 기체를 본 적이 없을 때, sample 주기 검사가 시작을 막을 때,
     유한한 hold 점이 없을 때는 아무것도(OCM 도) 보내지 않는다. 그 밖에는 매 tick OCM (keepalive) 을 보내고,
     stream gate 가 열려 있으면 setpoint 도 보낸다 (pos/acc/att 는 position step 에서, tq/mot 는 매 tick, thrust 를 torque 보다 먼저)
  6. pilot surrogate (SITL 만), event, CSV 한 줄 (publish 뒤)
"""
from __future__ import annotations

import gc
import math
import os
import time
from collections import deque

import numpy as np

from attack.rc_gate import make_injector
from common.logging import FlightLog
from common.params import validate_rates, vehicle_params
from common.types import NAV_OFFBOARD, Ref
from controllers.base import make_controllers
from flight.link_delay import LinkDelay
from flight.pilot import PilotSurrogate
from flight.pipeline import ControlPipeline, row_from_tick
from flight.procedure import FlightProcedure, Phase
from flight.safety import Safety
from reference import make_trajectory


def _finite(*xs) -> bool:
    return all(x is not None and np.all(np.isfinite(np.asarray(x, dtype=float))) for x in xs)


class NodeCore:
    def __init__(self, cfg: dict, mode: str, link, out_dir: str, say=None, now_fn=time.monotonic):
        if mode not in ("sitl", "field"):
            raise ValueError("mode must be 'sitl' or 'field'")
        self.cfg, self.mode, self.link = cfg, mode, link
        self.say = say or (lambda level, msg: print(f"[{level}] {msg}"))
        self.now_fn = now_fn
        self.rates = validate_rates(cfg)
        node = cfg["node"]
        pilot_on = bool(node["pilot_surrogate"].get("enable", False))
        if mode == "field" and pilot_on:
            raise PermissionError("field mode refuses the pilot surrogate (a human pilot arms, takes off and lands)")
        if mode == "field" and cfg["wiring"] in ("C", "D") and not cfg.get("field_c_allowed", False):
            raise PermissionError("field wiring C/D refused: set field_c_allowed: true only after the bench check")
        self.veh = vehicle_params(cfg["vehicle"], cfg.get("sources", {}).get("vehicle"))
        self.traj = make_trajectory(cfg["trajectory"])
        self.pos_ctrl, self.att_ctrl = make_controllers(cfg, self.veh)
        self.injector = make_injector(cfg["attack"], self.pos_ctrl, gate=self._attack_gate, say=self.say)
        import copy as _copy
        self._atk_base = _copy.deepcopy(cfg["attack"])    # attack 신호는 지상에서 고른다 (set_attack_kind)
        self.attack_kind = None
        self._atk_events_before = []
        self.pipe = ControlPipeline(cfg, self.veh, self.pos_ctrl, self.att_ctrl, self.injector)
        self.fsm = FlightProcedure(self.traj, cfg["wiring"], node)
        self.safety = Safety(cfg["position"], cfg["attitude"], node)
        self.pilot = PilotSurrogate(node) if (pilot_on and mode == "sitl") else None
        self.gate = str(node.get("stream_gate", "user_intention"))
        # px4 baseline (wiring px4, PX4 position PID 비교 실행): reference 의 position + velocity + acceleration 을
        # PX4 position 제어기로 보낸다. acc_ff false 면 position + velocity 만 보낸다. attack true 면 attack w 를 그
        # setpoint 의 acceleration feedforward 에 더하므로 PX4 자체 가속 명령이 a_bar = a_PX4 + w 가 된다
        # (자체 제어기에서 a_bar = a_cmd + w 를 만드는 자리와 같다).
        pb = node.get("px4_baseline") or {}
        self.px4_acc_ff = bool(pb.get("acc_ff", True))
        self.px4_attack = bool(pb.get("attack", False)) and cfg["wiring"] == "px4"
        if self.px4_attack and mode == "field":
            raise PermissionError("node.px4_baseline.attack is SITL only: not in field mode")
        self._px4_a = None
        # 실기 Jetson - FC link 의 지연을 Isaac 실행에 다시 넣는다 (flight/link_delay.py)
        ld = node.get("link_delay") or {}
        self.tq_delay = None
        if float(ld.get("ms", 0.0) or 0.0) > 0.0 or float(ld.get("jitter_ms", 0.0) or 0.0) > 0.0:
            if mode == "field":
                raise PermissionError("node.link_delay is a SITL experiment (the real link has its own delay)")
            self.tq_delay = LinkDelay(ld, lambda tau, thr, ts: self.link.send_tq(tau, thr, ts), now_fn=now_fn,
                                      thread=bool(ld.get("thread", True)))
        self.split = node.get("state_source", "split") == "split"
        self.handover_cfg = node.get("handover", {})
        rc = node["safety"].get("rate_check") or {}
        self.rate_check = bool(rc.get("enable", True))
        self.rate_min_n = int(rc.get("min_samples", 50))
        self.rate_mean_tol = float(rc.get("mean_tol", 0.10))
        self.rate_p99_ratio = float(rc.get("p99_ratio", 2.0))
        self.mon_cfg = node.get("rate_monitor") or {}
        self._per_att = deque(maxlen=200)
        self._per_pos = deque(maxlen=200)
        self._ts_att_last = None
        self._ts_pos_last = None
        self.rate_block = None
        self.rates_meas = {}
        self.rates_live = {}         # 마지막 rate_monitor 창 (status 줄, summary 용)
        self._mon = None
        self.t_wall0 = now_fn()
        os.makedirs(out_dir, exist_ok=True)
        self.csv_path = os.path.join(out_dir, "flight.csv")
        meta = {"mode": mode, "profile": cfg.get("name"), "target": cfg.get("target"), "controller": cfg["controller"],
                "att_controller": getattr(self.att_ctrl, "name", "?"), "wiring": cfg["wiring"], "pos_hz": self.rates["pos_hz"], "att_hz": self.rates["att_hz"],
                "generator": self.pipe.cf["generator"], "input_hold": self.pipe.cf["input_hold"],
                "frame": self.att_ctrl.output_frame, "state_source": node.get("state_source"),
                "motor_pred": "own_mixer" if cfg["wiring"] == "D" else "px4_alloc"}
        self.log = FlightLog(self.csv_path, meta, keep_arrays=False)
        self.t_prev_us = None
        self.initialized = False
        self.tick_n = 0
        self.tick_ms_max = 0.0
        self.tick_over = 0
        self.reset_ctr = None
        self.finished = False
        self.published = []          # 마지막 tick 에 보낸 것의 종류 (시험 / debug 용)
        self.last_out = None
        self.t_status = 0.0
        self.last_finite_p = None    # 마지막 유한 position sample (trip / hold 점), NED
        self.last_finite_yaw = None
        self.status_events = []      # /uavctl/status 용 [(level, msg, phase, ctrl_mode)] (node.py 가 비운다)
        self.ekf_resets = 0
        gc.freeze()

    # -------------------------------------------------------------- helper
    def _gate_open(self, st) -> bool:
        if self.gate == "always":
            return True
        return st.nav_state == NAV_OFFBOARD or st.nav_state_user_intention == NAV_OFFBOARD

    def _silent(self) -> str | None:
        """이번 tick 에 아무것도(OCM 도) 보내지 않을 이유. 없으면 None."""
        f = self.fsm
        if f.phase is Phase.DONE:
            return "done"
        if f.phase is Phase.IDLE:
            if not f.seen_not_ob:
                return "not ours yet (never seen armed outside OFFBOARD)"
            if self.rate_block:
                return f"rate check: {self.rate_block}"
        return None

    def _hold_target(self):
        """PX4 가 지금 hold 할 (p, yaw) (HOLD: hold 점, ALIGN: 출발점, 그 밖: 마지막 유한 position). 유한한 점이 없으면
        None 이고, 그때는 아무것도 publish 하지 않으므로 PX4 의 offboard-loss failsafe 가 동작한다."""
        f = self.fsm
        if f.phase is Phase.HOLD:
            p = f.hold_p
        elif f.phase is Phase.ALIGN:
            p = f.start_p
        else:
            p = self.last_finite_p
        yaw = f.yaw if f.start_p is not None else self.last_finite_yaw
        if p is None or yaw is None or not _finite(p, yaw):
            return None
        return np.asarray(p, float).copy(), float(yaw)

    def _hold_ref(self, st) -> Ref:
        """추적하지 않는 phase 의 reference (shadow 계산, px4 hold). 항상 유한하다. hold 점이 없으면 0 을 쓰지만
        이 값은 publish 되지 않는다 (_publish 가 _hold_target 을 확인한다)."""
        tgt = self._hold_target()
        p, yaw = tgt if tgt is not None else (np.zeros(3), 0.0)
        return Ref(t=self.fsm.t_traj, p=p, yaw=yaw)

    def _flush(self):
        for level, msg in self.fsm.events:
            self.say(level, msg)
            self.status_events.append((level, msg, self.fsm.phase.name, self.fsm.ctrl_mode))
        self.fsm.events.clear()
        del self.status_events[:-50]

    def _trip(self, reason, st=None):
        self.fsm.trip(reason, self.last_finite_p)
        self._flush()

    def _track_finite(self, st):
        if _finite(st.p):
            self.last_finite_p = np.asarray(st.p, float).copy()
        if _finite(st.heading):
            self.last_finite_yaw = float(st.heading)

    def _ekf_reset(self, st):
        """VehicleLocalPosition reset counter 가 바뀌면 local frame 의 모든 점을 보고된 delta 만큼 옮긴다."""
        ctr = (int(st.xy_reset_counter), int(st.z_reset_counter))
        if self.reset_ctr is not None and ctr != self.reset_ctr:
            dxy = np.asarray(st.delta_xy, float) if ctr[0] != self.reset_ctr[0] else np.zeros(2)
            dz = float(st.delta_z) if ctr[1] != self.reset_ctr[1] else 0.0
            d = np.r_[dxy, dz]
            if _finite(d):
                self.fsm.shift_frame(d)
                if self.last_finite_p is not None:
                    self.last_finite_p = self.last_finite_p + d
                self.pos_ctrl.on_ekf_reset(dxy, dz)
                self.ekf_resets += 1
                self.say("warn", f"EKF position reset: delta_xy {np.round(dxy, 3)}, delta_z {dz:.3f} -> reference, start "
                                 f"and hold points shifted by the same delta")
            else:
                self._trip("EKF reset with non-finite delta", st)
        self.reset_ctr = ctr

    def _measure_rates(self, st):
        """IDLE 에서만: attitude / position sample 주기(연속 PX4 stamp 기준)의 평균과 p99 를 loop 주기와 비교한다."""
        if self.fsm.phase is not Phase.IDLE:
            return
        ta = st.t_att_c_us if st.t_att_c_us is not None else st.t_att_us
        tp = st.t_pos_c_us if st.t_pos_c_us is not None else st.t_pos_us
        for t, attr, per in ((ta, "_ts_att_last", self._per_att), (tp, "_ts_pos_last", self._per_pos)):
            last = getattr(self, attr)
            if t is not None and t != last:
                if last is not None and t > last:
                    per.append((t - last) * 1e-6)
                setattr(self, attr, t)
        n_a, n_p = len(self._per_att), len(self._per_pos)
        if min(n_a, n_p) < self.rate_min_n:
            self.rate_block = f"measuring sample periods ({min(n_a, n_p)}/{self.rate_min_n})" if self.rate_check else None
            return
        ma, mp = float(np.mean(self._per_att)), float(np.mean(self._per_pos))
        qa, qp = float(np.percentile(self._per_att, 99)), float(np.percentile(self._per_pos, 99))
        self.rates_meas = {"att_p95_ms": 1e3 * float(np.percentile(self._per_att, 95)),      # 앞 두 key 는 예전 기록 형식과 같다
                           "pos_p95_ms": 1e3 * float(np.percentile(self._per_pos, 95)), "n_att": n_a, "n_pos": n_p,
                           "att_mean_ms": 1e3 * ma, "att_p99_ms": 1e3 * qa, "pos_mean_ms": 1e3 * mp, "pos_p99_ms": 1e3 * qp}
        if not getattr(self, "_rates_logged_idle", False):     # 한 번만 쓴다. OFFBOARD 에 들어가지 않는 bench 시험에서도 남는다
            self._rates_logged_idle = True
            self.log.comment("measured_rates_idle " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                                              for k, v in self.rates_meas.items()))
        if not self.rate_check:
            self.rate_block = None
            return
        # attitude tick 은 attitude sample 마다 돌므로 그 stream 은 att_hz 로 와야 한다 (느려도 빨라도 안 된다).
        # position sample 은 position loop 보다 느리지만 않으면 된다. 기준은 평균 +-mean_tol, p99 <= p99_ratio 주기다.
        # p95 기준은 쓰지 않는다: Isaac 4 ms physics 에서는 sample 이 8/12 ms 로 와서 평균 10.00 ms 인데도 p95 가 16 ms 라
        # p95 <= 15 ms 규칙이면 정상 실행을 거부한다. 평균 14 ms 인 70 Hz serial link 는 이 규칙에서 거부된다.
        r, tol, k = self.rates, self.rate_mean_tol, self.rate_p99_ratio
        da, dp = r["dt_att"], r["dt_pos"]
        if abs(ma / da - 1.0) > tol or qa > k * da:
            self.rate_block = (f"attitude samples every {1e3 * ma:.1f} ms on average (p99 {1e3 * qa:.1f} ms); the "
                               f"{r['att_hz']} Hz attitude tick needs {1e3 * da:.0f} ms +-{100 * tol:.0f} % and p99 <= "
                               f"{k:g} x {1e3 * da:.0f} ms")
        elif mp > (1.0 + tol) * dp or qp > k * dp:
            self.rate_block = (f"position samples every {1e3 * mp:.1f} ms on average (p99 {1e3 * qp:.1f} ms); the "
                               f"{r['pos_hz']} Hz position loop needs <= {1e3 * dp:.0f} ms")
        else:
            self.rate_block = None

    # -------------------------------------------------------------- tick
    def on_attitude(self, st, t_tick_us: int | None = None):
        """새 attitude sample 마다 부르는 callback (PX4Link.on_attitude). t_tick_us: timer 모드에서 scheduler / generator 가
        쓸 tick 시각 (node clock). PX4 timestamp (thrust/torque timestamp_sample, trim 창) 는 항상 st.t_att_us 를 쓰며
        여기서 고치지 않는다."""
        t0 = time.perf_counter()
        now = self.now_fn()
        if not st.ok:
            if self.pilot is not None:
                self.pilot.no_data(self.fsm, self.rates["dt_att"], self.say)
            self._flush()
            return
        t_us = int((st.t_att_c_us if st.t_att_c_us is not None else st.t_att_us) if t_tick_us is None else t_tick_us)
        dt = self.rates["dt_att"] if self.t_prev_us is None else min(max((t_us - self.t_prev_us) * 1e-6, 0.0), 0.1)
        self.t_prev_us = t_us
        if not self.initialized:
            self.pipe.reset(st)
            self.initialized = True
        # 0. EKF reset (bounds 검사 전에: reset 으로 튄 위치는 실제 비행이 아니다), 유한값 기억, 주기 검사 (IDLE)
        self._ekf_reset(st)
        self._track_finite(st)
        self._measure_rates(st)
        # 1. safety 를 먼저 본다
        if self.fsm.phase in (Phase.ALIGN, Phase.TRACK):
            stale_rate = (self.safety.stale_rate(st, now) if self.split and self.fsm.ctrl_mode in ("C", "D")
                          else None)
            if self.safety.stale_pos(st, now):
                self._trip("position stream stale", st)
            elif self.safety.nonfinite(st.p, st.v, st.Th, st.omega):
                self._trip("non-finite state", st)
            elif stale_rate:
                self._trip(f"angular velocity stream stale: {stale_rate}", st)
            elif self.safety.invalid_pos(st, now):        # 비행 중 EKF 가 position 이 유효하지 않다고 알림
                self._trip(f"EKF position invalid for {self.safety.invalid_pos_s:g} s (xy_valid {int(st.xy_valid)}, "
                           f"z_valid {int(st.z_valid)})", st)
            else:
                ob = self.safety.out_of_bounds(st.p, self.fsm.start_p)
                if ob:
                    self._trip(f"out of bounds ({ob})", st)
        was_idle = self.fsm.phase is Phase.IDLE
        self.fsm.start_block = self.rate_block
        self.fsm.update(st, dt)
        if self.mode == "field" and self.fsm._warned_stale_ob and self.fsm.phase is Phase.IDLE:
            self.fsm.fail("PX4 was already OFFBOARD when the node started (another controller?). Field mode refuses: "
                          "leave OFFBOARD, restart the node, then switch to OFFBOARD.")
        if was_idle and self.fsm.phase is Phase.ALIGN and self.rates_meas:
            self.log.comment("measured_rates " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                                                         for k, v in self.rates_meas.items()))
        # 2. handover
        if self.fsm.handover_pending:
            self.fsm.handover_pending = False
            if self.split and st.cnt.get("rate", 0) == 0 and st.cnt.get("att", 0) > 0:
                self._trip("no vehicle_angular_velocity samples (omega unknown), use node.state_source: odometry", st)
            trim = None
            if self.handover_cfg.get("trim_from_px4_torque_sp") and hasattr(self.link, "torque_sp_mean"):
                tau_n = self.link.torque_sp_mean(float(self.handover_cfg.get("trim_window_s", 1.0)), int(st.t_att_us))
                trim = self.pipe.trim_body_from_px4(tau_n)
                self.say("info", f"handover trim from PX4 torque setpoint: "
                                 f"{'none (topic absent)' if trim is None else np.round(trim, 4)} N m")
            try:
                self.pipe.handover(st, trim_body=trim); self._keep_trim(trim)
            except NotImplementedError as e:
                self._trip(f"attitude controller reset not implemented ({e})", st)
        # 3. 제어
        ref = self.traj.ref(self.fsm.t_traj) if self.fsm.tracking else self._hold_ref(st)
        try:
            self._tau_ff(st); out = self.pipe.tick(st, ref, ours=self.fsm.ours, t_traj=self.fsm.t_traj if getattr(self, "t_attack", None) is None else self.t_attack(), t_us=t_us)
        except NotImplementedError as e:            # 구현되지 않은 제어기
            if self.fsm.phase is Phase.IDLE:          # 비행 전: 날 수 있는 제어기가 없으므로 종료 (exit code 3)
                self.fsm.fail(f"controller not implemented: {e}")
                self._flush()
                return
            self._trip(f"controller not implemented ({e})", st)
            if self.fsm.phase is Phase.HOLD:
                self._publish_hold(st)
            return
        except Exception as e:          # noqa: BLE001  (계산 실패는 모두 PX4 hold 로 trip)
            self._trip(f"compute error {type(e).__name__}: {e}", st)
            if self.fsm.phase is Phase.HOLD:
                self._publish_hold(st)
            return
        if self.px4_attack and self.fsm.tracking and self.fsm.ctrl_mode == "px4" and out.pos_step:
            self._px4_inject(out, ref)
        self.last_out = out
        # 4. attitude abort (C/D 만) 와 non-finite command (모든 wiring)
        if self.fsm.tracking and self.fsm.ctrl_mode in ("C", "D") and self.safety.att_exceeded(out.e_att):
            self._trip(f"attitude error {math.degrees(np.linalg.norm(out.e_att[:2])):.1f} deg", st)
            ref = self._hold_ref(st)
        if self.safety.nonfinite(out.tq.tau_norm, out.go.theta_d, [out.tq.thr_norm], out.go.a_lim, [out.go.F],
                                 out.tq.u_motor_pred if self.fsm.ctrl_mode == "D" else None):
            self._trip("non-finite command", st)
            ref = self._hold_ref(st)
        # 5. publish (기록보다 먼저)
        self._publish(st, out, ref)
        # 6. pilot surrogate, event, 기록
        if self.pilot is not None:
            self.pilot.diag(st, now)
            self.pilot.pilot_step(self.fsm, st, self.link, dt, self.say)
        self._flush()
        tick_ms = (time.perf_counter() - t0) * 1e3
        self.tick_ms_max = max(self.tick_ms_max, tick_ms)
        if tick_ms > self.rates["dt_att"] * 1e3:
            self.tick_over += 1
        self.log.row(row_from_tick(out, st, ref, self.fsm.ctrl_mode, self.fsm.phase.name, t_us * 1e-6, self.fsm.t_traj,
                                   self.tick_n, att_ctrl=self.att_ctrl,
                                   extra={"tick_ms": tick_ms, "trip": self.fsm.reason if self.fsm.safety_trip else "",
                                          **self._timing_cols(st, now)}))
        self._rate_monitor(st, t_us, out, tick_ms, now)
        if self.fsm.tracking and out.pos_step and self.cfg["attack"].get("enabled"):
            self.log.attack_row(self.fsm.t_traj, out.atk.w, out.atk.on)
        self.tick_n += 1

    def _px4_inject(self, out, ref):
        """px4 baseline 에서 node.px4_baseline.attack 이 켜졌을 때 이번 position step 의 attack sample. w 는 position
        setpoint 의 acceleration feedforward 로 나가고 (_publish), tick 기록(out.atk)에도 들어가 CSV, attack 기록,
        swarm 기록에 다른 제어기와 같은 형식으로 남는다."""
        a_ff = np.asarray(ref.a, float) if self.px4_acc_ff else np.zeros(3)
        t_atk = self.fsm.t_traj if getattr(self, "t_attack", None) is None else self.t_attack()
        a_bar, atk = self.injector.apply(t_atk, a_ff, out.state, None)
        out.atk = atk
        self.pipe.atk = atk
        self._px4_a = np.asarray(a_bar, float) if atk.on else None

    def _publish(self, st, out, ref):
        cmd = self.fsm.command()
        self.published = []
        if self.tq_delay is not None:
            if cmd != "tq":
                self.tq_delay.clear()          # PX4 가 다시 제어한다 (hold / trip): 밀린 torque 를 뒤늦게 보내지 않는다
            elif self.tq_delay._thread is None:
                self.tq_delay.drain()          # 송신 thread 없음 (시험): 때가 된 메시지를 tick 에서 보낸다
        silent = self._silent()
        if cmd is None or silent:
            if silent:
                self.published.append(f"none:{silent}")
            return
        gate = self._gate_open(st)
        if cmd == "pos":
            if self.fsm.tracking:      # px4 baseline: 궤적의 p, v, a
                p, yaw = ref.p, ref.yaw
            else:
                tgt = self._hold_target()
                if tgt is None:        # hold 할 유한한 점이 없으면 OCM 도 보내지 않는다 (PX4 offboard-loss failsafe 동작)
                    self.published.append("none:no finite hold point")
                    return
                p, yaw = tgt
            self.link.send_mode("pos"); self.published.append("ocm:pos")
            if gate and out.pos_step:
                if self.fsm.tracking:
                    a_ff = ref.a if self.px4_acc_ff else None
                    if self.px4_attack and self._px4_a is not None:
                        a_ff = self._px4_a      # attack 을 PX4 acceleration feedforward 에 싣는다
                    self.link.send_pos(p, ref.v, a_ff, yaw)
                else:
                    self.link.send_pos(p, None, None, yaw)
                self.published.append("traj_pos")
        elif cmd == "acc":
            self.link.send_mode("acc"); self.published.append("ocm:acc")
            if gate and out.pos_step:
                self.link.send_acc(out.go.a_lim, out.go.yaw); self.published.append("traj_acc")
        elif cmd == "att":
            self.link.send_mode("att"); self.published.append("ocm:att")
            if gate and out.pos_step:
                self.link.send_att(out.go.theta_d, out.go.thr); self.published.append("att_sp")
        elif cmd == "tq":
            self.link.send_mode("tq"); self.published.append("ocm:tq")
            if gate:
                if self.tq_delay is not None:   # node.link_delay.ms 만큼 잡아 두었다가 delay line 이 보낸다
                    self.tq_delay.push(np.asarray(out.tq.tau_norm, float).copy(), float(out.tq.thr_norm), int(st.t_att_us))
                else:
                    self.link.send_tq(out.tq.tau_norm, out.tq.thr_norm, int(st.t_att_us))
                self.published.append("tq")
        elif cmd == "mot":
            self.link.send_mode("mot"); self.published.append("ocm:mot")
            if gate:
                self.link.send_motors(out.tq.u_motor_pred, int(st.t_att_us)); self.published.append("mot")

    def _publish_hold(self, st):
        """PX4 position hold 를 한 번 보낸다 (trip 경로). 유한한 hold 점이 없거나 node 가 silent 이면 아무것도 보내지 않는다."""
        self.published = []
        if self.tq_delay is not None:
            self.tq_delay.clear()
        tgt = self._hold_target()
        if tgt is None or self._silent():
            self.published.append("none:no finite hold point" if tgt is None else f"none:{self._silent()}")
            return
        self.link.send_mode("pos"); self.published.append("ocm:pos")
        if self._gate_open(st):
            self.link.send_pos(tgt[0], None, None, tgt[1]); self.published.append("traj_pos")

    def watchdog(self):
        """벽시계 watchdog (node.yaml safety.watchdog_hz): sample 이 끊기면 trip 한다."""
        now = self.now_fn()
        st = self.link.read()
        if st is None or not st.ok:
            if self.pilot is not None:
                self.pilot.no_data(self.fsm, 1.0 / float(self.cfg["node"]["safety"]["watchdog_hz"]), self.say)
                self._flush()
            return
        if self.fsm.phase in (Phase.ALIGN, Phase.TRACK):
            cd = self.fsm.ctrl_mode in ("C", "D")
            stale_rate = self.safety.stale_rate(st, now) if (cd and self.split) else None
            if self.safety.stale_pos(st, now):
                self._trip("position stream stale (watchdog)", st)
                self._publish_hold(st)
            elif cd and self.safety.stale_att(st, now):
                self._trip("attitude stream stale (watchdog)", st)
                self._publish_hold(st)
            elif stale_rate:
                self._trip(f"angular velocity stream stale (watchdog): {stale_rate}", st)
                self._publish_hold(st)

    def shutdown_hold(self):
        """SIGINT/SIGTERM: 이 node 가 기체를 제어하던 중(ALIGN/TRACK/HOLD)이고 유한한 hold 점이 있을 때만 OCM position + hold 를
        한 번 보내고 기록을 닫는다. 기체를 넘겨받은 적이 없는 node 는 아무것도 보내지 않는다."""
        try:
            if self.fsm.phase in (Phase.ALIGN, Phase.TRACK, Phase.HOLD):
                if self.fsm.phase is not Phase.HOLD:
                    self.fsm.trip("node shutdown", self.last_finite_p)
                st = self.link.read()
                if st is not None:
                    self._publish_hold(st)
        finally:
            self.close()

    def summary(self) -> dict:
        return {"reason": self.fsm.reason, "failed": self.fsm.failed, "safety_trip": self.fsm.safety_trip,
                "handover": self.fsm.tq_reached, "ticks": self.tick_n, "tick_ms_max": self.tick_ms_max,
                "tick_over": self.tick_over, "pos_steps": self.pipe.sched.n_pos, "att_ticks": self.pipe.sched.n_att,
                "pos_resync": self.pipe.sched.n_resync, "ekf_resets": self.ekf_resets,
                "pos_hz": self.rates["pos_hz"], "att_hz": self.rates["att_hz"], "rates_meas": dict(self.rates_meas),
                "rate_block": self.rate_block, "log": self.csv_path, "rates_live": dict(self.rates_live),
                "stamp_jumps": dict(getattr(self, "_jumps_last", {})),
                "attack_events": self._atk_events_before + list(getattr(self.injector, "events", [])),
                "link_delay": None if self.tq_delay is None else self.tq_delay.stats()}

    def close(self):
        if not self.finished:
            self.finished = True
            if self.tq_delay is not None:
                self.tq_delay.close()
            self.log.close()

    def _keep_trim(self, trim):
        """적분 동작이 없는 attitude 제어기(lqr, sdre, adp)는 남은 hover torque 를 attitude offset 으로 버티므로 position 오차가
        계속 남는다. node.handover.trim_bias 'auto' 는 그런 제어기에 PX4 가 잰 hover trim 을 고정 torque bias 로 넣는다
        (guidance/actuation.py tau_bias). 'all' 은 모든 attitude 제어기에 넣는다. 포화 tau_body_max (yaw 0.0148 N m) 가 적분값도
        제한하므로 LQI 는 0.02-0.07 N m 의 yaw trim 을 쌓지 못한다 (실기 센서 잡음을 넣은 Isaac twin 에서 handover 2-4 s 뒤
        yaw 가 돌아가 attitude 오차로 trip). bias 를 넣으면 적분은 나머지만 맡는다."""
        ac = self.att_ctrl
        self._trim_kept = np.zeros(3)
        mode = self.handover_cfg.get("trim_bias")
        if trim is not None and (mode == "all" or (mode == "auto"
                                                   and not (getattr(ac, "integral", False) or hasattr(ac, "dob")))):
            self._trim_kept = np.asarray(trim, dtype=float)
            self.pipe.chain.tau_bias = self._trim_kept.copy()
            why = ("its integral holds only the rest" if (getattr(ac, "integral", False) or hasattr(ac, "dob"))
                   else "no integral action in this attitude controller")
            self.say("info", f"handover: PX4's hover trim torque kept as a constant bias ({why})")

    def _tau_ff(self, st):
        """drag moment 의 feedforward (node.handover.drag_moment_ff, wiring C/D 만). Isaac 기체에서는 drag force 가 무게중심보다
        plant.drag_arm_z 아래인 body 원점에 걸리므로, 속도 v 로 날면 FRD 에서 torque tau_d = r x F_drag = (h d_y v_y, -h d_x v_x, 0)
        가 생긴다 (m/s 당 8-9 mN m). SDRE attitude loop (0.335 N m/rad, 적분 없음) 에서는 이것이 m/s 당 attitude 오차
        1.3-1.6 deg 로 나타났다 (R^2 0.98)."""
        if not self.handover_cfg.get("drag_moment_ff") or not self.fsm.tq_reached:
            return
        from common.frames import quat_to_R
        h = float(self.cfg["vehicle"]["plant"].get("drag_arm_z", 0.0)) if isinstance(self.cfg.get("vehicle"), dict) else 0.0
        d = np.asarray(self.veh.plant["drag_body"], dtype=float) if hasattr(self.veh, "plant") else np.zeros(3)
        vb = quat_to_R(st.q).T @ np.asarray(st.v, dtype=float)
        ff = np.array([-h * d[1] * vb[1], h * d[0] * vb[0], 0.0])
        self.pipe.chain.tau_bias = getattr(self, "_trim_kept", np.zeros(3)) + ff

    def set_attack_kind(self, kind: str) -> bool:
        """지상에서 고른 attack 신호 (attack/presets.py: sine | gamma2 | gamma16) 를 이 기체의 attack 설정에 적용한다
        (caps, 위상, trigger 는 유지). attack 이 켜져 있는 동안은 거부한다. injector 가 바뀌면 True."""
        import copy as _copy

        from attack.presets import apply_preset, preset_name
        k = preset_name(str(kind))
        if k is None or k == self.attack_kind or getattr(self.injector, "active", False):
            return False
        cfg_atk = _copy.deepcopy(self._atk_base)
        apply_preset(cfg_atk, k)
        inj = make_injector(cfg_atk, self.pos_ctrl, gate=self._attack_gate, say=self.say)
        if hasattr(inj, "_sw_prev"):
            inj._sw_prev = False                  # 이번 switch-on 용으로 만들었으므로 뒤따르는 'on' 을 edge 로 본다
        self._atk_events_before += list(getattr(self.injector, "events", []))
        self.injector = inj
        self.pipe.set_attack(cfg_atk, inj)
        self.attack_kind = k
        self.say("info", f"attack signal: {k}")
        return True

    def _attack_gate(self):
        """attack.trigger rc (attack/rc_gate.py): (switch True/False/None, attack 허용 여부, 불허 이유). 자체 position
        제어기가 추적 중이고 safety trip 이 없을 때만 허용한다."""
        sw = self.link.rc_switch.state() if getattr(self.link, "rc_switch", None) is not None else None
        if self.fsm.safety_trip:
            return sw, False, "safety trip"
        if not (self.fsm.tracking and (self.fsm.ours or (self.px4_attack and self.fsm.ctrl_mode == "px4"))):
            return sw, False, "not tracking"
        return sw, True, ""

    # -------------------------------------------------------------- timing 기록
    def _timing_cols(self, st, now) -> dict:
        """loop 가 실제로 어떻게 돌았는지 보여 주는 CSV 열: 누적 새 sample 수, 이 tick 이 쓴 position / rate sample 의
        벽시계 age, raw rate stamp, node 시작 뒤 벽시계 시간, 이어 붙인 stamp 튐 횟수."""
        rx = getattr(st, "rx", None) or {}
        self._jumps_last = dict(getattr(st, "jumps", None) or {})
        age = lambda t: (now - t) if t is not None else None       # noqa: E731
        return {"n_pos": st.cnt.get("pos"), "n_att": st.cnt.get("att"), "n_rate": st.cnt.get("rate"),
                "age_pos": age(rx.get("pos", st.t_rx)), "age_att": age(st.t_att_rx), "age_rate": age(rx.get("rate")),
                "ts_rate": (getattr(st, "ts", None) or {}).get("rate"), "t_wall_us": int((now - self.t_wall0) * 1e6),
                "jumps": int(sum((getattr(st, "jumps", None) or {}).values()))}

    def _rate_monitor(self, st, t_us, out, tick_ms, now):
        """PX4 시각 node.rate_monitor.window_s (기본 5 s) 마다: attitude tick 과 position step 주기, tick 간격 p5/p95 (PX4 시각)
        와 그 벽시계 p95, 이어 붙인 PX4 stamp 튐, 강제 position step, 최악 tick 시간, 사용한 position sample 의 age,
        PX4 시각 / 벽시계 (SITL 에서는 RTF, 실기에서는 ~1). '# rates' CSV 주석으로 쓰고 status 줄용으로 보관한다.
        추적 중 attitude tick 이 att_hz +-rate_check.mean_tol 을 벗어나거나 stamp 가 튀면 경고한다. 경고만 하고 trip 하지
        않는다: 강제 한계는 PX4 offboard-loss failsafe 와 stale 검사가 맡는다."""
        w = self._mon
        if w is None:
            self._mon = w = {"t0": t_us, "wall0": now, "wall_prev": now, "n": 0, "pos": 0, "dt": [], "dw": [], "tick": 0.0,
                             "age": [], "jumps": int(sum((getattr(st, "jumps", None) or {}).values())),
                             "resync": self.pipe.sched.n_resync}
            return
        w["n"] += 1
        w["pos"] += int(bool(out.pos_step))
        w["dt"].append(float(out.dt_att))
        w["dw"].append(now - w["wall_prev"])
        w["wall_prev"] = now
        w["tick"] = max(w["tick"], float(tick_ms))
        t_rx = (getattr(st, "rx", None) or {}).get("pos", st.t_rx)
        if t_rx is not None:
            w["age"].append(now - t_rx)
        span = (t_us - w["t0"]) * 1e-6
        if span < float(self.mon_cfg.get("window_s", 5.0)) or w["n"] < 2:
            return
        wall = max(now - w["wall0"], 1e-9)
        dt = 1e3 * np.asarray(w["dt"])
        jumps = int(sum((getattr(st, "jumps", None) or {}).values())) - w["jumps"]
        live = {"t": round(t_us * 1e-6, 3), "span_s": round(span, 2), "att_hz": w["n"] / span, "pos_hz": w["pos"] / span,
                "dt_p5_ms": float(np.percentile(dt, 5)), "dt_p95_ms": float(np.percentile(dt, 95)),
                "wall_p95_ms": 1e3 * float(np.percentile(w["dw"], 95)), "tick_max_ms": w["tick"],
                "pos_age_p95_ms": 1e3 * float(np.percentile(w["age"], 95)) if w["age"] else float("nan"),
                "rtf": span / wall, "jumps": jumps, "pos_resync": self.pipe.sched.n_resync - w["resync"]}
        self.rates_live = live
        self.log.comment("rates " + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in live.items()))
        if jumps:
            self.say("warn", f"{jumps} PX4 timestamp jump(s) in the last {span:.1f} s bridged by the continuous clock "
                             f"(UXRCE_DDS_SYNCT=1 resets?  set UXRCE_DDS_SYNCT=0 on this PX4)")
        att_hz = self.rates["att_hz"]
        if self.fsm.tracking and abs(live["att_hz"] / att_hz - 1.0) > self.rate_mean_tol:
            self.say("warn", f"attitude tick {live['att_hz']:.1f} Hz over the last {span:.1f} s of PX4 time (design "
                             f"{att_hz} Hz): the link or this computer cannot keep the design rate")
        self._mon = None
