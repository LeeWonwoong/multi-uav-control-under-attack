"""비행 절차 상태 기계 (ROS 비의존). 참고 구현 docs/reference/singleUAV_offboard_adp.py 의 FlightProcedure 를 옮기고 target 이름을 A/C/D 로 바꿨다.

phase     IDLE, ALIGN, TRACK, HOLD, DONE 순서로 진행한다.
ctrl_mode PX4 스택을 어디까지 자체 제어기로 대체하는지: 'px4' | 'A' | 'att' | 'C' | 'D'
  target 이 C/D 이면 TRACK 은 'att' (PX4 attitude + rate 유지, 자체 Theta_d) 로 시작해 tq_start_time 뒤에 C/D 로 바꾼다.
command(): 'pos' | 'acc' | 'att' | 'tq' | 'mot' | None
armed 기체가 OFFBOARD 로 전환되는 순간에만 시작한다(node 시작 때 이미 OFFBOARD 이면 기다린다).
safety trip 이 나면 현재 위치에서 PX4 position control 로 HOLD 한다.
시간은 update() 에 넘긴 dt 로 진행한다(node 는 PX4 timestamp_sample 차, wall clock 이 아니다).
handover_pending / track_started 플래그로 제어기 reset 시점을 알린다.
"""
from __future__ import annotations

import math
from enum import Enum, auto

import numpy as np

from common.types import NAV_NAMES, NAV_OFFBOARD

TARGETS = ("px4", "A", "C", "D", "att")


class Phase(Enum):
    IDLE = auto()
    ALIGN = auto()
    TRACK = auto()
    HOLD = auto()
    DONE = auto()


class FlightProcedure:
    def __init__(self, traj, wiring_target: str, node_cfg: dict):
        if wiring_target not in TARGETS:
            raise ValueError(f"wiring target must be one of {TARGETS}, got {wiring_target!r}")
        self.traj = traj
        self.target = wiring_target
        pc = node_cfg["procedure"]
        self.align_time, self.tq_start = float(pc["align_time"]), float(pc["tq_start_time"])
        self.phase = Phase.IDLE
        self.ctrl_mode = "px4"
        self.t_phase = 0.0
        self.t_traj = 0.0
        self.start_p = None
        self.yaw = 0.0
        self.hold_p = None
        self.reason = ""
        self.safety_trip = False
        self.tq_reached = False
        self.failed = False
        self.events = []
        self.seen_not_ob = False
        self._warned_stale_ob = False
        self.handover_pending = False      # 방금 att 에서 C/D 로 넘어갔다 (TD 와 attitude controller reset)
        self.track_started = False         # 방금 TRACK 이 시작됐다 (position controller reset)
        self.start_block = None            # NodeCore 가 넣는 시작 거부 사유 (예: sample rate 검사)
        self._warned_block = None

    def _say(self, msg, level="info"):
        self.events.append((level, msg))

    def _to(self, phase, msg=""):
        self.phase, self.t_phase = phase, 0.0
        if msg:
            self._say(msg, "warn" if phase in (Phase.HOLD, Phase.DONE) else "info")

    def update(self, st, dt: float):
        self.t_phase += dt
        in_ob = st.nav_state == NAV_OFFBOARD
        if self.phase is Phase.IDLE:
            if st.ok and st.armed and not in_ob:
                self.seen_not_ob = True
            if in_ob and not self.seen_not_ob and not self._warned_stale_ob:
                self._warned_stale_ob = True
                self._say("PX4 is already OFFBOARD (left over from a previous run). Not starting: switch to another "
                          "mode and back to OFFBOARD after arming.", "warn")
            if st.ok and st.xy_valid and st.z_valid and st.armed and in_ob and self.seen_not_ob:
                finite = bool(np.all(np.isfinite(np.asarray(st.p, float))) and math.isfinite(float(st.heading)))
                block = self.start_block or (None if finite else "non-finite position/heading")
                if block:
                    if self._warned_block != block:
                        self._warned_block = block
                        self._say(f"OFFBOARD entered but NOT starting: {block}", "error")
                    return
                self.start_p = np.asarray(st.p, float).copy()
                self.yaw = float(st.heading)
                self.traj.start(self.start_p, self.yaw)
                self._to(Phase.ALIGN, f"OFFBOARD entered. start NED ({st.p[0]:.2f}, {st.p[1]:.2f}, {st.p[2]:.2f}), "
                                      f"heading {math.degrees(self.yaw):.1f} deg, align {self.align_time:.0f} s")
            return
        if self.phase is Phase.DONE:
            return
        if not st.armed:
            self.reason = self.reason or "disarmed (landed or crashed)"
            self._to(Phase.DONE, "disarmed. finishing.")
            return
        if not in_ob:
            self.reason = self.reason or "pilot left OFFBOARD"
            self._to(Phase.DONE, f"left OFFBOARD ({NAV_NAMES.get(st.nav_state, st.nav_state)}). finishing.")
            return
        if self.phase is Phase.ALIGN:
            if self.t_phase >= self.align_time:
                self.t_traj = 0.0
                self.ctrl_mode = {"px4": "px4", "A": "A", "att": "att", "C": "att", "D": "att"}[self.target]
                self.track_started = True
                self._to(Phase.TRACK, f"trajectory start ({self.traj.describe()}), ctrl_mode {self.ctrl_mode}"
                         + (f", handover to {self.target} after {self.tq_start:.0f} s" if self.target in ("C", "D") else ""))
            return
        if self.phase is Phase.TRACK:
            self.t_traj += dt
            if self.target in ("C", "D") and self.ctrl_mode == "att" and self.t_traj >= self.tq_start:
                self.ctrl_mode = self.target
                self.tq_reached = True
                self.handover_pending = True
                self._say(f"handover: ctrl_mode {self.target} (PX4 keeps only allocation"
                          + (")" if self.target == "C" else ": nothing)"), "warn")
            if self.traj.done(self.t_traj):
                self.hold_p = self.traj.end_point()
                self.ctrl_mode = "px4"
                self.reason = "trajectory complete"
                self._to(Phase.HOLD, "trajectory complete. holding the last reference with PX4 position control.")
            return

    def fail(self, reason):
        if self.phase is Phase.DONE:
            return
        self.failed = True
        self.reason = f"failed: {reason}"
        self.phase, self.t_phase = Phase.DONE, 0.0
        self._say(f"FAILED: {reason}", "error")

    # p_now 가 없거나 유한하지 않으면 hold_p = None. NodeCore 는 setpoint 와 OCM 을 보내지 않고,
    # PX4 의 offboard-loss failsafe 가 기체를 넘겨받는다.
    def trip(self, reason, p_now):
        if self.phase in (Phase.ALIGN, Phase.TRACK):
            p = None if p_now is None else np.asarray(p_now, float)
            self.hold_p = p.copy() if p is not None and p.shape == (3,) and np.all(np.isfinite(p)) else None
            self.ctrl_mode = "px4"
            self.safety_trip = True
            self.reason = f"safety: {reason}"
            where = "the current position" if self.hold_p is not None else "NO finite position -> streams stopped"
            self._to(Phase.HOLD, f"SAFETY TRIP ({reason}). PX4 position hold at {where}.")
            self.events[-1] = ("error", self.events[-1][1])

    def shift_frame(self, d) -> bool:
        """PX4 EKF position reset (VehicleLocalPosition delta_xy / delta_z, new = old + delta) 처리.
        local frame 에 있는 점(시작점, hold 점, 궤적 기준점)을 d (3,) 만큼 옮긴다. PX4 FlightTasks 가 setpoint 를
        옮기는 것과 같다. 옮긴 것이 있으면 True."""
        d = np.asarray(d, dtype=float)
        if d.shape != (3,) or not np.all(np.isfinite(d)) or not np.any(d):
            return False
        moved = False
        if self.start_p is not None:
            self.start_p = self.start_p + d
            self.traj.start(np.asarray(self.traj.home, float) + d, self.traj.yaw)
            moved = True
        if self.hold_p is not None:
            self.hold_p = self.hold_p + d
            moved = True
        return moved

    @property
    def tracking(self):
        return self.phase is Phase.TRACK

    @property
    def ours(self):
        """자체 제어기가 명령을 만드는 중인지 (TRACK 이고 px4 baseline 이 아님)."""
        return self.phase is Phase.TRACK and self.ctrl_mode != "px4"

    # wiring D 는 'mot' (motor 명령)
    def command(self):
        if self.phase in (Phase.IDLE, Phase.ALIGN, Phase.HOLD):
            return "pos"
        if self.phase is Phase.TRACK:
            return {"px4": "pos", "A": "acc", "att": "att", "C": "tq", "D": "mot"}[self.ctrl_mode]
        return None
