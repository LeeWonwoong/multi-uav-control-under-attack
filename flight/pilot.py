"""무인 SITL 실행용 대리 조종사 (ROS 비의존). 참고 구현 docs/reference/singleUAV_offboard_adp.py 의 IsaacPlatform.pilot_step 을 옮겼다.

단계: wait, arm, takeoff, climb, offboard, flying, hold, land, done. 단계마다 node.yaml pilot_surrogate.timeout 의
제한 시간이 있고, 넘으면 (공중이면) LAND 를 명령하고 절차를 실패로 끝낸다(exit code 3).
링크 인터페이스(ros2_pegasus_isaac.px4_io.PX4Link): cmd_arm(), cmd_takeoff(alt_amsl), cmd_offboard(), cmd_land().
--mode field 에서는 쓰지 않는다(main.py 가 enable: true 를 거부한다). node 시작 때 이미 armed 인 기체는
명령을 보내지 않고 실패로 끝낸다.
"""
from __future__ import annotations

import numpy as np

from common.types import NAV_LAND, NAV_LOITER, NAV_OFFBOARD, NAV_TAKEOFF

from .procedure import Phase

PILOT_HELP = {   # 단계별 제한 시간 초과 때 보여 주는 점검 안내
    "data": "no PX4 topics: is PX4 SITL + MicroXRCEAgent running, same ROS_DOMAIN_ID?",
    "wait": "position estimate never valid: check EKF/GPS messages in the PX4 shell, is Isaac playing?",
    "arm": "arming refused: read 'Arming denied' / 'Preflight Fail' in the PX4 shell",
    "takeoff": "auto takeoff refused: read the PX4 shell",
    "climb": "takeoff altitude not reached / not settled: watch Isaac and nav_state",
    "offboard": "OFFBOARD refused: do setpoints reach PX4 (DDS agent, topic names, stream gate)?",
    "start": "OFFBOARD but the procedure did not start: see the 'already OFFBOARD' warning",
    "land": "land mode refused: read the PX4 shell",
}


class PilotSurrogate:
    def __init__(self, node_cfg: dict):
        pc = node_cfg["pilot_surrogate"]
        self.takeoff_alt = float(pc["takeoff_alt"])
        self.hold_before_land = float(pc["hold_before_land"])
        self.timeout = {k: float(v) for k, v in pc["timeout"].items()}
        self.stage = "wait"
        self.pilot_t = 0.0
        self.stage_t = 0.0
        self.stage_warned = False
        self.nodata_t = 0.0
        self.ground_z = 0.0
        self.rtf_t0 = None
        self.rtf = float("nan")
        self.armed_at_start = None          # 처음 유효한 sample 의 armed 상태. True 면 그 기체는 날리지 않는다

    def _refuse(self, fsm, why):
        self.stage = "done"
        fsm.fail(f"pilot surrogate: {why} -- not ours, no arm/takeoff/land sent. Land and disarm it (or disable "
                 "node.pilot_surrogate) and restart the node.")

    def _go(self, stage):
        self.stage, self.pilot_t, self.stage_t, self.stage_warned = stage, 0.0, 0.0, False

    def _timeout(self, key, t, fsm, say, link=None) -> bool:
        lim = self.timeout[key]
        if t >= lim:
            if link is not None:
                link.cmd_land()
            fsm.fail(f"pilot surrogate stage '{key}' exceeded {lim:.0f} s. {PILOT_HELP[key]}")
            self.stage = "done"
            return True
        if t >= lim / 3.0 and not self.stage_warned:
            self.stage_warned = True
            say("warn", f"pilot surrogate: stage '{key}' stuck for {t:.0f} s (abort at {lim:.0f} s). {PILOT_HELP[key]}")
        return False

    def no_data(self, fsm, dt, say):
        self.nodata_t += dt
        if self.stage == "wait":
            self._timeout("data", self.nodata_t, fsm, say)

    # node 시작 때 disarmed 이고 arm 직전까지 disarmed 인 기체만 날린다. armed 기체는 다른 주체(다른 제어기,
    # 다른 SITL, 조종사)의 것이므로 ARM / TAKEOFF / LAND 를 보내지 않고 절차를 실패로 끝낸다(exit code 3).
    def pilot_step(self, fsm, st, link, dt, say):
        self.pilot_t += dt
        self.stage_t += dt
        s = self.stage
        if self.armed_at_start is None and st.ok:
            self.armed_at_start = bool(st.armed)
            if self.armed_at_start and s == "wait":
                self._refuse(fsm, "the vehicle is already ARMED at node start")
                return
        if s == "wait":
            if st.ok and st.xy_valid and st.z_valid and fsm.phase is Phase.IDLE and self.stage_t > 2.0:
                if st.armed:
                    self._refuse(fsm, "the vehicle was armed by someone else before the surrogate armed it")
                    return
                self._go("arm")
                self.ground_z = float(st.p[2])
                link.cmd_arm(); say("info", "pilot surrogate: arm")
            else:
                self._timeout("wait", self.stage_t, fsm, say)
        elif s == "arm":
            if st.armed:
                self._go("takeoff")
                link.cmd_takeoff(st.ref_alt + self.takeoff_alt)
                say("info", f"pilot surrogate: auto takeoff {self.takeoff_alt:.1f} m")
            elif not self._timeout("arm", self.stage_t, fsm, say) and self.pilot_t > 2.0:
                self.pilot_t = 0.0; link.cmd_arm()
        elif s == "takeoff":
            if st.nav_state == NAV_TAKEOFF:
                self._go("climb")
            elif not self._timeout("takeoff", self.stage_t, fsm, say, link) and self.pilot_t > 2.0:
                self.pilot_t = 0.0; link.cmd_takeoff(st.ref_alt + self.takeoff_alt)
        elif s == "climb":
            alt_ok = abs((self.ground_z - st.p[2]) - self.takeoff_alt) < 0.5
            if st.nav_state == NAV_LOITER and alt_ok and np.linalg.norm(st.v) < 0.3 and self.stage_t > 1.0:
                self._go("offboard")
                link.cmd_offboard(); say("info", "pilot surrogate: switch to OFFBOARD")
            else:
                self._timeout("climb", self.stage_t, fsm, say, link)
        elif s == "offboard":
            if st.nav_state == NAV_OFFBOARD:
                self._go("flying")
            elif not self._timeout("offboard", self.stage_t, fsm, say, link) and self.pilot_t > 1.0:
                self.pilot_t = 0.0; link.cmd_offboard()
        elif s == "flying":
            if fsm.phase is Phase.HOLD:
                self._go("hold")
            elif fsm.phase is Phase.IDLE:
                self._timeout("start", self.stage_t, fsm, say, link)
        elif s == "hold":
            if self.stage_t >= self.hold_before_land:
                self._go("land")
                link.cmd_land(); say("info", "pilot surrogate: land (leaves OFFBOARD)")
        elif s == "land":
            if st.nav_state == NAV_LAND or fsm.phase is Phase.DONE:
                self.stage = "done"
            elif not self._timeout("land", self.stage_t, fsm, say) and self.pilot_t > 1.0:
                self.pilot_t = 0.0; link.cmd_land()

    # real-time factor = PX4 시간 경과 / wall time 경과
    def diag(self, st, now):
        if st.t_att_us is None:
            return
        if self.rtf_t0 is None:
            self.rtf_t0 = (st.t_att_us, now)
            return
        d_wall = now - self.rtf_t0[1]
        if d_wall > 1.0:
            self.rtf = ((st.t_att_us - self.rtf_t0[0]) / 1e6) / d_wall

    def status_extra(self):
        return f"RTF={self.rtf:.2f} pilot={self.stage}"
