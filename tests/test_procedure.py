import copy

import numpy as np
import pytest

from common.params import load_profile
from common.types import NAV_LOITER, NAV_OFFBOARD, NAV_TAKEOFF, VehicleState
from flight.pilot import PilotSurrogate
from flight.procedure import FlightProcedure, Phase
from flight.safety import Safety
from reference import make_trajectory
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))
NODE = CFG["node"]
POSCTL = 2
DT = 0.01


def st(nav=POSCTL, armed=True, p=(0.0, 0.0, -5.0), ok=True):
    return VehicleState(ok=ok, p=np.array(p, float), nav_state=nav, nav_state_user_intention=nav, armed=armed,
                        xy_valid=True, z_valid=True, heading=0.2)


def fsm(target="C", dur=3.0):
    tr = make_trajectory(dict(CFG["trajectory"], pattern="hover", hover={"duration": dur}))
    return FlightProcedure(tr, target, NODE)


def run(f, s, seconds):
    for _ in range(int(round(seconds / DT))):
        f.update(s, DT)


def test_already_offboard_does_not_start():
    f = fsm()
    run(f, st(NAV_OFFBOARD), 1.0)
    assert f.phase is Phase.IDLE
    assert any("already OFFBOARD" in m for _, m in f.events)


def test_full_ladder_C():
    f = fsm("C", dur=8.0)
    run(f, st(POSCTL), 0.1)
    f.update(st(NAV_OFFBOARD), DT)
    assert f.phase is Phase.ALIGN and np.allclose(f.start_p, [0, 0, -5]) and f.yaw == pytest.approx(0.2)
    assert f.command() == "pos"
    run(f, st(NAV_OFFBOARD), NODE["procedure"]["align_time"] + 0.02)
    assert f.phase is Phase.TRACK and f.ctrl_mode == "att" and f.command() == "att" and f.track_started
    run(f, st(NAV_OFFBOARD), NODE["procedure"]["tq_start_time"] + 0.02)
    assert f.ctrl_mode == "C" and f.command() == "tq" and f.handover_pending and f.tq_reached
    run(f, st(NAV_OFFBOARD), 4.0)
    assert f.phase is Phase.HOLD and f.ctrl_mode == "px4" and f.command() == "pos"
    f.update(st(NAV_LOITER), DT)
    assert f.phase is Phase.DONE and f.command() is None


@pytest.mark.parametrize("target,cmd", [("A", "acc"), ("px4", "pos"), ("D", "att")])
def test_targets(target, cmd):
    f = fsm(target, dur=20.0)
    run(f, st(POSCTL), 0.05)
    run(f, st(NAV_OFFBOARD), NODE["procedure"]["align_time"] + 0.05)
    assert f.phase is Phase.TRACK and f.command() == cmd
    if target == "D":
        run(f, st(NAV_OFFBOARD), NODE["procedure"]["tq_start_time"] + 0.02)
        assert f.command() == "mot"


def test_trip_and_disarm():
    f = fsm("C", dur=20.0)
    run(f, st(POSCTL), 0.05)
    run(f, st(NAV_OFFBOARD), 3.0)
    f.trip("test", np.array([1.0, 2.0, -5.0]))
    assert f.phase is Phase.HOLD and f.safety_trip and np.allclose(f.hold_p, [1, 2, -5]) and f.command() == "pos"
    assert f.events[-1][0] == "error"
    f.update(st(NAV_OFFBOARD, armed=False), DT)
    assert f.phase is Phase.DONE


def test_fail_sets_failed():
    f = fsm()
    f.fail("timeout")
    assert f.failed and f.phase is Phase.DONE


def test_safety_checks():
    s = Safety(CFG["position"], CFG["attitude"], NODE)
    v = st()
    v.t_rx = 10.0
    assert not s.stale_pos(v, 10.2) and s.stale_pos(v, 10.31)
    v.t_att_rx = 10.0
    assert s.stale_att(v, 10.06)
    assert s.att_exceeded(np.radians([16.0, 0.0, 50.0])) and not s.att_exceeded(np.radians([10.0, 10.0, 90.0]))
    assert s.out_of_bounds([30.0, 0.0, -5.0], [0, 0, -5]) and s.out_of_bounds([0, 0, -25.0], [0, 0, -5])
    assert s.out_of_bounds([3.0, 4.0, -6.0], [0, 0, -5]) is None
    assert s.nonfinite(np.array([0.0, np.nan])) and not s.nonfinite(np.zeros(3))
    assert np.linalg.norm(s.clip_acc(np.array([10.0, 0, 0]))) == pytest.approx(5.0)
    assert np.allclose(s.clip_torque(np.array([1.0, -1.0, 1.0])), [0.1752, -0.1752, 0.0148])


class FakeLink:
    def __init__(self):
        self.calls = []

    def cmd_arm(self):
        self.calls.append("arm")

    def cmd_takeoff(self, alt):
        self.calls.append(("takeoff", alt))

    def cmd_offboard(self):
        self.calls.append("offboard")

    def cmd_land(self):
        self.calls.append("land")


def _pilot_cfg(**to):
    node = copy.deepcopy(NODE)
    node["pilot_surrogate"]["timeout"].update(to)
    return node


def test_pilot_happy_path():
    node = _pilot_cfg()
    f = fsm("C", dur=1.0)
    pil = PilotSurrogate(node)
    link = FakeLink()
    say = lambda *a: None
    s = st(POSCTL, armed=False, p=(0, 0, 0))
    for _ in range(300):
        pil.pilot_step(f, s, link, DT, say)
    assert "arm" in link.calls and pil.stage == "arm"
    s.armed = True
    pil.pilot_step(f, s, link, DT, say)
    assert pil.stage == "takeoff" and ("takeoff", 5.0) in link.calls
    s.nav_state = NAV_TAKEOFF
    pil.pilot_step(f, s, link, DT, say)
    s.nav_state, s.p = NAV_LOITER, np.array([0.0, 0.0, -5.0])
    for _ in range(150):
        pil.pilot_step(f, s, link, DT, say)
    assert pil.stage == "offboard" and "offboard" in link.calls


@pytest.mark.parametrize("stage_key", ["data", "wait", "arm"])
def test_pilot_timeouts_fail(stage_key):
    node = _pilot_cfg(**{stage_key: 1.0})
    f = fsm()
    pil = PilotSurrogate(node)
    link = FakeLink()
    msgs = []
    say = lambda lvl, m: msgs.append((lvl, m))
    s = st(POSCTL, armed=False, ok=(stage_key != "data"))
    if stage_key == "wait":
        s.xy_valid = False
    for _ in range(400):                  # wait 단계는 arm 전에 2 s 넘게 기다리고, 그 뒤 arm timeout 1 s
        if stage_key == "data":
            pil.no_data(f, DT, say)
        else:
            pil.pilot_step(f, s, link, DT, say)
    assert f.failed, stage_key            # -> node exit code 3
    assert any(lvl == "warn" for lvl, _ in msgs)


@pytest.mark.parametrize("armed_when", ["at_start", "before_arm"])
def test_pilot_refuses_a_vehicle_it_did_not_arm(armed_when):
    """이미 arm 된 기체(다른 SITL 실험, 조종사)에는 ARM / TAKEOFF / LAND 를 보내지 않는지 확인한다."""
    f = fsm()
    pil = PilotSurrogate(_pilot_cfg())
    link = FakeLink()
    say = lambda *a: None
    s = st(NAV_LOITER, armed=(armed_when == "at_start"))
    for k in range(400):
        if armed_when == "before_arm" and k == 50:
            s.armed = True                                  # 기다리는 동안 다른 쪽이 arm 했다
        pil.pilot_step(f, s, link, DT, say)
    assert f.failed and pil.stage == "done" and link.calls == []


def test_start_needs_finite_position_and_no_block():
    f = fsm()
    run(f, st(POSCTL), 0.05)
    f.start_block = "rate check: attitude samples every 50 ms"
    run(f, st(NAV_OFFBOARD), 0.5)
    assert f.phase is Phase.IDLE and any("NOT starting" in m for _, m in f.events)
    f.start_block = None
    bad = st(NAV_OFFBOARD, p=(np.nan, 0.0, -5.0))
    f.update(bad, DT)
    assert f.phase is Phase.IDLE
    f.update(st(NAV_OFFBOARD), DT)
    assert f.phase is Phase.ALIGN


def test_trip_with_nonfinite_point_and_frame_shift():
    f = fsm("C", dur=20.0)
    run(f, st(POSCTL), 0.05)
    run(f, st(NAV_OFFBOARD), 3.0)
    home = f.traj.home.copy()
    assert f.shift_frame([1.0, -1.0, 0.5]) and np.allclose(f.traj.home - home, [1.0, -1.0, 0.5])
    assert np.allclose(f.start_p, [1.0, -1.0, -4.5])
    f.trip("nan", np.array([np.nan, 0.0, -5.0]))
    assert f.phase is Phase.HOLD and f.hold_p is None


def test_descent_below_start_trip():
    node = copy.deepcopy(NODE)
    node["safety"]["max_descent_below_start"] = 1.5
    s = Safety(CFG["position"], CFG["attitude"], node)
    assert s.out_of_bounds([0, 0, -2.6], [0, 0, -2.5]) is None             # 시작점보다 0.1 m 아래
    assert "below the start point" in s.out_of_bounds([0, 0, -0.9], [0, 0, -2.5])
    assert s.out_of_bounds([0, 0, -4.0], [0, 0, -2.5]) is None             # 상승은 max_alt_dev 로만 제한한다
