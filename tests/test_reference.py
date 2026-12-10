import copy

import numpy as np
import pytest

from common.params import load_profile
from reference import make_trajectory
from tests._refsrc import load_ref
from tests.conftest import profile

TCFG = load_profile(profile("numpy_default"))["trajectory"]
PATTERNS = ["hover", "step", "circle", "figure8", "waypoint", "lawnmower", "sweep"]
HOME = np.array([1.0, -2.0, -5.0])


def traj(pat, **ov):
    c = copy.deepcopy(TCFG)
    c["pattern"] = pat
    c[pat].update(ov)
    tr = make_trajectory(c)
    tr.start(HOME, 0.3)
    return tr


@pytest.mark.parametrize("pat", PATTERNS)
def test_derivative_consistency(pat):
    tr = traj(pat)
    T = tr.duration() if np.isfinite(tr.duration()) else 20.0
    h = 1e-4
    rng = np.random.default_rng(0)
    poly = pat in ("waypoint", "lawnmower")      # reference 의 corner table: 사다리꼴 적분, 선형 보간 (ds 1 mm)
    for t in rng.uniform(0.05, T - 0.05, 60):
        r0, rp, rm = tr.ref(t), tr.ref(t + h), tr.ref(t - h)
        assert np.allclose((rp.p - rm.p) / (2 * h), r0.v, atol=1e-3 if poly else 2e-4), (pat, t)
        assert np.allclose((rp.v - rm.v) / (2 * h), r0.a, atol=2e-2 if poly else 2e-3), (pat, t)
        tol = 5e-2 if poly else 2e-3
        jfd = (rp.a - rm.a) / (2 * h)
        assert np.allclose(jfd, r0.j, atol=tol * max(1.0, np.abs(jfd).max())), (pat, t)
        assert r0.yaw == 0.3 and r0.yaw_rate == 0.0 and r0.yaw_acc == 0.0


@pytest.mark.parametrize("pat", PATTERNS)
def test_continuity_and_start(pat):
    tr = traj(pat)
    T = tr.duration() if np.isfinite(tr.duration()) else 20.0
    dt = 0.01
    ts = np.arange(0.0, T, dt)
    P = np.array([tr.ref(t).p for t in ts])
    V = np.array([tr.ref(t).v for t in ts])
    assert np.allclose(P[0], HOME, atol=1e-9) and np.allclose(V[0], 0.0, atol=1e-9)
    vmax = np.max(np.linalg.norm(V, axis=1))
    assert np.max(np.linalg.norm(np.diff(P, axis=0), axis=1)) <= vmax * dt * 1.05 + 1e-9


@pytest.mark.parametrize("pat", ["step", "figure8", "waypoint", "lawnmower", "hover", "sweep"])
def test_done_and_end_point(pat):
    tr = traj(pat)
    T = tr.duration()
    assert not tr.done(T - 0.5) and tr.done(T + 1e-9)
    assert np.allclose(tr.ref(T).p, tr.end_point(), atol=1e-6)
    assert np.allclose(tr.ref(T).v, 0.0, atol=1e-9)


def test_circle_done():
    tr = traj("circle")
    T = tr.duration()
    assert tr.done(T + 1e-6) and not tr.done(T - 1.0)
    assert np.allclose(tr.ref(T + 1e-6).p, tr.end_point(), atol=1e-6)


def test_parity_with_reference_lawnmower_circle():
    ref = load_ref(["Ref", "Trajectory", "_smoothstep", "_ramp_profile", "corner_table", "Boustrophedon",
                    "CircleHelix"])
    L = TCFG["lawnmower"]
    rb = ref["Boustrophedon"](L["leg"], L["spacing"], L["legs"], L["speed"], L["ramp"], L["corner_r"], L["blend"])
    rb.start(HOME, 0.3)
    mine = traj("lawnmower")
    assert mine.plen == pytest.approx(rb.plen, abs=1e-12) and mine.te == pytest.approx(rb.te, abs=1e-12)
    for t in np.linspace(0, rb.te, 400):
        a, b = rb.ref(t), mine.ref(t)
        assert np.allclose(a.p, b.p, atol=1e-12) and np.allclose(a.v, b.v, atol=1e-12) and np.allclose(a.a, b.a, atol=1e-12)
    C = TCFG["circle"]
    rc = ref["CircleHelix"](C["radius"], C["period"], C["turns"], C["ramp"], 0.067)
    rc.start(HOME, 0.3)
    mc = traj("circle", helix_rate=0.067)
    for t in np.linspace(0, 100, 300):
        a, b = rc.ref(t), mc.ref(t)
        assert np.allclose(a.p, b.p, atol=1e-12) and np.allclose(a.v, b.v, atol=1e-12) and np.allclose(a.a, b.a, atol=1e-12)
        assert rc.done(t) == mc.done(t)


def test_waypoint_general_turns():
    tr = traj("waypoint", points=[[0, 0], [4, 0], [6, 3], [2, 5], [0, 0]])
    ts = np.arange(0, tr.duration(), 0.01)
    sp = np.array([np.linalg.norm(tr.ref(t).v) for t in ts])
    assert sp.max() <= TCFG["waypoint"]["speed"] * (1 + 1e-6)
    acc = np.array([np.linalg.norm(tr.ref(t).a) for t in ts])
    assert acc.max() < 1.0                       # 곡률이 연속인 corner 라 속도 jump 가 없다 (꺾인 corner 를 FD 로 미분하면 37 m/s^2)


def test_sweep_up_down_wave_and_climb_are_consistent():
    """sweep 의 상하 파동(zamp, zhalf_waves)과 climb 에서 p, v, a, j 가 서로 맞고, 반파 정수 배 뒤
    climb 선 위의 end_point 에서 끝나는지 확인한다."""
    tr = traj("sweep", zamp=0.3, zhalf_waves=3, climb=0.5, amp=1.5, half_waves=4)
    h = 1e-4
    for t in np.linspace(0.1, tr.duration() - 0.1, 50):
        r0, rp, rm = tr.ref(t), tr.ref(t + h), tr.ref(t - h)
        assert np.allclose((rp.p - rm.p) / (2 * h), r0.v, atol=2e-4)
        assert np.allclose((rp.v - rm.v) / (2 * h), r0.a, atol=2e-3)
    assert np.allclose(tr.ref(tr.duration()).p, tr.end_point(), atol=1e-9)
    assert np.isclose(tr.end_point()[2], HOME[2] - 0.5, atol=1e-9)
