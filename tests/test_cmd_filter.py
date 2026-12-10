"""docs/CMD_FILTER.md §6 의 단위 시험을 두 position rate 에서 확인한다 (staircase: 50 Hz 에서 2 tick, 100 Hz 에서 1 tick)."""
import math

import numpy as np
import pytest

from common.params import deep_merge, effective_cmd_filter, load_profile
from common.types import GuidanceOut
from guidance.attitude_ref import AttitudeRefBuilder
from guidance.cmd_filter import (AnalyticDeriv, CommandFilter2, FiniteDiff, Linear3, TrackingDifferentiator,
                                 make_deriv_gen)
from tests._refsrc import load_ref
from tests.conftest import profile

CF = effective_cmd_filter(load_profile(profile("numpy_default")))   # 50 Hz preset 적용 (foh, h0)
H = 0.01


def gen(name, **ov):
    c = deep_merge(CF, {"generator": name, **ov})
    return make_deriv_gen(c, 35.0)


def run1(g, v, dts=None):
    """axis 0 에 입력 수열 v 를 넣고 (나머지 0) axis 0 의 (z1, z2, z2dot) 을 (N,3) 으로 돌려준다."""
    Z = []
    for k, vk in enumerate(v):
        dt = H if dts is None else dts[k]
        z1, z2, z2d = g.update(np.array([vk, 0.0, 0.0]), dt)
        Z.append((z1[0], z2[0], z2d[0]))
    return np.array(Z)


def test_step_response_td_lin3_cf():
    st = np.r_[np.zeros(10), 0.2 * np.ones(190)]
    Ztd = run1(gen("td", td={"r": [40.0] * 3, "h0": [0.03] * 3}), st)
    assert Ztd[:, 0].max() - 0.2 <= 1e-3
    assert np.abs(Ztd[:, 2]).max() <= 40.0 * (1 + 1e-9)
    bad = np.where(np.abs(Ztd[:, 0] - 0.2) > 0.002)[0]
    assert (bad.max() - 9) * H <= 0.3                                   # 1 % settling <= 0.3 s
    Zl = run1(gen("lin3"), st)
    assert Zl[:, 0].max() - 0.2 <= 1e-3
    Zc = run1(gen("cf"), st)
    assert np.isfinite(Zc).all() and abs(Zc[-1, 0] - 0.2) < 1e-3


def test_ramp_derivative_accuracy():
    s = 0.5
    t = np.arange(0, 5, H)
    v = s * t
    h0 = 0.03
    Z = run1(gen("td", td={"r": [40.0] * 3, "h0": [h0] * 3}), v)
    assert abs(Z[-1, 1] - s) < 1e-6
    assert (v[-1] - Z[-1, 0]) == pytest.approx(2 * h0 * s, rel=0.05)
    Zl = run1(gen("lin3"), v)
    assert abs(Zl[-1, 1] - s) < 1e-6
    wn = 2 * math.pi * CF["lin3"]["fn_hz"]
    # z1 = x_{k+1} (구간 끝) 대 v_k: (s+wn)^-3 의 lag 3/wn 에서 h/2 를 뺀다 (ZOH 입력 이동, 끝점)
    assert (v[-1] - Zl[-1, 0]) == pytest.approx((3.0 / wn - H / 2) * s, rel=0.05)


def _staircase(pos_hz, T=12.0):
    t = np.arange(0, T, H)
    hold = 100 // pos_hz
    true = 0.15 * np.sin(2 * t)
    return t, true, 0.3 * np.cos(2 * t), -0.6 * np.sin(2 * t), hold


def _via_builder(c, pos_hz):
    t, true, dtrue, ddtrue, hold = _staircase(pos_hz)
    g = make_deriv_gen(c, 35.0)
    rb = AttitudeRefBuilder(g, c, hold)
    rb.reset(np.array([0.0, 0, 0]), np.array([0.3, 0, 0]))
    Z = []
    for k, tk in enumerate(t):
        if k % hold == 0:
            rb.set_command(GuidanceOut(theta_d=np.array([true[k], 0.0, 0.0])))
        a = rb.step(tk, H)
        Z.append((a.z1[0], a.dtheta_d[0], a.ddtheta_d[0]))
    s = t > 2
    Z = np.array(Z)
    return (np.sqrt(np.mean((Z[s, 1] - dtrue[s]) ** 2)), np.sqrt(np.mean((Z[s, 2] - ddtrue[s]) ** 2)),
            np.max(np.abs(Z[s, 2])))


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_staircase_smoothness_default_preset(pos_hz):
    """기본(rate preset) TD 의 staircase 평활도: 50 Hz 는 foh, 100 Hz 는 zoh."""
    cfg = load_profile(profile("numpy_default"), [f"position.rate_hz={pos_hz}"])
    c = effective_cmd_filter(cfg)
    z2, z2d, peak = _via_builder(c, pos_hz)
    assert z2d < 0.2 and peak < 2.0
    # torque clip 에서 정한 r = [3.9, 3.8, 0.2] (docs/CMD_FILTER.md §4 규칙 3) 은 r = 40 보다 TD 선형 영역을 자주 벗어난다.
    # z2 RMS 0.034 (50 Hz foh) / 0.026 (100 Hz zoh), r = 40 이면 0.024 / 0.015 (계산값, docs/CMD_FILTER.md §5)
    assert z2 < 0.04


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_all_generators_beat_fd(pos_hz):
    base = deep_merge(CF, {"input_hold": "zoh"})
    z2_fd = _via_builder(deep_merge(base, {"generator": "fd"}), pos_hz)[0]
    for name in ("td", "lin3", "cf"):
        z2 = _via_builder(deep_merge(base, {"generator": name}), pos_hz)[0]
        if pos_hz == 50:
            assert z2 < z2_fd / 4, name
        else:                     # 100 Hz 에는 staircase 가 없어 잡음 없는 신호에서 fd 가 깨끗하고 filter 는 lag 만 생긴다
            assert z2 < 0.05, name


def test_td_zoh_at_50hz_is_noisy_and_foh_fixes_it():
    zoh = _via_builder(deep_merge(CF, {"generator": "td", "input_hold": "zoh"}), 50)[1]
    foh = _via_builder(deep_merge(CF, {"generator": "td", "input_hold": "foh"}), 50)[1]
    assert zoh > 10 * foh


def test_lin3_parity_with_reference():
    ref = load_ref(["AttitudeDiff", "_expm"])
    rd = ref["AttitudeDiff"](H, CF["lin3"]["fn_hz"])
    mine = Linear3(deep_merge(CF, {"wrap": [False, False, False]}))
    rng = np.random.default_rng(7)
    seq = np.cumsum(rng.normal(0, 0.02, (300, 3)), axis=0)
    for v in seq:
        d1, d2 = rd.step(v)
        _, z2, z2d = mine.update(v, H)
        assert np.max(np.abs(z2 - d1)) < 1e-12 and np.max(np.abs(z2d - d2)) < 1e-12


@pytest.mark.parametrize("name", ["td", "lin3", "cf"])
def test_yaw_wrap(name):
    t = np.arange(0, 3, H)
    yaw = ((3.0 + 0.4 * t) + np.pi) % (2 * np.pi) - np.pi
    g = gen(name, td={"r": [40, 30, 8], "h0": [0.02, 0.02, 0.03]})
    Z = []
    for y in yaw:
        z1, z2, _ = g.update(np.array([0.0, 0.0, y]), H)
        Z.append((z1[2], z2[2]))
    Z = np.array(Z)
    assert np.all(np.abs(Z[100:, 1] - 0.4) < 0.01)
    assert np.all(Z[:, 0] > -np.pi) and np.all(Z[:, 0] <= np.pi)
    jumps = np.abs(np.diff(Z[:, 0]))
    assert np.all((jumps < 0.05) | (jumps > 2 * np.pi - 0.05))          # +-pi wrap 자체만


@pytest.mark.parametrize("name", ["td", "lin3", "cf"])
def test_irregular_dt(name):
    rng = np.random.default_rng(11)
    dts = rng.choice([0.008, 0.01, 0.012], size=600)
    t = np.cumsum(dts) - dts[0]
    Z = run1(gen(name), 0.5 * t, dts)
    assert np.isfinite(Z).all()
    if name == "td":             # TD 는 지난 dt 만큼 전파하고 입력을 sample 하므로 ramp 에서 정확하다
        assert np.max(np.abs(Z[300:, 1] - 0.5)) < 0.005
    else:                        # 입력을 hold (ZOH) 하는 선형 filter 는 jitter 가 있는 staircase 를 본다 (여기서는 dt +-20 %)
        e = Z[300:, 1] - 0.5     # lin3 0.47 %, cf 1.15 % RMS (계산값) -> 한계 1 % / 1.5 %
        assert np.sqrt(np.mean(e * e)) < (0.005 if name == "lin3" else 0.0075)


@pytest.mark.parametrize("cls", [TrackingDifferentiator, Linear3, CommandFilter2, FiniteDiff])
def test_reset(cls):
    g = cls(CF)
    th0, dth0 = np.array([0.1, -0.2, 1.0]), np.array([0.3, 0.0, -0.1])
    g.reset(th0, dth0)
    if cls is FiniteDiff:
        z1, z2, z2d = g.update(th0, H)
        assert np.allclose(z1, th0) and np.isfinite(z2d).all()
        return
    if cls is Linear3:
        z1, z2, z2d = g.update(th0, H)          # 한 step 뒤의 구간 평균 출력
        assert np.allclose(z1, th0 + dth0 * H, atol=1e-3) and np.isfinite(z2d).all()
        return
    z1, z2, z2d = g.update(th0, H)
    assert np.allclose(z1, th0) and np.allclose(z2, dth0) and np.isfinite(z2d).all()


def test_analytic_stub():
    g = AnalyticDeriv(CF)
    g.reset(np.zeros(3))
    with pytest.raises(NotImplementedError):
        g.update(np.zeros(3), H)


@pytest.mark.parametrize("pos_hz,hold", [(50, 2), (100, 1)])
def test_builder_zoh_hold_matches_rate(pos_hz, hold):
    """theta_d_raw 가 position tick 에서만, 곧 `hold` attitude tick 마다 바뀌는지 확인한다."""
    c = deep_merge(CF, {"generator": "td", "input_hold": "zoh"})
    rb = AttitudeRefBuilder(make_deriv_gen(c), c, hold)
    rb.reset(np.zeros(3))
    raws = []
    for k in range(20):
        if k % hold == 0:
            rb.set_command(GuidanceOut(theta_d=np.array([0.01 * k, 0, 0])))
        raws.append(rb.step(k * H, H).theta_d_raw[0])
    changes = np.count_nonzero(np.diff(raws))
    assert changes == 20 // hold - 1


def test_builder_foh_interpolates_one_period_late():
    c = deep_merge(CF, {"generator": "fd", "input_hold": "foh"})
    rb = AttitudeRefBuilder(make_deriv_gen(c), c, 2)
    rb.reset(np.zeros(3))
    seen = []
    for k in range(8):
        if k % 2 == 0:
            rb.set_command(GuidanceOut(theta_d=np.array([float(k), 0, 0])))
        seen.append(rb.step(k * H, H).z1[0])                    # fd: z1 = generator 입력
    assert np.allclose(seen, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
