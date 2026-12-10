"""PX4 시각 기준의 loop timing: stamp jump 연결, 양자화된 stream 의 시작 전 rate 검사, pipeline 의 dt 상한, 비행 중 rate
monitor 를 확인한다. 패턴은 Isaac log 에서 잰 것이다: 4 ms physics 면 attitude sample 이 8/12 ms 간격,
UXRCE_DDS_SYNCT=1 reset 이면 raw PX4 boot-time sample 하나 뒤 +0.38 s."""
from __future__ import annotations

import numpy as np
import pytest

from common.frames import euler_to_quat
from common.stamp_clock import StampClock
from common.types import NAV_OFFBOARD
from tests.test_node_safety import POSCTL, make
from tests.test_px4_io_pure import M, make_link


# ------------------------------------------------------------------ StampClock
def test_stamp_clock_follows_regular_and_real_gaps():
    c = StampClock(0.01)
    out = [c.update(1_000_000 + 10_000 * k, 0.01 * k) for k in range(50)]
    assert out == [1_000_000 + 10_000 * k for k in range(50)] and c.jumps == 0
    # sample 300 ms 손실: wall clock 도 같이 갔으므로 실제 gap 으로 둔다
    assert c.update(1_000_000 + 10_000 * 49 + 300_000, 0.49 + 0.30) == 1_000_000 + 10_000 * 49 + 300_000
    assert c.jumps == 0


def test_stamp_clock_long_real_outage_is_not_a_jump():
    """한 stream 이 2.5 s 끊기고 wall clock 이 같이 가면, 그 stream 의 연속 clock 이 뒤처지지 않는지 확인한다
    (평균 step 하나로 이으면 att/rate skew 검사가 trip 한다)."""
    c = StampClock(0.01)
    for k in range(10):
        c.update(10_000 * k, 0.01 * k)
    assert c.update(10_000 * 9 + 2_500_000, 0.09 + 2.5) == 10_000 * 9 + 2_500_000 and c.jumps == 0


def test_stamp_clock_slow_simulation_is_not_a_jump():
    c = StampClock(0.01)
    for k in range(20):                     # RTF 0.5: wall time 20 ms 당 PX4 시각 10 ms, 그 뒤 150 ms gap
        c.update(10_000 * k, 0.02 * k)
    c.update(10_000 * 19 + 150_000, 0.02 * 19 + 0.30)
    assert c.jumps == 0


def test_stamp_clock_bridges_synct_reset():
    """Isaac log 에서 본 경우: raw PX4 boot time (-1.796e12 ms) 이 찍힌 sample 하나 뒤 +376 ms, wall 간격 10 ms."""
    c = StampClock(0.01)
    base = 1_796_000_000_000_000
    for k in range(30):
        c.update(base + 10_000 * k, 0.01 * k)
    before = c.c
    c.update(33_612_000, 0.30)                       # raw boot time
    c.update(base + 10_000 * 29 + 376_000, 0.31)     # offset 재추정: +376 ms
    c.update(base + 10_000 * 30 + 376_000, 0.32)
    assert c.jumps == 2
    assert c.c - before == pytest.approx(30_000, abs=300)       # 약 10 ms step 셋, 0.38 s jump 없음
    with pytest.raises(ValueError):
        StampClock(0.01, jump_s=0.1, max_gap_s=0.05)


def test_px4link_keeps_raw_stamps_and_ticks_on_continuous_ones():
    wall = [0.0]
    node, link = make_link()
    link.wall = lambda: wall[0]
    fired = []
    link.on_attitude = lambda s: fired.append((s.t_att_us, s.t_att_c_us))
    q = list(euler_to_quat([0.0, 0.0, 0.0]))
    raw = [1_000_000 + 10_000 * k for k in range(10)] + [5_000] + [1_000_000 + 10_000 * 9 + 380_000]
    for k, ts in enumerate(raw):
        wall[0] = 0.01 * k
        node.subs["/fmu/out/vehicle_attitude"](M(q=q, timestamp=ts + 100, timestamp_sample=ts))
    st = link.read()
    assert [r for r, _ in fired] == raw                      # PX4 쪽 stamp 는 그대로
    c = [x for _, x in fired]
    assert np.all(np.diff(c) > 0) and max(np.diff(c)) <= 10_500
    assert st.jumps["att"] == 2 and st.t_att_c_us == c[-1]


# ------------------------------------------------------------------ 시작 전 rate 검사
def _idle_stream(core, link, plant, t_now, periods_ms, n=120, pos_every=1):
    """주어진 attitude 주기를 반복하며 IDLE sample (armed, OFFBOARD 아님) 을 넣는다."""
    t_us, t_pos = 1_000_000, None
    for k in range(n):
        t_us += int(periods_ms[k % len(periods_ms)] * 1000)
        t_now[0] = t_us * 1e-6
        st = plant.measure(t_us * 1e-6)
        st.t_att_us = st.t_att_c_us = t_us
        if k % pos_every == 0:
            t_pos = t_us
        st.t_pos_us = st.t_pos_c_us = t_pos               # plant 자체의 sample-and-hold stamp 를 덮어쓴다
        st.nav_state = st.nav_state_user_intention = POSCTL
        link.st = st
        core.on_attitude(st)


@pytest.mark.parametrize("periods,blocked", [
    ([8, 12], False),          # Isaac 4 ms physics: 평균 10.0, p99 12
    ([4, 16], False),
    ([10], False),             # 실기 FC / 200 Hz physics
    ([14.3], True),            # 포화된 serial link, 약 70 Hz
    ([5], True),               # 너무 빠름: 100 Hz gain 이 200 Hz 로 돈다
    ([10, 10, 10, 10, 10, 10, 10, 10, 10, 30], True),   # 평균 12 ms, gap 30 ms
])
def test_rate_check_on_quantized_streams(tmp_path, periods, blocked):
    cfg, plant, link, core, t_now = make(tmp_path)
    _idle_stream(core, link, plant, t_now, periods)
    assert (core.rate_block is not None) == blocked, core.rate_block
    assert core.rates_meas["att_mean_ms"] == pytest.approx(float(np.mean(periods)), rel=0.02)
    core.close()


def test_position_samples_faster_than_the_loop_pass(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["position.rate_hz=50"])
    _idle_stream(core, link, plant, t_now, [10], pos_every=1)      # 50 Hz loop 에 100 Hz position: 허용
    assert core.rate_block is None
    cfg2, plant2, link2, core2, t_now2 = make(tmp_path / "b", sets=["position.rate_hz=50"])
    _idle_stream(core2, link2, plant2, t_now2, [10], n=200, pos_every=3)  # 33 Hz position: 거부
    assert core2.rate_block is not None and "position" in core2.rate_block
    core.close(); core2.close()


# ------------------------------------------------------------------ 비행 중
def _fly_track(core, link, plant, t_now, t1, jump_at=None):
    from common.types import NAV_OFFBOARD as OB
    raw_off = 0
    for k in range(int(t1 * 1000)):
        t = k * 0.001
        t_now[0] = t
        if k % 10 == 0:
            st = plant.measure(t)
            if jump_at is not None and t >= jump_at:
                raw_off = 380_000                       # SYNCT reset: 여기서부터 raw stamp +0.38 s
            st.t_att_us = k * 1000 + raw_off            # raw (PX4 로 다시 publish)
            st.t_att_c_us = k * 1000                    # PX4Link 의 연결 clock 값
            st.nav_state = st.nav_state_user_intention = POSCTL if t < 0.6 else OB
            link.st = st
            core.on_attitude(st)
        plant.step(0.001, link.cmd)


def test_tick_time_is_the_continuous_clock(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["node.safety.rate_check.enable=false"])
    _fly_track(core, link, plant, t_now, 4.0, jump_at=3.0)
    assert core.fsm.phase.name == "TRACK"
    assert core.pipe.sched.n_resync == 0                      # raw jump 에서 position step 이 몰리지 않는다
    assert core.last_out.dt_att == pytest.approx(0.01)
    core.close()


def test_pipeline_caps_dt_att(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)
    st = plant.measure(0.0)
    st.t_att_us = 1_000_000
    ref = core._hold_ref(st)
    core.pipe.reset(st)
    core.pipe.tick(st, ref, ours=False, t_traj=0.0, t_us=1_000_000)
    out = core.pipe.tick(st, ref, ours=False, t_traj=0.0, t_us=1_000_000 + 1_796_009_000_000_000)
    assert out.dt_att == pytest.approx(3 * core.rates["dt_att"])
    core.close()


def test_rate_monitor_writes_windows_and_warns_on_slow_tick(tmp_path):
    said = []
    cfg, plant, link, core, t_now = make(tmp_path, sets=["node.safety.rate_check.enable=false"])
    core.say = lambda level, msg: said.append((level, msg))
    _fly_track(core, link, plant, t_now, 11.0)
    lv = core.rates_live
    assert lv and lv["att_hz"] == pytest.approx(100.0, rel=0.02) and lv["pos_hz"] == pytest.approx(50.0, rel=0.03)
    assert lv["jumps"] == 0 and not any("attitude tick" in m for _, m in said)
    core.close()
    txt = open(core.csv_path).read()
    assert txt.count("# rates t=") >= 2
    header = [l for l in txt.splitlines() if l.startswith("t,state")][0].split(",")
    assert header[-8:-6] == ["t_wall_us", "jumps"] and header[-6:-3] == ["vfb_x", "vfb_y", "vfb_z"]
    assert header[-3:] == ["dhat1", "dhat2", "dhat3"]              # attitude DOB 추정값 열이 끝에 붙는다
    # tracking 중 70 Hz attitude stream -> warning (trip 아님)
    said.clear()
    cfg, plant, link, core, t_now = make(tmp_path / "slow", sets=["node.safety.rate_check.enable=false"])
    core.say = lambda level, msg: said.append((level, msg))
    for k in range(int(9.0 * 1000)):
        t = k * 0.001
        t_now[0] = t
        if k % 14 == 0:
            st = plant.measure(t)
            st.t_att_us = st.t_att_c_us = k * 1000
            st.nav_state = st.nav_state_user_intention = POSCTL if t < 0.6 else NAV_OFFBOARD
            link.st = st
            core.on_attitude(st)
        plant.step(0.001, link.cmd)
    assert core.fsm.phase.name == "TRACK" and not core.fsm.safety_trip
    assert any(level == "warn" and "attitude tick" in m for level, m in said)
    core.close()


def test_vel_blend_makes_velocity_agree_with_position_and_skips_jumps():
    """position.vel_blend (flight/vel_blend.py): position 에 없는 느린 EKF 속도 bias 를 fc 아래에서 없애고, EKF position
    reset (2 m jump) 은 건너뛰며, 꺼져 있으면 EKF 속도를 그대로 두는지 확인한다."""
    from flight.vel_blend import VelBlend
    off = VelBlend(None)
    assert not off.enabled and np.allclose(off.update(0.0, np.zeros(3), np.array([0.1, 0.2, 0.3])), [0.1, 0.2, 0.3])
    vb = VelBlend({"enabled": True, "fc_hz": 0.3})
    t = np.arange(0.0, 20.0, 0.02)
    for tk in t:                                   # 참값 0.5 m/s north, EKF 속도는 0.6, EKF position 은 참값과 일치
        out = vb.update(tk, np.array([0.5 * tk + (2.0 if tk >= 10.0 else 0.0), 0.0, -2.0]),
                        np.array([0.6, 0.0, 0.05]))
    assert out[0] == pytest.approx(0.5, abs=1e-3) and vb.n_skip == 1
    assert out[2] == pytest.approx(0.05)           # 높이 축은 그대로 (N, E 축만)
    same = vb.update(t[-1], np.array([99.0, 0.0, 0.0]), np.array([0.6, 0.0, 0.0]))   # 새 stamp 없음: update 없음
    assert same[0] == pytest.approx(0.5, abs=1e-3)


def test_invalid_ekf_position_in_flight_trips_after_half_a_second():
    """flight/safety.py invalid_pos: xy_valid / z_valid 가 node.safety.invalid_pos_s 동안 false 면 True, 짧은 blip 은
    False, 다시 valid 면 timer 가 reset 되는지 확인한다."""
    from types import SimpleNamespace as NS
    from common.params import load_profile
    from flight.safety import Safety
    cfg = load_profile("config/profiles/numpy_default.yaml")
    s = Safety(cfg["position"], cfg["attitude"], cfg["node"])
    ok, bad = NS(xy_valid=True, z_valid=True), NS(xy_valid=False, z_valid=True)
    assert not s.invalid_pos(ok, 0.0)
    assert not s.invalid_pos(bad, 1.0) and not s.invalid_pos(bad, 1.3)
    assert not s.invalid_pos(ok, 1.4)                       # blip 끝
    assert not s.invalid_pos(bad, 2.0) and s.invalid_pos(bad, 2.5)


def test_trim_bias_all_keeps_px4_trim_under_an_integral_attitude_controller():
    """node.handover.trim_bias (node_core._keep_trim): 'auto' 는 적분 동작이 없는 attitude controller 에만 PX4 hover trim 을
    유지하고 'all' 은 모두 유지하는지 확인한다. tau_body_max clip 이 적분도 제한하기 때문이다
    (Isaac twin 에서 LQI 는 0.0148 N m yaw clip 을 지나 0.02-0.07 N m yaw trim 을 만들지 못했다)."""
    from types import SimpleNamespace as NS
    from ros2_pegasus_isaac.node_core import NodeCore
    trim = np.array([-0.15, 0.10, 0.03])
    for mode, integral, kept in (("auto", True, False), ("auto", False, True), ("all", True, True), (None, False, False)):
        said = []
        fake = NS(att_ctrl=NS(integral=integral), handover_cfg={"trim_bias": mode},
                  pipe=NS(chain=NS(tau_bias=np.zeros(3))), say=lambda lvl, msg: said.append(msg))
        NodeCore._keep_trim(fake, trim)
        assert np.allclose(fake.pipe.chain.tau_bias, trim if kept else 0.0), (mode, integral)
