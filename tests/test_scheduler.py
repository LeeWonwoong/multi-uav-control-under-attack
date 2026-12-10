import numpy as np
import pytest

from common.params import deep_merge, effective_cmd_filter, load_profile
from common.types import GuidanceOut
from flight.scheduler import LoopScheduler
from guidance.attitude_ref import AttitudeRefBuilder
from guidance.cmd_filter import make_deriv_gen
from tests.conftest import profile


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_counts_per_second(pos_hz):
    s = LoopScheduler(100, pos_hz)
    runs = [s.on_att_sample(k * 10000) for k in range(100)]
    assert sum(runs) == pos_hz and s.n_att == 100 and s.hold_ticks == 100 // pos_hz
    if pos_hz == 50:
        assert runs == [True, False] * 50
    else:
        assert all(runs)


@pytest.mark.parametrize("bad", [(100, 30), (100, 0), (100, 75), (100, 200), (100, 7)])
def test_invalid_rates(bad):
    with pytest.raises(ValueError):
        LoopScheduler(*bad)
    with pytest.raises(ValueError):
        LoopScheduler(100, 50, resync_gap_slots=1.0)


def _holds(ts, pos_hz=50):
    s = LoopScheduler(100, pos_hz)
    runs = np.array([s.on_att_sample(int(t)) for t in ts])
    return np.diff(np.flatnonzero(runs)), s


def test_gap_resync():
    s = LoopScheduler(100, 50)
    # 70 ms gap: position step 은 gap 뒤 첫 tick 에서 돌고 거기서 다시 센다. 놓친 step 은 다시 돌리지 않는다
    gap = [0, 10000, 20000, 90000, 100000, 110000, 120000, 130000]
    assert [s.on_att_sample(x) for x in gap] == [True, False, True, True, False, True, False, True]
    assert s.n_pos == 5 and s.n_resync == 1
    s.reset()
    assert [s.on_att_sample(x) for x in (50000, 60000, 10000, 20000)] == [True, False, True, False]   # 시각이 뒤로 감


@pytest.mark.parametrize("phase_us", [5000, 9800, 9990])
def test_hold_pattern_constant_under_jitter_at_slot_edge(phase_us):
    """10 ms +- 0.3 ms sample 의 두 번째 tick 마다 20 ms slot 경계에 걸려도 hold 가 언제나 2 tick 인지 확인한다."""
    rng = np.random.default_rng(1)
    ts = phase_us + np.arange(400) * 10000 + rng.normal(0, 300, 400)
    h, s = _holds(ts)
    assert set(h.tolist()) == {2} and s.n_resync == 0
    rng2 = np.random.default_rng(0)                                  # jitter 가 더 커도 평균 rate 는 50 Hz
    t = np.cumsum(rng2.normal(10000, 800, 1000)).astype(int)
    h2, s2 = _holds(t)
    assert set(h2.tolist()) == {2} and abs(s2.n_pos / ((t[-1] - t[0]) / 1e6) - 50) < 1.0


def test_hold_pattern_at_12ms_spacing():
    """12 ms 간격 sample (4 ms publisher 에 PX4 DDS throttle) 에서도 정확히 2 tick 마다 돈다 (41.7 Hz).
    이 rate 를 받아들일지는 scheduler 가 아니라 NodeCore 의 measured-rate 검사가 정한다."""
    h, s = _holds(np.arange(0, 2_000_000, 12000))
    assert set(h.tolist()) == {2} and s.n_resync == 0


@pytest.mark.parametrize("phase_us", [5000, 9800])
def test_td_smooth_under_jitter_with_time_based_foh(phase_us):
    """position step 에서 sample 한 0.3 rad/s ramp, jitter 가 있는 attitude tick, 측정 dt 로 foh 입력 증분이
    tick 당 약 0.003 rad 로 유지되고 TD z2dot 이 0 근처에 머무는지 확인한다."""
    cf = deep_merge(effective_cmd_filter(load_profile(profile("numpy_default"))), {"generator": "td",
                                                                                     "input_hold": "foh"})
    rng = np.random.default_rng(3)
    ts = (phase_us + np.arange(300) * 10000 + rng.normal(0, 300, 300)).astype(int)
    s = LoopScheduler(100, 50)
    rb = AttitudeRefBuilder(make_deriv_gen(cf), cf, 2, 0.01)
    rb.reset(np.zeros(3), np.array([0.3, 0.0, 0.0]))
    zd, vin, t_prev = [], [], None
    for t in ts:
        dt = 0.01 if t_prev is None else (t - t_prev) * 1e-6
        t_prev = t
        if s.on_att_sample(t):
            rb.set_command(GuidanceOut(theta_d=np.array([0.3 * t * 1e-6, 0.0, 0.0]), F=13.0, thr=0.335))
        a = rb.step(t * 1e-6, dt)
        vin.append(rb._input(t * 1e-6)[0])
        zd.append(a.ddtheta_d[0])
    dv = np.diff(np.array(vin[100:]))
    zd = np.array(zd[100:])
    assert np.all(np.abs(dv - 0.003) < 0.0012)
    assert np.sqrt(np.mean(zd ** 2)) < 0.3 and np.max(np.abs(zd)) < 1.0


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_pipeline_passes_nominal_dt_to_position_controller(pos_hz):
    """이산 position controller 는 언제나 공칭 1/pos_hz 를 받고, 측정 주기는 log 에 남는지 확인한다."""
    from common.params import plant_vehicle_params, vehicle_params
    from controllers.base import make_controllers
    from flight.pipeline import ControlPipeline
    from plant.quad import QuadPlant
    from reference import make_trajectory
    cfg = load_profile(profile("numpy_default"), [f"position.rate_hz={pos_hz}", "trajectory.pattern=hover"])
    veh = vehicle_params(cfg["vehicle"])
    pos, att = make_controllers(cfg, veh)
    seen = []
    orig = pos.compute
    pos.compute = lambda st, ref, dt: (seen.append(dt), orig(st, ref, dt))[1]
    pipe = ControlPipeline(cfg, veh, pos, att)
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    traj = make_trajectory(cfg["trajectory"])
    traj.start(np.array([0, 0, -5.0]), 0.0)
    st = plant.measure(0.0)
    st.t_att_us = 0
    pipe.reset(st)
    meas = []
    t_us = 0
    for k in range(60):
        t_us += 10000 + (3000 if k % 7 == 3 else 0)        # 불규칙한 간격
        st = plant.measure(t_us * 1e-6)
        st.t_att_us = t_us
        out = pipe.tick(st, traj.ref(t_us * 1e-6), ours=True, t_traj=t_us * 1e-6)
        if out.pos_step and np.isfinite(out.dt_pos_meas):
            meas.append(out.dt_pos_meas)
    assert seen and all(d == pytest.approx(1.0 / pos_hz) for d in seen)
    assert max(meas) > 1.0 / pos_hz + 0.002                       # 측정 주기는 공칭과 다르고 그 값이 보고된다
