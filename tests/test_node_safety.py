"""NodeCore 안전 동작을 numpy plant 와 기록용 가짜 link 로 확인한다 (ROS 없음): EKF reset, handover trim, NaN a_cmd,
이미 OFFBOARD 인 PX4, NaN hold point, 낡은 angular velocity, 측정 sample rate, timer mode timestamp."""
import numpy as np
import pytest

from common.frames import T_euler, compute_J
from common.params import load_profile, plant_vehicle_params
from common.types import NAV_OFFBOARD, AccelCmd
from plant.quad import ActuatorInput, QuadPlant
from ros2_pegasus_isaac.node_core import NodeCore
from tests.conftest import profile
from tests.test_px4_io_pure import SimLink

POSCTL = 2


class RecLink(SimLink):
    def __init__(self):
        super().__init__()
        self.sent = []
        self.trim = None
        self.trim_calls = []

    def send_mode(self, kind):
        super().send_mode(kind)
        self.sent.append(("ocm", kind))

    def send_pos(self, p, v=None, a=None, yaw=0.0):
        super().send_pos(p, v, a, yaw)
        self.sent.append(("pos", np.array(p, float), float(yaw)))

    def send_acc(self, a, yaw=0.0):
        super().send_acc(a, yaw)
        self.sent.append(("acc", np.array(a, float), float(yaw)))

    def send_att(self, th, thr):
        super().send_att(th, thr)
        self.sent.append(("att", np.array(th, float), float(thr)))

    def send_tq(self, tau_n, thr_n, ts):
        super().send_tq(tau_n, thr_n, ts)
        self.sent.append(("tq", np.array(tau_n, float), float(thr_n), int(ts)))

    def send_motors(self, u, ts):
        super().send_motors(u, ts)
        self.sent.append(("mot", np.array(u, float), int(ts)))

    def torque_sp_mean(self, window_s, t_now_us):
        self.trim_calls.append((window_s, t_now_us))
        return self.trim


def make(tmp_path, prof="sitl_C", sets=(), mode="sitl"):
    base = ["node.pilot_surrogate.enable=false", "trajectory.pattern=hover", "trajectory.hover.duration=30.0"]
    cfg = load_profile(profile(prof), base + list(sets))
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    link = RecLink()
    link.cmd = ActuatorInput(kind="pos", p_sp=np.array([0, 0, -5.0]), yaw_sp=0.0)
    t_now = [0.0]
    core = NodeCore(cfg, mode, link, str(tmp_path), say=lambda *a: None, now_fn=lambda: t_now[0])
    return cfg, plant, link, core, t_now


def fly(core, plant, link, t_now, t0, t1, nav=lambda t: POSCTL if t < 0.6 else NAV_OFFBOARD, hook=None,
        att_period_ms=10):
    for k in range(int(round(t0 * 1000)), int(round(t1 * 1000))):
        t = k * 0.001
        t_now[0] = t
        if k % att_period_ms == 0:
            st = plant.measure(t)
            st.t_att_us = k * 1000
            st.nav_state = st.nav_state_user_intention = nav(t)
            if hook is not None:
                st = hook(t, st) or st
            link.st = st
            core.on_attitude(st)
        plant.step(0.001, link.cmd)


def all_finite(sent):
    for s in sent:
        for x in s[1:]:
            if isinstance(x, (np.ndarray, float)) and not np.all(np.isfinite(x)):
                return False
    return True


# ---------------------------------------------------------------- EKF reset
def test_ekf_reset_shifts_reference_start_and_hold(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)
    d = np.array([1.0, -2.0, 0.5])

    def hook(t, st):
        if t >= 4.0:                                     # PX4 reset: 모든 local position 이 +delta 만큼 뛴다
            st.p = st.p + d
            st.xy_reset_counter, st.z_reset_counter = 1, 1
            st.delta_xy, st.delta_z = d[:2].copy(), float(d[2])
        return st

    fly(core, plant, link, t_now, 0.0, 3.99, hook=hook)
    ref_before, start_before = core.traj.ref(core.fsm.t_traj).p.copy(), core.fsm.start_p.copy()
    fly(core, plant, link, t_now, 3.99, 9.0, hook=hook)
    assert core.ekf_resets == 1 and not core.fsm.safety_trip, core.fsm.reason
    assert np.allclose(core.traj.ref(core.fsm.t_traj).p - ref_before, d)
    assert np.allclose(core.fsm.start_p - start_before, d)
    assert np.linalg.norm(plant.p - np.array([0, 0, -5.0])) < 0.1          # 기체는 -delta 만큼 움직이지 않았다


# ---------------------------------------------------------------- handover trim
def test_handover_trim_reaches_controller_in_newton_metres(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["attitude.baseline_pd.ki=[40.0,40.0,10.0]"])
    link.trim = np.array([0.02, -0.03, 0.01])                      # PX4 torque setpoint 평균 (정규화 값)
    seen = []
    ctrl = core.att_ctrl
    orig = ctrl.reset

    def reset(att, ref, trim_body=None):
        orig(att, ref, trim_body=trim_body)
        seen.append((att.euler.copy(), None if trim_body is None else trim_body.copy(), ctrl.ki * ctrl.ie,
                     core.pipe.refb.thr))

    ctrl.reset = reset
    fly(core, plant, link, t_now, 0.0, 8.0)
    assert core.fsm.tq_reached and seen and seen[-1][1] is not None
    th, trim, vi, thr = seen[-1]
    assert link.trim_calls and all(isinstance(c[1], int) for c in link.trim_calls)
    # normalizer 가 PX4 값으로 되돌리는 N m body torque (Normalizer.denormalize 가 역함수).
    # torque 가 0 이 아니면 normalize 의 thrust 출력이 입력과 2 차 항만큼 달라 (tau_n, thr) 왕복은 약 2e-6 까지만 맞는다.
    # 정확한 역변환은 tests/test_mixer_actuation.py 가 확인한다
    tau_n, _, _ = core.pipe.chain.norm.normalize(trim, thr)
    assert np.allclose(tau_n, link.trim, atol=1e-4)
    # baseline 적분기는 그 body torque 가 trim 과 같게 시작한다 (output_frame euler)
    tau_int = -np.linalg.solve(T_euler(th).T, compute_J(th, core.veh.inertia) @ vi)
    assert np.allclose(tau_int, trim, atol=1e-9)


def test_baseline_reset_trim_math():
    from common.params import vehicle_params
    from controllers.baseline_pd import BaselineAttitudePD
    from common.types import AttRef, AttState
    cfg = load_profile(profile("numpy_default"), ["attitude.baseline_pd.ki=[40.0,40.0,10.0]"])
    veh = vehicle_params(cfg["vehicle"])
    trim = np.array([0.05, -0.04, 0.005])
    th = np.array([0.2, -0.15, 0.4])
    for frame in ("euler", "body"):
        c = BaselineAttitudePD(dict(cfg["attitude"], output_frame=frame), veh, 0.01)
        c.reset(AttState(euler=th), AttRef(theta_d=th), trim_body=trim)
        vi = c.ki * c.ie
        T = T_euler(th)
        if frame == "euler":
            tau = -np.linalg.solve(T.T, compute_J(th, veh.inertia) @ vi)
        else:
            tau = -veh.inertia * (T @ vi)
        assert np.allclose(tau, trim, atol=1e-12), frame
        c.reset(AttState(euler=th), AttRef(theta_d=th))                     # trim 없음 -> 적분기 0
        assert not np.any(c.ie)


# ---------------------------------------------------------------- NaN acceleration command
@pytest.mark.parametrize("wiring,t_nan", [("A", 3.0), ("C", 3.0), ("C", 8.0), ("D", 8.0)])
def test_nan_a_cmd_trips_and_never_publishes_garbage(tmp_path, wiring, t_nan):
    """NaN a_cmd 에서 trip 하고 잘못된 명령 (예: 35 deg / thr 0.9) 을 내보내지 않는지 확인한다. C 에서 TRACK 5 s 전은 'att' ladder 단계다."""
    cfg, plant, link, core, t_now = make(tmp_path, sets=[f"wiring={wiring}"])
    orig = core.pos_ctrl.compute
    state = {"nan": False}

    def compute(s, ref, dt):
        out = orig(s, ref, dt)
        return AccelCmd(t=out.t, a_cmd=np.full(3, np.nan), u_fb=np.full(3, np.nan)) if state["nan"] else out

    core.pos_ctrl.compute = compute
    fly(core, plant, link, t_now, 0.0, t_nan)
    assert core.fsm.tracking and not core.fsm.safety_trip
    n0 = len(link.sent)
    state["nan"] = True
    fly(core, plant, link, t_now, t_nan, t_nan + 3.0)
    after = link.sent[n0:]
    assert core.fsm.safety_trip and "compute error FloatingPointError" in core.fsm.reason, core.fsm.reason
    assert all_finite(after)
    assert not [s for s in after if s[0] in ("att", "acc", "tq", "mot")][1:]    # trip 직전 tick 하나까지만
    assert [s for s in after if s[0] == "pos"]                                    # PX4 hold 로 넘어갔다
    assert np.linalg.norm(plant.p - np.array([0, 0, -5.0])) < 1.0


def test_inversion_rejects_nan():
    from common.params import vehicle_params
    from guidance.inversion import accel_to_attitude, build_guidance
    cfg = load_profile(profile("sitl_C"))
    veh = vehicle_params(cfg["vehicle"])
    for a, yaw in (([np.nan] * 3, 0.0), ([0.0, 0.0, np.nan], 0.0), ([0.0, 0.0, 0.0], np.nan), ([np.inf, 0, 0], 0.0)):
        with pytest.raises(FloatingPointError):
            build_guidance(0.0, np.array(a), yaw, veh, cfg["position"])
        with pytest.raises(FloatingPointError):
            accel_to_attitude(np.array(a), yaw, veh, 35.0, 0.05, 0.9)


def test_numpy_runner_stops_on_nan(tmp_path):
    from controllers.base import make_controllers
    from sim.runner import run
    cfg = load_profile(profile("numpy_default"), ["trajectory.pattern=hover"])
    pos, att = make_controllers(cfg)
    orig = pos.compute
    pos.compute = lambda s, r, dt: (AccelCmd(a_cmd=np.full(3, np.nan)) if s.t > 1.0 else orig(s, r, dt))
    m = run(cfg, pos_ctrl=pos, att_ctrl=att, out_dir=str(tmp_path / "nan"), duration=3.0).metrics
    assert m["diverged"] and "non-finite command" in m["diverge_reason"]


# ---------------------------------------------------------------- node 시작 때 이미 OFFBOARD 인 PX4
def test_already_offboard_publishes_nothing(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)
    fly(core, plant, link, t_now, 0.0, 1.5, nav=lambda t: NAV_OFFBOARD)
    assert core.fsm.phase.name == "IDLE" and link.sent == []                # OCM 도 setpoint 도 없음
    # OFFBOARD 를 벗어나면 (armed) 자체 제어 대상이 되어 정상 시작이 된다
    fly(core, plant, link, t_now, 1.5, 4.0, nav=lambda t: POSCTL if t < 2.0 else NAV_OFFBOARD)
    assert core.fsm.phase.name in ("ALIGN", "TRACK") and ("ocm", "pos") in link.sent


def test_already_offboard_field_mode_fails(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, prof="field_A", mode="field")
    fly(core, plant, link, t_now, 0.0, 0.5, nav=lambda t: NAV_OFFBOARD)
    assert core.fsm.failed and core.fsm.phase.name == "DONE" and link.sent == []


def test_shutdown_sends_nothing_when_never_ours(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)
    fly(core, plant, link, t_now, 0.0, 0.5, nav=lambda t: NAV_OFFBOARD)
    core.shutdown_hold()
    assert link.sent == []


# ---------------------------------------------------------------- non-finite state / hold point
def test_nan_state_holds_at_last_finite_position(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)

    def hook(t, st):
        if 2.0 <= t < 2.05:
            st.p = np.array([np.nan, 0.0, -5.0])
        return st

    fly(core, plant, link, t_now, 0.0, 3.0, hook=hook)
    assert core.fsm.safety_trip and "non-finite state" in core.fsm.reason
    assert core.fsm.hold_p is not None and np.all(np.isfinite(core.fsm.hold_p))
    assert all_finite(link.sent)
    pos = [s for s in link.sent if s[0] == "pos"]
    assert pos and np.allclose(pos[-1][1], core.fsm.hold_p)


def test_no_finite_hold_point_stops_all_streams(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path)
    fly(core, plant, link, t_now, 0.0, 2.0)
    assert core.fsm.phase.name in ("ALIGN", "TRACK")
    core.fsm.trip("test", None)
    assert core.fsm.hold_p is None and core.fsm.phase.name == "HOLD"
    n0 = len(link.sent)
    fly(core, plant, link, t_now, 2.0, 2.5)
    assert link.sent[n0:] == []                                              # OCM 없음 -> PX4 offboard-loss failsafe


# ---------------------------------------------------------------- 낡은 angular velocity (split)
def test_stale_angular_velocity_after_handover_trips(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["node.procedure.tq_start_time=1.0"])

    def hook(t, st):
        k = int(round(t * 1000))
        stalled = t >= 5.0
        t_rate = 5.0 if stalled else t
        st.cnt = {"pos": k, "att": k, "rate": k}
        st.rx = {"pos": t, "att": t, "rate": t_rate}
        st.ts = {"pos": k * 1000, "att": k * 1000, "rate": int(t_rate * 1e6)}
        return st

    fly(core, plant, link, t_now, 0.0, 4.9, hook=hook)
    assert core.fsm.ctrl_mode == "C" and not core.fsm.safety_trip
    fly(core, plant, link, t_now, 4.9, 5.3, hook=hook)
    assert core.fsm.safety_trip and "angular velocity" in core.fsm.reason, core.fsm.reason


def test_watchdog_sees_stale_rate(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["node.procedure.tq_start_time=1.0"])
    fly(core, plant, link, t_now, 0.0, 4.0)
    assert core.fsm.ctrl_mode == "C"
    st = link.st
    st.rx = {"pos": t_now[0], "att": t_now[0], "rate": t_now[0] - 0.2}
    st.t_rx = st.t_att_rx = t_now[0]
    core.watchdog()
    assert core.fsm.safety_trip and "angular velocity" in core.fsm.reason


# ---------------------------------------------------------------- 측정 sample rate
@pytest.mark.parametrize("prof,mode", [("sitl_C", "sitl"), ("field_A", "field")])
def test_20hz_stream_refuses_to_start(tmp_path, prof, mode):
    cfg, plant, link, core, t_now = make(tmp_path, prof=prof, mode=mode,
                                         sets=["plant_vehicle.sensor.att_rate_hz=20",
                                               "plant_vehicle.sensor.pos_rate_hz=20"])
    fly(core, plant, link, t_now, 0.0, 6.0, nav=lambda t: POSCTL if t < 4.0 else NAV_OFFBOARD, att_period_ms=50)
    assert core.fsm.phase.name == "IDLE" and "50.0 ms" in (core.rate_block or ""), core.rate_block
    assert link.sent == []                                     # OCM 없음: PX4 가 OFFBOARD 에 들어갈 수조차 없다
    assert core.summary()["rates_meas"]["att_p95_ms"] == pytest.approx(50.0)


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_100hz_stream_starts_and_logs_measured_rates(tmp_path, pos_hz):
    cfg, plant, link, core, t_now = make(tmp_path, sets=[f"position.rate_hz={pos_hz}"])
    fly(core, plant, link, t_now, 0.0, 3.0)
    assert core.fsm.phase.name == "TRACK" and core.rate_block is None
    core.close()
    with open(core.csv_path) as f:
        txt = f.read()
    assert "# measured_rates att_p95_ms=10.00 pos_p95_ms=10.00" in txt


# ---------------------------------------------------------------- timer mode: tick 시각 대 PX4 timestamp
def test_timer_mode_tick_time_does_not_touch_px4_timestamps(tmp_path):
    cfg, plant, link, core, t_now = make(tmp_path, sets=["node.procedure.tq_start_time=1.0"])
    link.trim = np.zeros(3)
    off = 123_456_789                                              # node clock 이 PX4 시각과 멀다
    for k in range(0, 5000):
        t = k * 0.001
        t_now[0] = t
        if k % 10 == 0:
            st = plant.measure(t)
            st.t_att_us = k * 1000
            st.nav_state = st.nav_state_user_intention = POSCTL if t < 0.6 else NAV_OFFBOARD
            link.st = st
            core.on_attitude(st, t_tick_us=off + k * 1000)
            assert st.t_att_us == k * 1000
        plant.step(0.001, link.cmd)
    tq = [s for s in link.sent if s[0] == "tq"]
    assert tq and all(s[3] < off for s in tq)                      # timestamp_sample = PX4 attitude sample
    assert link.trim_calls and all(c[1] < off for c in link.trim_calls)
    assert core.pipe.last.t * 1e6 > off                            # scheduler / generator 는 tick clock 으로 돌았다
