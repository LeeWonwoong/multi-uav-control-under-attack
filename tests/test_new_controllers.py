"""game MPC, SMC + DOB (position, attitude), ADP 비교 기준 제어기를 확인한다.

필요한 class 가 없거나 구현 전(ImportError / NotImplementedError)이면 그 시험은 skip 하므로
controllers/position_mpc.py, position_smc.py, attitude_smc.py, dob.py 를 지워도 시험 묶음이 깨지지 않는다."""
import os

import numpy as np
import pytest

from common.params import load_profile, validate_rates, vehicle_params
from common.types import AttRef, AttState, Ref, State

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"))
VEH = vehicle_params(CFG["vehicle"])
DT = validate_rates(CFG)["dt_pos"]
DTA = validate_rates(CFG)["dt_att"]


def build(kind, name, cfg=None):
    """controller 를 만든다. 파일이 없거나 구현 전이면 skip 한다."""
    from controllers.base import make_attitude_controller, make_position_controller
    c = cfg or CFG
    try:
        if kind == "pos":
            return make_position_controller(name, c["position"], VEH, DT)
        return make_attitude_controller(name, c["attitude"], VEH, DTA)
    except (ImportError, NotImplementedError) as e:
        pytest.skip(f"{kind} controller {name!r} not implemented: {e}")


def st(p, v, t=0.0):
    return State(t=t, p=np.asarray(p, float), v=np.asarray(v, float))


# ---------------------------------------------------------------- game MPC
def test_mpc_unconstrained_first_move_is_the_hinf_gain():
    mpc, hinf = build("pos", "mpc"), build("pos", "hinf")
    rng = np.random.default_rng(0)
    for _ in range(20):
        p, v = rng.uniform(-0.3, 0.3, 3), rng.uniform(-0.2, 0.2, 3)
        ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
        a, b = mpc.compute(st(p, v), ref, DT), hinf.compute(st(p, v), ref, DT)
        assert np.allclose(a.a_cmd, b.a_cmd, atol=1e-6) and not mpc.active.any()
    assert np.allclose(mpc.Gunc[0][0], -mpc.K[0, [0, 3]], atol=1e-6)          # U* 의 첫 행 = -K (x 축)
    assert np.allclose(mpc.worst_case_w(None, None), hinf.worst_case_w(None, None))


def test_mpc_refuses_a_horizon_the_attacker_can_exploit():
    cfg = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"), ["position.mpc.horizon=60"])
    from controllers.base import make_position_controller
    try:
        with pytest.raises(ValueError, match="horizon"):
            make_position_controller("mpc", cfg["position"], VEH, DT)
    except (ImportError, NotImplementedError) as e:
        pytest.skip(str(e))


@pytest.mark.parametrize("attack", [0.0, 1.2])
def test_mpc_keeps_the_box_and_the_speed_limit_on_its_model(attack):
    """이상적 double integrator (설계 model) 에서 x 로 10 m step: |command| <= acc_max 를 늘 지키고, 공격이 없으면 속도가
    계획 한계에 머물며 상수 공격이 있으면 약 attack * dt 만큼만 넘는지 확인한다."""
    mpc = build("pos", "mpc")
    mpc.drag_ff = False
    vmax, amax = float(mpc.vel_max[0]), float(mpc.acc_max[0])
    p, v = np.array([-10.0, 0.0, 0.0]), np.zeros(3)
    ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
    peak, res = 0.0, []
    for k in range(int(12.0 / DT)):
        out = mpc.compute(st(p, v, k * DT), ref, DT)
        assert np.all(np.abs(out.a_cmd) <= amax + 1e-9)
        if mpc.active[0]:
            res.append(mpc.qp[0].res)
        a = out.a_cmd + np.array([attack, 0.0, 0.0])
        p, v = p + DT * v + 0.5 * DT * DT * a, v + DT * a
        peak = max(peak, abs(v[0]))
    assert peak <= vmax + attack * DT + 2e-3, peak
    assert peak > vmax - 0.05                                   # 한계에 실제로 닿았다 (제약이 active)
    assert mpc.n_qp > 0 and np.median(res) < 1e-5 and max(res) < 0.05      # 행을 1 / dt 로 scale: 0.05 = 1 mm/s

    assert abs(p[0]) < (0.05 if attack == 0.0 else 1.3)          # 도착 (상수 공격은 offset w / k_p 를 남긴다)
    hinf = build("pos", "hinf")
    hinf.drag_ff = False
    p, v, peak_h = np.array([-10.0, 0.0, 0.0]), np.zeros(3), 0.0
    for k in range(int(12.0 / DT)):
        a = np.clip(hinf.compute(st(p, v), ref, DT).a_cmd, -amax, amax) + np.array([attack, 0.0, 0.0])
        p, v = p + DT * v + 0.5 * DT * DT * a, v + DT * a
        peak_h = max(peak_h, abs(v[0]))
    assert peak_h > vmax + 0.5                                   # clip 한 H∞ law 는 한계를 지키지 못한다


def test_mpc_qp_failure_follows_the_previous_plan_then_stops():
    """solver 가 끝내지 못한 QP (time limit, 수치 문제) 에서 명령이 튀지 않는지 확인한다. 그 tick 은 직전 계획의 현재 몫을 쓰고,
    mpc.max_fail_ticks 번 연속 실패하면 예외를 낸다 (node 는 PX4 hold 로 넘어간다).
    상자로 자른 무제약 H∞ 이동으로 대신하면 한 tick 에 명령이 5 m/s^2 뒤집히므로 쓰지 않는다."""
    mpc = build("pos", "mpc")
    if not hasattr(mpc, "max_fail"):
        pytest.skip("position_mpc.py has no QP-failure handling (max_fail)")
    mpc.drag_ff = False
    s = {"p": np.array([-10.0, 0.0, 0.0]), "v": np.zeros(3)}
    ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))

    def step():
        out = mpc.compute(st(s["p"], s["v"]), ref, DT)
        s["p"], s["v"] = s["p"] + DT * s["v"] + 0.5 * DT * DT * out.a_cmd, s["v"] + DT * out.a_cmd
        return out.a_cmd.copy()

    prev = None
    for _ in range(int(2.0 / DT)):                  # 10 m step 에서 2 s 뒤: 속도 한계로 순항 중
        prev = step()
    assert mpc.active[0], "the speed limit should bind here"

    def broken(q):
        def solve(g, lo, hi, x0=None):
            q.ok, q.status = False, "forced failure"
            return q.x
        return solve
    for q in mpc.qp:
        q.solve = broken(q)
    for _ in range(mpc.max_fail):
        a = step()
        assert np.abs(a - prev).max() < 0.5, (a, prev)   # 여기서 정상 tick 간 변화는 0.4 m/s^2
        prev = a
    with pytest.raises(RuntimeError, match="not solved"):
        step()


# ---------------------------------------------------------------- DOB


def dob_cls():
    try:
        from controllers.dob import DisturbanceObserver, InnerLoopModel
        DisturbanceObserver(1.0, 0.01, 1.0)
        InnerLoopModel(1.0, 0.05, 0.02)
    except (ImportError, NotImplementedError) as e:
        pytest.skip(str(e))
    return DisturbanceObserver, InnerLoopModel


def test_dob_follows_a_disturbance_with_its_time_constant():
    DOB, _ = dob_cls()
    l, h, d = 4.0, 0.02, np.array([0.8, -0.5, 0.0])
    ob = DOB(l, h, 3.0)
    x = np.zeros(3)
    ob.reset(x)
    est = []
    for k in range(200):
        dh = ob.update(x)
        u = -dh                                                  # 보상
        ob.set_input(u)
        x = x + h * (u + d)
        est.append(dh.copy())
    est = np.array(est)
    assert np.allclose(est[-1], d, atol=1e-3)
    k63 = int(np.argmax(est[:, 0] >= 0.632 * d[0]))
    assert abs(k63 * h - 1.0 / l) < 0.06                         # 1 차 lag 1 / l
    assert np.allclose(ob.update(x, hold=np.array([True, False, False]))[0], (1 - l * h) * est[-1, 0], atol=2e-2)
    with pytest.raises(ValueError):
        DOB(60.0, h, 3.0)                                        # l dt >= 1


def test_dob_clamp_and_inner_model():
    DOB, Inner = dob_cls()
    ob = DOB(4.0, 0.02, 0.5)
    x = np.zeros(3)
    for _ in range(300):
        dh = ob.update(x); ob.set_input(-dh); x = x + 0.02 * (-dh + 2.0)
    assert np.allclose(dh, 0.5)                                  # d_max 에서 clamp, 그 이상 wind-up 없음
    m = Inner([37.0, 37.0, 400.0], 0.05, 0.02)
    y = [m.step(np.zeros(3))]
    for _ in range(60):
        y.append(m.step(np.array([5.0, 0.2, 5.0])))
    y = np.array(y)
    assert y[-1] == pytest.approx([5.0, 0.2, 5.0], abs=2e-2)
    t50 = [0.02 * int(np.argmax(y[:, j] >= 0.5 * y[-1, j])) for j in range(3)]
    assert t50[0] > t50[2] and t50[0] > t50[1]                   # rate 제한 축의 큰 step 이 가장 느리다
    assert np.all(np.diff(y[:, 0]) >= -1e-9)                     # overshoot 없음


# ---------------------------------------------------------------- SMC + DOB
def run_smc(dob: bool, d_fn, T=20.0):
    cfg = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"),
                       [f"position.smc.dob.enable={'true' if dob else 'false'}"])
    c = build("pos", "smc", cfg)
    c.drag_ff = False
    p, v = np.array([0.5, -0.3, 0.2]), np.zeros(3)
    ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
    c.reset(st(p, v), ref)
    e, a_lag = [], np.zeros(3)
    for k in range(int(T / DT)):
        out = c.compute(st(p, v, k * DT), ref, DT)
        a_lag = a_lag + (1 - np.exp(-DT / 0.08)) * (out.a_cmd - a_lag)      # 작은 attitude-loop lag
        a = a_lag + d_fn(k * DT)
        p, v = p + DT * v + 0.5 * DT * DT * a, v + DT * a
        e.append(np.linalg.norm(p))
    return np.array(e), c


def test_smc_reaches_the_surface_and_the_dob_removes_a_slow_attack():
    none = lambda t: np.zeros(3)                                            # noqa: E731
    e0, c0 = run_smc(True, none)
    assert e0[-1] < 2e-3 and np.all(np.abs(c0.s) < 1e-2)
    atk = lambda t: np.array([0.8 * np.sin(2 * np.pi * 0.2 * t), 0.6, 0.0])  # noqa: E731
    e_off, _ = run_smc(False, atk)
    e_on, c_on = run_smc(True, atk)
    k = int(8.0 / DT)
    assert np.sqrt(np.mean(e_on[k:] ** 2)) < 0.5 * np.sqrt(np.mean(e_off[k:] ** 2))
    assert abs(c_on.d_hat[1] - 0.6) < 0.1                                   # 상수 성분을 추정한다


def test_smc_command_is_clipped_like_the_actuation_chain():
    c = build("pos", "smc")
    ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
    out = c.compute(st([30.0, -30.0, 5.0], [0.0, 0.0, 0.0]), ref, DT)
    assert np.linalg.norm(out.a_cmd) <= c.acc_max + 1e-9 and c._sat
    assert set(("e", "a_drag", "s", "d_hat")) <= set(out.info)


def test_attitude_smc_feedforward_and_sign():
    c = build("att", "smc")
    th = np.array([0.05, -0.03, 0.2])
    att = AttState(euler=th, euler_dot=np.zeros(3), omega=np.zeros(3))
    ref = AttRef(theta_d=th.copy(), dtheta_d=np.zeros(3), ddtheta_d=np.array([0.5, 0.0, 0.0]))
    from common.frames import compute_J
    u = c.compute(att, ref, DTA)
    assert np.allclose(u, compute_J(th, VEH.inertia) @ ref.ddtheta_d, atol=1e-9)       # 오차 없음: feed-forward 만
    att2 = AttState(euler=th + np.array([0.1, 0.0, 0.0]), euler_dot=np.zeros(3), omega=np.zeros(3))
    c2 = build("att", "smc")
    u2 = c2.compute(att2, AttRef(theta_d=th.copy()), DTA)
    assert u2[0] < 0.0                                                      # roll 을 되민다


# ---------------------------------------------------------------- ADP 비교 기준 = reference node 의 class
def test_adp_matches_the_reference_classes_step_by_step():
    from tests._refsrc import load_ref
    ref = load_ref(["IIRLaw", "make_law", "PositionHJI", "AttitudeHJB", "compute_J", "compute_C", "T_euler"])
    a = CFG["position"]["adp"]
    hji = ref["PositionHJI"](DT, a["gamma"], np.diag([a["Q_pos"]] * 3 + [a["Q_vel"]] * 3), a["R"] * np.eye(3),
                             a["T"] * np.eye(3), "iir", a["alpha"], a["W_init"])
    cfg = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"), ["position.adp.drag_ff=false"])
    mine = build("pos", "adp", cfg)
    rng = np.random.default_rng(1)
    for k in range(200):
        x, xr, ar = rng.normal(0, 0.5, 6), rng.normal(0, 0.5, 6), rng.normal(0, 0.3, 3)
        e, u, w, u_chk = hji.step(x, xr, ar, learn=True)
        out = mine.compute(st(x[:3], x[3:]), Ref(p=xr[:3], v=xr[3:], a=ar), DT)
        assert np.allclose(out.a_cmd, u_chk, atol=1e-12) and np.allclose(mine.worst_case_w(None, None), w, atol=1e-12)
    assert np.allclose(mine.W, hji.W, atol=1e-10) and not np.allclose(mine.W, a["W_init"])
    b = CFG["attitude"]["adp"]
    cfg2 = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"), ["attitude.adp.coriolis=ref"])
    hjb = ref["AttitudeHJB"](DTA, np.diag(VEH.inertia), np.diag([b["Q_att"]] * 3 + [b["Q_om"]] * 3), b["R"] * np.eye(3), b["ut_max"],
                             "iir", b["beta"], b["W_init"], VEH)
    mine_a = build("att", "adp", cfg2)
    for k in range(200):
        th, dth = rng.normal(0, 0.15, 3), rng.normal(0, 0.3, 3)
        thd, dthd, ddthd = th + rng.normal(0, 0.03, 3), rng.normal(0, 0.2, 3), rng.normal(0, 1.0, 3)
        _, u_t, tau_b = hjb.step(th, dth, thd, dthd, ddthd, learn=True)
        u = mine_a.compute(AttState(euler=th, euler_dot=dth), AttRef(theta_d=thd, dtheta_d=dthd, ddtheta_d=ddthd), DTA)
        assert np.allclose(u, hjb.u_t + hjb.u_ff, atol=1e-10)
    assert np.allclose(mine_a.W_bar, hjb.W_bar, atol=1e-8)


def test_registry_names():
    from controllers.base import ATT_CONTROLLERS, POS_CONTROLLERS, attitude_controller_name
    assert {"mpc", "smc", "adp"} <= set(POS_CONTROLLERS) and {"smc", "adp"} <= set(ATT_CONTROLLERS)
    assert attitude_controller_name({"controller": "mpc"}) == "lqr"
    assert attitude_controller_name({"controller": "smc"}) == "smc" and attitude_controller_name({"controller": "adp"}) == "adp"


def test_mpc_observer_option_removes_a_steady_bias():
    """option position.mpc.dob (기본 꺼짐): game MPC 에는 적분 동작이 없어 상수 외란이 정상 offset 을 남기고, observer 를 켜면
    offset 이 없어지는지 확인한다. 50 Hz 축별 double integrator, d = (0.3, -0.2, 0.1) m/s^2, reference 정지."""
    from common.types import Ref, State
    from controllers.base import make_controllers
    dt = 0.02
    d = np.array([0.3, -0.2, 0.1])
    out = {}
    for en in (False, True):
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"),
                           [f"position.mpc.dob.enable={str(en).lower()}", "position.mpc.dob.tau_in=0.0",
                            "position.mpc.dob.inner_model=null", "position.drag_ff.enable=false"])
        cfg["controller"] = "mpc"
        pos, _ = make_controllers(cfg, vehicle_params(cfg["vehicle"]))
        p, v = np.zeros(3), np.zeros(3)
        ref = Ref(t=0.0, p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
        st = State(t=0.0, p=p.copy(), v=v.copy(), q=np.array([1.0, 0, 0, 0]))
        pos.reset(st, ref)
        for k in range(int(20.0 / dt)):
            st = State(t=k * dt, p=p.copy(), v=v.copy(), q=np.array([1.0, 0, 0, 0]))
            a = pos.compute(st, ref, dt).a_cmd
            v = v + (a + d) * dt
            p = p + v * dt
        out[en] = np.abs(p)
    assert out[False].max() > 0.05                         # observer 없음: 정상 offset d / k_p
    assert out[True].max() < 0.01                          # observer 있음: offset 없음


def test_smc_command_filter_option_smooths_noise_and_is_off_by_default():
    """option position.smc.u_lpf_hz (0 = 꺼짐): SMC feedback 에 거는 1 차 low-pass. 꺼져 있으면 아무것도 바꾸지 않고,
    5 Hz 면 속도 noise 아래 명령의 tick 간 변화가 훨씬 작은지 확인한다."""
    from common.types import Ref, State
    from controllers.base import make_controllers
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 0.05, (300, 3))
    out = {}
    for fc in (None, 0.0, 5.0):
        sets = [] if fc is None else [f"position.smc.u_lpf_hz={fc}"]
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"), sets)
        cfg["controller"] = "smc"
        pos, _ = make_controllers(cfg, vehicle_params(cfg["vehicle"]))
        ref = Ref(t=0.0, p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
        q = np.array([1.0, 0, 0, 0])
        pos.reset(State(t=0.0, p=np.zeros(3), v=np.zeros(3), q=q), ref)
        a = [pos.compute(State(t=0.02 * k, p=np.zeros(3), v=noise[k], q=q), ref, 0.02).a_cmd for k in range(300)]
        out[fc] = np.array(a)
    assert np.allclose(out[None], out[0.0])                                     # 기본 = 꺼짐 = 결과가 같다
    rough = {fc: np.sqrt(np.mean(np.diff(out[fc], axis=0) ** 2)) for fc in (0.0, 5.0)}
    assert rough[5.0] < 0.6 * rough[0.0], rough
