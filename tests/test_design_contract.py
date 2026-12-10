"""controllers/design.py 의 설계 계약을 확인한다. design.py 가 필요한 시험은 NotImplementedError 를 내는 동안 skip 하고,
구현되면 자동으로 돈다. oracle / checker 시험은 항상 돈다."""
import math

import numpy as np
import pytest

from common.params import load_profile, validate_rates, vehicle_params
from controllers import design
from controllers.models import (NoSaddlePoint, are_residual, attitude_double_integrator, c2d_zoh, double_integrator,
                                game_residual, load_gains, oracle_att_lqr, oracle_game_double_integrator, save_gains)
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))
VEH = vehicle_params(CFG["vehicle"])


def call_or_skip(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


# ------------------------------------------------------------------ oracle · checker 자체 검사 (항상 실행)
def test_oracle_game_satisfies_game_are():
    A, B = double_integrator(3)
    for gamma in (1.5, 2.0, 5.0, math.inf):
        o = oracle_game_double_integrator(1.0, 1.0, 1.0, gamma)
        if math.isinf(gamma):
            assert are_residual(A, B, np.eye(6), np.eye(3), o["P"], False) < 1e-12
        else:
            assert game_residual(A, B, B, np.eye(6), np.eye(3), np.eye(3), gamma, o["P"], False) < 1e-12
        assert np.all(np.linalg.eigvals(A - B @ o["K"]).real < 0)
    with pytest.raises(NoSaddlePoint):
        oracle_game_double_integrator(1.0, 1.0, 1.0, 0.99)


def test_oracle_att_lqr_satisfies_are():
    J = VEH.inertia[0]
    o = oracle_att_lqr(400.0, 40.0, 3257.9, J)
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0 / J]])
    assert are_residual(A, B, np.diag([400.0, 40.0]), np.array([[3257.9]]), o["P"], False) < 1e-12
    wn = math.sqrt(o["K"][0, 0] / J)
    assert 3.0 < wn < 5.0                       # reference 시작값이면 roll omega_n 약 4 rad/s


@pytest.mark.parametrize("hz", [50, 100])
def test_c2d_zoh_double_integrator_exact(hz):
    h = 1.0 / hz
    A, B = double_integrator(3)
    Ad, Bd = c2d_zoh(A, B, h)
    I = np.eye(3)
    assert np.allclose(Ad, np.block([[I, h * I], [0 * I, I]]), atol=1e-14)
    assert np.allclose(Bd, np.vstack([h * h / 2 * I, h * I]), atol=1e-14)
    Ai, Bi = double_integrator(3, integral=True)
    assert Ai.shape == (9, 9) and Bi.shape == (9, 3)
    Aa, Ba = attitude_double_integrator(VEH.inertia)
    assert np.allclose(Ba[3:], np.diag(1 / VEH.inertia))


def test_gains_file_dt_guard(tmp_path):
    p = str(tmp_path / "g.npz")
    save_gains(p, {"dt": 0.02, "kind": "lqr"}, K=np.ones((3, 6)))
    g = load_gains(p, dt_expected=0.02)
    assert g["K"].shape == (3, 6) and g["meta"]["dt"] == 0.02
    with pytest.raises(ValueError):
        load_gains(p, dt_expected=0.01)                 # 100 Hz loop 에 50 Hz gain
    assert (tmp_path / "g.yaml").exists()


# ------------------------------------------------------------------ controllers/design.py 설계 (구현 전에는 skip)
def test_lqr_continuous_matches_oracle():
    A, B = double_integrator(3)
    r = call_or_skip(design.lqr, A, B, np.eye(6), np.eye(3), False)
    o = oracle_game_double_integrator(1.0, 1.0, 1.0, math.inf)
    assert are_residual(A, B, np.eye(6), np.eye(3), r.P, False) < 1e-9
    assert np.allclose(r.P, r.P.T) and np.all(np.linalg.eigvalsh(r.P) > 0)
    assert np.allclose(r.K, o["K"], atol=1e-6)
    assert np.all(np.linalg.eigvals(A - B @ r.K).real < 0)


@pytest.mark.parametrize("hz", [50, 100])
def test_lqr_discrete_stable(hz):
    A, B = c2d_zoh(*double_integrator(3), 1.0 / hz)
    r = call_or_skip(design.lqr, A, B, np.eye(6), np.eye(3), True)
    assert are_residual(A, B, np.eye(6), np.eye(3), r.P, True) < 1e-9
    assert np.all(np.abs(np.linalg.eigvals(A - B @ r.K)) < 1.0)


def test_game_riccati_matches_oracle_and_gamma_star():
    A, B = double_integrator(3)
    g = call_or_skip(design.game_riccati, A, B, B, np.eye(6), np.eye(3), np.eye(3), 2.0, False)
    o = oracle_game_double_integrator(1.0, 1.0, 1.0, 2.0)
    assert game_residual(A, B, B, np.eye(6), np.eye(3), np.eye(3), 2.0, g.P, False) < 1e-9
    assert np.allclose(g.P, o["P"], atol=1e-6) and np.allclose(g.K, o["K"], atol=1e-6)
    with pytest.raises(NoSaddlePoint):
        design.game_riccati(A, B, B, np.eye(6), np.eye(3), np.eye(3), 0.9, False)
    gs = call_or_skip(design.gamma_star, A, B, B, np.eye(6), np.eye(3), np.eye(3), 0.5, 5.0)
    assert gs == pytest.approx(o["gamma_star"], abs=1e-3)
    Ps = [design.game_riccati(A, B, B, np.eye(6), np.eye(3), np.eye(3), gm, False).P for gm in (1.5, 3.0, 30.0)]
    Pl = design.lqr(A, B, np.eye(6), np.eye(3), False).P
    d = [np.linalg.norm(P - Pl) for P in Ps]
    assert d[0] > d[1] > d[2]                     # gamma 가 커지면 P_gamma 가 단조롭게 P_LQR 로 간다


def test_l2_gain_linear_model():
    """position rate 의 이산 오차 모델에서 int(e'Qe + u'Ru)/int(w'Tw) <= gamma^2 (+1 %) 인지 확인한다."""
    gamma = CFG["position"]["hinf"]["gamma"]
    dt = validate_rates(CFG)["dt_pos"]
    Ac, Bc = double_integrator(3)
    A, B = c2d_zoh(Ac, Bc, dt)
    g = call_or_skip(design.game_riccati, A, B, B, np.eye(6), np.eye(3), np.eye(3), gamma, True)
    rng = np.random.default_rng(0)
    n = int(60 / dt)
    t = np.arange(n) * dt
    ws = {"step": np.tile([1.0, 0, 0], (n, 1)), "pulse": np.outer((np.mod(t, 2) < 1).astype(float), [1, 0, 0]),
          "sine": np.column_stack([0.8 * np.sin(2 * np.pi * 0.3 * t), 0.8 * np.sin(2 * np.pi * 0.5 * t), 0 * t]),
          "ou": np.cumsum(rng.normal(0, 0.05, (n, 3)), axis=0) * 0.1}
    for name, w in ws.items():
        e = np.zeros(6)
        num = den = 0.0
        for k in range(n):
            u = -g.K @ e
            num += (e @ e + u @ u) * dt
            den += (w[k] @ w[k]) * dt
            e = A @ e + B @ (u + w[k])
        assert num / den <= gamma ** 2 * 1.01, name
