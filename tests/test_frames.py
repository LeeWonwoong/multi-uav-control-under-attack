import numpy as np
import pytest

from common.frames import (T_dot, T_euler, W_of, compute_C, compute_C_exact, compute_J, euler_rate,
                           euler_rates_to_body, euler_to_quat, euler_to_R, quat_to_euler, quat_to_R, R_to_quat, wrap_pi)
from common.types import State
from guidance.actuation import euler_to_body_torque
from ros2_pegasus_isaac.frames_ros import gt_to_state, state_to_gt

I3 = np.array([0.0219, 0.0226, 0.0369])
rng = np.random.default_rng(1)
TILTED = [rng.uniform([-1.0, -1.0, -3.0], [1.0, 1.0, 3.0]) for _ in range(20)]


def test_quat_euler_roundtrip():
    for e in TILTED:
        q = euler_to_quat(e)
        assert abs(np.linalg.norm(q) - 1) < 1e-12
        assert np.allclose(quat_to_euler(q), e, atol=1e-12)
        assert np.allclose(quat_to_R(q), euler_to_R(e), atol=1e-12)
        assert np.allclose(np.abs(R_to_quat(euler_to_R(e)) @ q), 1.0, atol=1e-12)


def test_T_W_inverse_and_hover_identity():
    for e in TILTED:
        assert np.allclose(T_euler(e) @ W_of(e), np.eye(3), atol=1e-12)
    assert np.allclose(W_of(np.zeros(3)), np.eye(3))
    assert np.allclose(W_of(np.array([0.0, 0.0, 1.3])), np.eye(3))        # yaw 만으로는 W 가 바뀌지 않는다


def test_power_equivalence_tilted():
    """tau = W^T u_r (euler_to_body_torque) 이면 tau^T omega = u_r^T dTheta 인지 |theta| < 1.2 에서 확인한다."""
    for e in TILTED:
        dth = rng.uniform(-2, 2, 3)
        u_r = rng.uniform(-0.1, 0.1, 3)
        tau = euler_to_body_torque(u_r, e)
        om = T_euler(e) @ dth
        assert abs(tau @ om - u_r @ dth) < 1e-12
        assert np.allclose(tau, W_of(e).T @ u_r, atol=1e-12)
        if abs(e[1]) > 0.1:
            assert not np.allclose(tau, np.linalg.inv(W_of(e)) @ u_r, atol=1e-6)   # 기울면 W^T != W^-1


def test_J_symmetric_pd_and_TtIT():
    for e in TILTED:
        J = compute_J(e, np.diag(I3))
        T = T_euler(e)
        assert np.allclose(J, J.T) and np.all(np.linalg.eigvalsh(J) > 0)
        assert np.allclose(J, T.T @ np.diag(I3) @ T, atol=1e-15)


def test_T_dot_finite_difference():
    h = 1e-6
    for e in TILTED[:5]:
        d = rng.uniform(-2, 2, 3)
        fd = (T_euler(e + h * d) - T_euler(e - h * d)) / (2 * h)
        assert np.allclose(fd, T_dot(e, d), atol=1e-8)


def _ddth_body(e, dth, u, I):
    T = T_euler(e)
    om = T @ dth
    tau = np.linalg.solve(T.T, u)
    omd = (tau - np.cross(om, I * om)) / I
    return np.linalg.solve(T, omd - T_dot(e, dth) @ dth)


def test_euler_lagrange_exact_C():
    for e in TILTED:
        dth = rng.uniform(-2, 2, 3)
        u = rng.uniform(-0.1, 0.1, 3)
        J = compute_J(e, I3)
        el = np.linalg.solve(J, u - compute_C_exact(e, dth, I3) @ dth)
        assert np.allclose(el, _ddth_body(e, dth, u, I3), atol=1e-9)


@pytest.mark.xfail(strict=True, reason="REPORTED: ported reference compute_C is not consistent with J = T'IT "
                                       "(rows 1-2 of C*Theta_dot differ, row 3 matches). Kept verbatim; use "
                                       "frames.compute_C_exact for the dynamics.")
def test_euler_lagrange_ref_C():
    for e in TILTED:
        dth = rng.uniform(-2, 2, 3)
        u = rng.uniform(-0.1, 0.1, 3)
        el = np.linalg.solve(compute_J(e, I3), u - compute_C(e, dth, I3) @ dth)
        assert np.allclose(el, _ddth_body(e, dth, u, I3), atol=1e-6)


def test_ref_C_third_row_matches():
    """옮겨 온 reference compute_C 가 맞는 부분(C*Theta_dot 의 yaw 행)을 확인한다."""
    for e in TILTED:
        dth = rng.uniform(-2, 2, 3)
        assert abs((compute_C(e, dth, I3) @ dth)[2] - (compute_C_exact(e, dth, I3) @ dth)[2]) < 1e-12


def test_euler_rates_to_body_consistent():
    for e in TILTED[:5]:
        dth, ddth = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        om, omd = euler_rates_to_body(e, dth, ddth)
        assert np.allclose(euler_rate(e, om), dth)
        h = 1e-6
        om2 = T_euler(e + h * dth) @ (dth + h * ddth)
        om1 = T_euler(e - h * dth) @ (dth - h * ddth)
        assert np.allclose((om2 - om1) / (2 * h), omd, atol=1e-7)


def test_wrap_pi():
    assert wrap_pi(np.pi + 0.1) == pytest.approx(-np.pi + 0.1)
    assert wrap_pi(-np.pi) == pytest.approx(np.pi)
    assert np.allclose(wrap_pi(np.array([0.0, 3 * np.pi, -3 * np.pi + 0.2])), [0.0, np.pi, -np.pi + 0.2])


def test_gt_enu_flu_roundtrip():
    for e in TILTED[:8]:
        s = State(t=1.0, p=rng.normal(size=3), v=rng.normal(size=3), euler=e, omega=rng.normal(size=3),
                  q=euler_to_quat(e))
        pos, q_xyzw, vel, om = state_to_gt(s)
        s2 = gt_to_state(pos, q_xyzw, vel, om, 1.0)
        assert np.allclose(s2.p, s.p) and np.allclose(s2.v, s.v) and np.allclose(s2.omega, s.omega)
        assert np.allclose(s2.euler, e, atol=1e-10)


def test_gt_known_case():
    """알려진 경우: ENU east = NED +y, 단위 orientation 에서 ENU/FLU body x = east."""
    s = gt_to_state([1.0, 2.0, 3.0], [0, 0, 0, 1], [0.5, 0.0, 0.0], [0.1, 0.2, 0.3], 0.0)
    assert np.allclose(s.p, [2.0, 1.0, -3.0])
    assert np.allclose(s.v, [0.0, 0.5, 0.0])
    assert np.allclose(s.omega, [0.1, -0.2, -0.3])
    assert s.euler[2] == pytest.approx(np.pi / 2)        # FLU x 가 ENU east 를 향하면 NED yaw +90 deg
