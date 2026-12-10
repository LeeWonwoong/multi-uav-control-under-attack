import math

import numpy as np
import pytest

from common.params import load_profile, vehicle_params
from guidance.inversion import (accel_to_attitude, attitude_to_accel, build_guidance, clip_acc, inversion_jacobian,
                                _roll_pitch_of_n)
from tests._refsrc import load_ref
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))
VEH = vehicle_params(CFG["vehicle"])
LIM = CFG["position"]["limits"]
TMIN, TMAX = VEH.norm["thr_min"], VEH.norm["thr_max"]


def inv(a, yaw=0.0):
    return accel_to_attitude(np.asarray(a, float), yaw, VEH, LIM["tilt_max_deg"], TMIN, TMAX)


def test_parity_with_reference():
    ref = load_ref(["accel_to_attitude", "VehicleParams"])
    rv = ref["VehicleParams"]("x", VEH.mass, tuple(VEH.inertia), VEH.hover_thrust)
    rng = np.random.default_rng(3)
    for _ in range(200):
        a = rng.uniform(-6, 6, 3)
        yaw = rng.uniform(-3, 3)
        th_r, thr_r = ref["accel_to_attitude"](a, yaw, rv, LIM["tilt_max_deg"], TMIN, TMAX)
        th, thr, F, flags = inv(a, yaw)
        assert np.allclose(th, th_r, atol=1e-15) and thr == pytest.approx(thr_r, abs=1e-15)


def test_hover():
    th, thr, F, flags = inv([0, 0, 0], 0.7)
    assert np.allclose(th, [0, 0, 0.7])
    assert thr == pytest.approx(VEH.hover_thrust)
    assert F == pytest.approx(VEH.mass * VEH.g)
    assert not any(flags.values())


def test_signs():
    th, *_ = inv([1.0, 0, 0], 0.0)          # +north 가속 -> nose down (pitch < 0)
    assert th[1] < 0 and abs(th[0]) < 1e-12
    th, *_ = inv([0, 1.0, 0], 0.0)          # +east, yaw 0 -> roll right (roll > 0)
    assert th[0] > 0 and abs(th[1]) < 1e-12
    th, thr, *_ = inv([0, 0, -1.0], 0.0)     # 위쪽 (NED -z) -> thrust 증가
    assert thr > VEH.hover_thrust


def test_roundtrip_attitude_to_accel():
    rng = np.random.default_rng(4)
    for _ in range(100):
        a = rng.uniform(-3, 3, 3) * np.array([1, 1, 0.5])
        yaw = rng.uniform(-3, 3)
        th, thr, F, flags = inv(a, yaw)
        if any(flags.values()):
            continue
        assert np.allclose(attitude_to_accel(F, th, VEH.mass, VEH.g), a, atol=1e-12)


def test_clip_flags():
    a, clipped = clip_acc(np.array([6.0, 0, 0]), 5.0)
    assert clipped and np.linalg.norm(a) == pytest.approx(5.0)
    th, thr, F, flags = inv([10.0, 10.0, 0], 0.0)     # clip 전 roll 36.3 deg, pitch 45.6 deg
    assert flags["tilt_clip_roll"] and flags["tilt_clip_pitch"]
    assert abs(th[0]) == pytest.approx(math.radians(35)) and abs(th[1]) == pytest.approx(math.radians(35))
    th, thr, F, flags = inv([0, 0, 9.0], 0.0)      # 자유낙하에 가까움 -> thr 가 min 아래
    assert flags["thr_clip"] and thr == pytest.approx(TMIN)
    go = build_guidance(0.0, np.array([10.0, 0, 0]), 0.0, VEH, CFG["position"])
    assert go.flags["acc_clip"] and np.linalg.norm(go.a_lim) == pytest.approx(5.0)
    assert np.allclose(go.a_bar, [10.0, 0, 0])


def test_inversion_jacobian_fd():
    rng = np.random.default_rng(5)
    h = 1e-6
    for _ in range(20):
        n = np.array([0, 0, 9.8]) - rng.uniform(-2, 2, 3)
        psi = rng.uniform(-3, 3)
        dn, dpsi = inversion_jacobian(n, psi)
        fd = np.column_stack([(_roll_pitch_of_n(n + h * e, psi) - _roll_pitch_of_n(n - h * e, psi)) / (2 * h)
                              for e in np.eye(3)])
        assert np.allclose(dn, fd, atol=1e-6)
        assert np.allclose(dpsi, (_roll_pitch_of_n(n, psi + h) - _roll_pitch_of_n(n, psi - h)) / (2 * h), atol=1e-6)
        a = np.array([0, 0, VEH.g]) - n
        th, *_ = accel_to_attitude(a, psi, VEH, 89.0, 0.0, 10.0)
        assert np.allclose(_roll_pitch_of_n(n, psi), th[:2], atol=1e-12)
