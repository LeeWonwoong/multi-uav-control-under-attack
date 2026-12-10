import numpy as np
import pytest

from common.params import load_profile, plant_vehicle_params, vehicle_params
from guidance.actuation import make_normalizer
from plant.quad import ActuatorInput, QuadPlant
from plant.rotor import PegasusRotorModel
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))
VP = plant_vehicle_params(CFG)
VEH = vehicle_params(CFG["vehicle"])


def hover_cmd(veh=VEH):
    n = make_normalizer(veh)
    tau_n, thr_n, _ = n.normalize(np.zeros(3), veh.hover_thrust)
    return ActuatorInput(kind="tq", tau_n=tau_n, thr_n=thr_n)


def test_hover_equilibrium_zero_torque():
    p = QuadPlant(VP, CFG["sim"])
    p.reset([0, 0, -5], 0.4)
    cmd = hover_cmd()
    for _ in range(300):
        p.step(0.001, cmd)
    a, omd = p.accel()
    assert np.linalg.norm(a) < 0.05
    assert np.linalg.norm(omd) < 0.05
    assert np.linalg.norm(p.om) < 1e-3


def test_torque_step_gives_tau_over_I_after_lag():
    p = QuadPlant(VP, CFG["sim"])
    p.reset([0, 0, -5], 0.0)
    n = make_normalizer(VEH)
    tau = np.array([0.02, 0.0, 0.0])
    tau_n, thr_n, _ = n.normalize(tau, VEH.hover_thrust)
    cmd = ActuatorInput(kind="tq", tau_n=tau_n, thr_n=thr_n)
    for _ in range(100):                                 # 0.1 s >> 14 ms lag, attitude 는 아직 약 0
        p.step(0.001, cmd)
    _, omd = p.accel()
    assert omd[0] == pytest.approx(tau[0] / VP.plant["inertia_total"][0], rel=0.03)
    assert abs(omd[1]) < 0.1 * abs(omd[0])


def test_motor_lag_time_constant():
    rot = PegasusRotorModel(VP.plant)
    rot.reset_to_forces(np.full(4, 2.0))
    w0 = rot.w.copy()
    u1 = 0.6
    target = rot.w_cmd(np.full(4, u1))
    dt, t = 0.0005, 0.0
    while True:
        rot.step(np.full(4, u1), dt)
        t += dt
        if (rot.w[0] - w0[0]) / (target[0] - w0[0]) >= 1 - np.exp(-1):
            break
    assert t == pytest.approx(VP.plant["motor_tau"], rel=0.06)


def test_drag_opposes_velocity():
    p = QuadPlant(VP, CFG["sim"])
    p.reset([0, 0, -5], 0.0)
    p.v = np.array([2.0, -1.0, 0.0])
    a, _ = p.accel()
    a0 = QuadPlant(VP, CFG["sim"])
    a0.reset([0, 0, -5], 0.0)
    a_still, _ = a0.accel()
    da = a - a_still
    assert da[0] < 0 and da[1] > 0
    assert da[0] == pytest.approx(-VP.plant["drag_body"][0] * 2.0 / VP.mass, rel=1e-6)


def test_ext_force_input():
    p = QuadPlant(VP, CFG["sim"])
    p.reset([0, 0, -5], 0.0)
    cmd = hover_cmd()
    for _ in range(100):
        p.step(0.001, cmd, np.array([1.0, 0.0, 0.0]))
    assert p.v[0] == pytest.approx(0.1, rel=0.02)


def test_linear_real_plant_hover_with_coupling():
    cfg = load_profile(profile("numpy_real"))
    vp = plant_vehicle_params(cfg)
    p = QuadPlant(vp, cfg["sim"])
    p.reset([0, 0, -2.5], 0.0)
    a, omd = p.accel()
    assert np.linalg.norm(a) < 1e-9 and np.linalg.norm(omd) < 1e-9       # reset 이 coupling trim 을 푼다
    T = p.f.sum()
    assert T == pytest.approx(vp.mass * vp.plant["g"])


def test_sensor_hold_and_delay():
    cfg = load_profile(profile("numpy_default"), ["plant_vehicle.sensor.att_rate_hz=20", "plant_vehicle.sensor.delay_s=0.02"])
    vp = plant_vehicle_params(cfg)
    p = QuadPlant(vp, cfg["sim"])
    p.reset([0, 0, -5], 0.0)
    cmd = ActuatorInput(kind="tq", tau_n=np.array([0.05, 0, 0]), thr_n=0.335)
    stamps = []
    for k in range(200):
        if k % 10 == 0:
            stamps.append(p.measure(k * 0.001).t_att_us)
        p.step(0.001, cmd)
    assert len(set(stamps)) == 4                     # 0.2 s 동안 100 Hz 로 읽으면 20 Hz 값이 유지된다
