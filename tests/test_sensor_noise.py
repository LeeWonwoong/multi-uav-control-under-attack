"""sensor noise profile (config/sensor_noise.yaml): EKF2 출력 수준의 numpy plant noise (white + Gauss-Markov) 와
SITL 용 Pegasus raw-sensor module 을 확인한다 (로컬 Pegasus v4.5.1 sensor class 가 있으면 그것과 대조)."""
import json
import math
import os
import sys
import types

import numpy as np
import pytest

import main as entry
from common.params import load_profile, plant_vehicle_params, sensor_noise_profile
from plant.quad import QuadPlant
from ros2_pegasus_isaac.pegasus_sensors import GaussMarkov, GpsNoise, add_gps_error
from tests.conftest import profile

PEG = os.path.expanduser("~/PegasusSimulator/extensions/pegasus.simulator")


# ------------------------------------------------------------------ profiles
def test_profiles_load_and_scale():
    for name in ("off", "pegasus", "real"):
        assert "gyro_sigma" in sensor_noise_profile(name, "numpy")
        assert sensor_noise_profile(name, "sitl")
    off = sensor_noise_profile("off", "numpy")
    assert not any(np.any(v) for k, v in off.items() if k.endswith("_sigma"))
    r1, r2 = sensor_noise_profile("real", "numpy"), sensor_noise_profile("real", "numpy", scale=2.0)
    assert np.allclose(r2["pos_gm_sigma"], 2.0 * np.asarray(r1["pos_gm_sigma"]))
    assert np.allclose(r2["gyro_sigma"], 2.0 * np.asarray(r1["gyro_sigma"]))
    assert r2["pos_gm_tau"] == r1["pos_gm_tau"] and r2["delay_s"] == r1["delay_s"]       # 시정수는 scale 하지 않는다
    s1, s0 = sensor_noise_profile("real", "sitl"), sensor_noise_profile("real", "sitl", scale=0.0)
    assert s0["gps"]["rate_hz"] == s1["gps"]["rate_hz"] == 8.0
    assert not np.any(s0["imu"]["gyro_density"]) and s0["baro"]["noise_pa"] == 0.0 and not np.any(s0["gps"]["drift_sigma"])
    with pytest.raises(ValueError):
        sensor_noise_profile("loud", "numpy")
    with pytest.raises(ValueError):
        sensor_noise_profile("real", "numpy", scale=-1.0)


# ------------------------------------------------------------------ numpy plant
def _plant(sens, seed=3):
    cfg = load_profile(profile("numpy_default"))
    cfg["plant_vehicle"]["sensor"].update(sens)
    pl = QuadPlant(plant_vehicle_params(cfg), cfg["sim"], seed)
    pl.reset(np.zeros(3), 0.0)
    return pl


def test_plant_gauss_markov_statistics():
    pl = _plant({"pos_gm_sigma": [0.1, 0.1, 0.05], "pos_gm_tau": [3.0, 3.0, 2.0]})
    dt = pl.pos_period
    n = np.array([pl._gm("pos", dt) for _ in range(200_000)])          # 2000 s
    assert np.allclose(n.std(axis=0), [0.1, 0.1, 0.05], rtol=0.12)
    lag = int(round(3.0 / dt))
    assert abs(np.corrcoef(n[:-lag, 0], n[lag:, 0])[0, 1] - math.exp(-1.0)) < 0.08


def test_plant_gm_uses_its_own_random_stream():
    white = {"vel_sigma": [0.02, 0.02, 0.007]}
    a = _plant(white)
    b = _plant({**white, "vel_gm_sigma": [0.05, 0.05, 0.04], "vel_gm_tau": [1.5, 1.5, 0.3]})
    for k in range(60):
        va, vb = a.measure(0.01 * k).v, b.measure(0.01 * k).v
        assert np.allclose(vb - va, b._gm_n["vel"], atol=1e-15)        # 같은 white draw 위에 GM 을 더한다
    with pytest.raises(ValueError):
        _plant({"pos_gm_sigma": [0.1, 0.1, 0.1], "pos_gm_tau": [0.0, 1.0, 1.0]})


def test_cli_sensor_noise(tmp_path):
    base = ["--mode", "numpy", "--profile", profile("numpy_default"), "--traj", "hover", "--duration", "4"]
    assert entry.main(base + ["--sensor-noise", "off", "--out", str(tmp_path / "off")]) == 0
    m = json.load(open(tmp_path / "off" / "metrics.json"))
    assert m["sensor_noise"] == "offx1" and abs(m["rms_pos_m"] - m["rms_pos_truth_m"]) < 1e-12   # noise 없음: 측정값 = 참값
    assert entry.main(base + ["--sensor-noise", "real", "--sensor-noise-scale", "2", "--out", str(tmp_path / "r")]) == 0
    m = json.load(open(tmp_path / "r" / "metrics.json"))
    assert m["sensor_noise"] == "realx2" and not m["diverged"] and m["rms_pos_m"] != m["rms_pos_truth_m"]
    with open(tmp_path / "r" / "run.csv") as f:
        assert "sensor_noise=realx2" in f.readline()
    assert entry.main(base + ["--sensor-noise", "real", "--set", "plant_vehicle.sensor.delay_s=0.02",
                              "--out", str(tmp_path / "s")]) == 0          # 명시한 --set 이 profile 보다 우선한다
    import yaml
    sens = yaml.safe_load(open(tmp_path / "s" / "config_resolved.yaml"))["plant_vehicle"]["sensor"]
    assert sens["delay_s"] == 0.02 and sens["gyro_sigma"] == pytest.approx([0.0175, 0.0175, 0.0085])  # 'real' = x0.5
    assert json.load(open(tmp_path / "s" / "metrics.json"))["sensor_noise"] == "realx0.5"
    cfg = load_profile(profile("sitl_C"), ["sim.sensor_noise=real"])
    assert "numpy-only" in entry.refuse_reason(cfg, "sitl")


# ------------------------------------------------------------------ SITL noise math (pure numpy)
def test_gps_noise_statistics():
    rng = np.random.default_rng(7)
    p = sensor_noise_profile("real", "sitl")["gps"]
    gm = GaussMarkov(p["pos_gm_sigma"], p["pos_gm_tau"], rng)
    dt = 1.0 / p["rate_hz"]
    n = np.array([gm.step(dt) for _ in range(100_000)])                  # 12500 s
    assert np.allclose(n.std(axis=0), p["pos_gm_sigma"], rtol=0.1)
    g = GpsNoise({**p, "drift_sigma": [0.0, 0.0, 0.0], "vel_gm_sigma": [0.0, 0.0, 0.0]}, rng)
    dv = np.array([g.step(dt)[1] for _ in range(20_000)])
    assert np.allclose(dv.std(axis=0), p["vel_white_sigma"], rtol=0.05)
    g = GpsNoise({**p, "drift_sigma": [0.0, 0.0, 0.0], "vel_white_sigma": [0.0, 0.0, 0.0]}, rng)   # 느린 속도 성분
    dv = np.array([g.step(dt)[1] for _ in range(100_000)])
    assert np.allclose(dv.std(axis=0), p["vel_gm_sigma"], rtol=0.1)
    lag = int(round(0.1 * p["rate_hz"])) or 1                            # white noise 와 달리 약 tau 동안 상관된다
    assert np.corrcoef(dv[:-lag, 0], dv[lag:, 0])[0, 1] > 0.6
    o = add_gps_error({"latitude": 37.0, "longitude": 127.0, "altitude": 50.0, "velocity_north": 1.0,
                       "velocity_east": 0.0, "velocity_down": 0.0, "speed": 1.0}, [1.0, 2.0, -3.0], [0.1, 0.2, 0.3])
    assert math.isclose(math.radians(o["latitude"] - 37.0) * 6378137.0, 1.0, rel_tol=1e-9)
    assert math.isclose(math.radians(o["longitude"] - 127.0) * 6378137.0 * math.cos(math.radians(37.0)), 2.0, rel_tol=1e-9)
    assert o["altitude"] == 53.0 and math.isclose(o["speed"], math.hypot(1.1, 0.2))


# ------------------------------------------------------------------ Pegasus subclass (로컬 Pegasus v4.5.1)
@pytest.fixture
def pegasus(monkeypatch):
    if not os.path.isdir(os.path.join(PEG, "pegasus")):
        pytest.skip("PegasusSimulator not installed on this machine")
    pytest.importorskip("scipy")
    before = set(sys.modules)
    for name, sub in (("pegasus", "pegasus"), ("pegasus.simulator", "pegasus/simulator"),
                      ("pegasus.simulator.logic", "pegasus/simulator/logic")):
        m = types.ModuleType(name)                     # omni 에 의존하는 package __init__ 을 건너뛴다
        m.__path__ = [os.path.join(PEG, sub)]
        monkeypatch.setitem(sys.modules, name, m)
    from pegasus.simulator.logic.state import State
    yield State
    for k in set(sys.modules) - before:
        if k.startswith("pegasus"):
            sys.modules.pop(k, None)


def _fly(sensors, State, seconds, dt=0.004):
    s = State()
    s.position = np.array([1.0, 2.0, 5.0])
    s.linear_velocity = np.array([0.3, -0.2, 0.1])
    out = {type(x).__name__: [] for x in sensors}
    for _ in range(int(round(seconds / dt))):
        for x in sensors:
            o = x.update(s, dt)
            if o is not None:
                out[type(x).__name__].append(o)
    return s, out


def test_pegasus_off_is_clean_and_pegasus_is_stock(pegasus):
    from ros2_pegasus_isaac.pegasus_sensors import make_sensors
    stock = make_sensors("pegasus")
    assert [type(x).__name__ for x in stock] == ["Barometer", "IMU", "Magnetometer", "GPS"]
    s, out = _fly(make_sensors("off", seed=1), pegasus, 2.0)
    for o in out["NoisyGPS"][1:]:
        assert abs(o["latitude"] - math.degrees(o["latitude_gt"])) < 1e-12
        assert abs(o["longitude"] - math.degrees(o["longitude_gt"])) < 1e-12
        assert o["velocity_north"] == s.linear_velocity[1] and o["velocity_east"] == s.linear_velocity[0]
    z0 = out["NoisyBarometer"][0]["pressure_altitude"]
    assert all(o["pressure_altitude"] == z0 for o in out["NoisyBarometer"])
    w = np.array([o["angular_velocity"] for o in out["NoisyIMU"]])
    assert np.all(w == 0.0)


def test_pegasus_real_levels(pegasus):
    from ros2_pegasus_isaac.pegasus_sensors import make_sensors
    p = sensor_noise_profile("real", "sitl")
    s, out = _fly(make_sensors("real", scale=1.0, seed=2), pegasus, 60.0)          # 측정 수준
    gps = out["NoisyGPS"]
    assert len(gps) == pytest.approx(60.0 * p["gps"]["rate_hz"], rel=0.03)              # 250 Hz 가 아니라 8 Hz
    dv = np.array([[o["velocity_north"] - s.linear_velocity[1], o["velocity_east"] - s.linear_velocity[0],
                    o["velocity_down"] + s.linear_velocity[2]] for o in gps])
    expect = np.hypot(p["gps"]["vel_white_sigma"], p["gps"]["vel_gm_sigma"])           # white + 느린 성분
    assert np.allclose(dv.std(axis=0), expect, rtol=0.35)
    assert gps[-1]["eph"] == p["gps"]["eph"]
    w = np.array([o["angular_velocity"] for o in out["NoisyIMU"]])
    assert np.allclose((w - w.mean(axis=0)).std(axis=0), np.asarray(p["imu"]["gyro_density"]) * math.sqrt(250.0), rtol=0.06)
    za = np.array([o["pressure_altitude"] for o in out["NoisyBarometer"]])
    assert za.std() == pytest.approx(1.0 / (9.81 * 1.225), rel=0.1)                     # 1 Pa 는 약 8 cm


# ------------------------------------------------------------------ 갑자기 발산하지 않는지 (harness)
@pytest.mark.parametrize("gen", ["td", "lin3"])
def test_stress_noise_with_attack_does_not_diverge(tmp_path, gen):
    """harness controller, real sensor noise x3 ('stress' 수준), circle 위 1.5 m/s^2 step 공격에서 발산하지 않고
    roll/pitch 오차가 node 의 15 deg trip (flight/safety att_abort_deg) 보다 훨씬 작은지 확인한다."""
    from common.logging import read_log
    from sim.runner import run
    cfg = load_profile(profile("numpy_default"), ["trajectory.pattern=circle", f"cmd_filter.generator={gen}",
                                                  "attack.enabled=true", "attack.profile=step",
                                                  "attack.window.t0=5", "attack.window.t1=12"])
    cfg["sim"]["sensor_noise"], cfg["sim"]["sensor_noise_scale"] = "real", 3.0
    r = run(cfg, out_dir=str(tmp_path / gen), duration=16.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"]
    L = read_log(r.csv_path)
    tilt = np.degrees(np.hypot(np.asarray(L["eth1"], float), np.asarray(L["eth2"], float)))
    assert tilt.max() < 5.0                                   # trip 은 15 deg


def test_real_defaults_to_half():
    """scale 을 주지 않은 'real' 은 측정 noise 의 절반, 나머지 profile 은 x1 인지 확인한다."""
    from common.params import sensor_noise_default_scale
    assert sensor_noise_default_scale("real") == 0.5
    assert sensor_noise_default_scale("off") == 1.0 and sensor_noise_default_scale("pegasus") == 1.0
