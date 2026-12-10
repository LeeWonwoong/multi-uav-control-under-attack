"""harness controller (baseline_pd) 로 numpy 폐루프를 두 output frame, 두 position rate 에서 돌린다."""
import numpy as np
import pytest

from common.logging import read_log
from common.params import load_profile
from sim.runner import run
from tests.conftest import profile


def sim(tmp_path, name, sets, duration):
    cfg = load_profile(profile("numpy_default"), sets)
    return run(cfg, out_dir=str(tmp_path / name), duration=duration)


@pytest.mark.parametrize("frame", ["euler", "body"])
@pytest.mark.parametrize("pos_hz", [50, 100])
def test_hover(tmp_path, frame, pos_hz):
    r = sim(tmp_path, f"h_{frame}_{pos_hz}", ["trajectory.pattern=hover", f"attitude.output_frame={frame}",
                                             f"position.rate_hz={pos_hz}"], 10.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"]
    assert m["rms_pos_m"] <= 0.02 and m["peak_tau_n_all"] <= 0.3
    assert m["pos_steps_per_s"] == pytest.approx(pos_hz, rel=0.01)
    assert m["frame"] == frame and m["pos_hz"] == pos_hz
    L = read_log(r.csv_path)                                     # ZOH: raw Theta_d 는 position step 에서만 바뀐다
    raw = np.column_stack([L["thdraw1"], L["thdraw2"]])
    changed = np.any(np.diff(raw, axis=0) != 0, axis=1)
    assert not np.any(changed & (L["pos_step"][1:] == 0))
    with open(r.csv_path) as f:
        assert f"pos_hz={pos_hz}" in f.readline()               # log header 에 실제 rate 가 적힌다


@pytest.mark.parametrize("frame", ["euler", "body"])
def test_circle(tmp_path, frame):
    r = sim(tmp_path, f"c_{frame}", ["trajectory.pattern=circle", f"attitude.output_frame={frame}"], 12.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"]
    # harness PD 는 drag 보상이 없다. 0.7 m/s 에서 body drag 0.35-0.40 N/(m/s) 면 lag 약 0.11 m (계산값)
    assert m["rms_pos_m"] <= 0.25 and m["rms_att_deg"] <= 1.0 and m["peak_tau_n_all"] <= 0.3


@pytest.mark.parametrize("site", ["accel_cmd", "ext_force"])
def test_attack_sites_run(tmp_path, site):
    r = sim(tmp_path, f"a_{site}", ["trajectory.pattern=hover", "attack.enabled=true", "attack.profile=step",
                                    f"attack.site={site}", "attack.window.t0=1.0", "attack.window.t1=4.0"], 6.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"]
    assert m["peak_w"] == pytest.approx(1.5)                     # gain 1.5 x step 1.0 m/s^2
    assert 0.3 < m["max_pos_err_m"] < 2.0                        # 공격이 실제로 기체를 움직인다


@pytest.mark.parametrize("wiring", ["A", "D"])
def test_other_wirings(tmp_path, wiring):
    r = sim(tmp_path, f"w_{wiring}", ["trajectory.pattern=hover", f"wiring={wiring}"], 5.0)
    assert not r.metrics["diverged"] and r.metrics["rms_pos_m"] <= 0.05


def test_ladder_att_then_C(tmp_path):
    r = sim(tmp_path, "ladder", ["trajectory.pattern=hover", "sim.ladder=true", "node.procedure.tq_start_time=2.0"], 5.0)
    L = read_log(r.csv_path)
    modes = list(L["ctrl_mode"])
    assert modes[0] == "att" and modes[-1] == "C"
    assert r.metrics["rms_pos_m"] <= 0.02


def test_real_profile_hover(tmp_path):
    cfg = load_profile(profile("numpy_real"), ["trajectory.pattern=hover"])
    r = run(cfg, out_dir=str(tmp_path / "real"), duration=8.0)
    m = r.metrics
    # coupling K (pitch 0.159 N m) + 23 ms lag + gyro noise. trim 적분기는 몇 s 안에 수렴한다 (0.09 m 계산값)
    assert not m["diverged"] and not m["nan_found"] and m["rms_pos_m"] <= 0.15 and m["rms_att_deg"] <= 1.0
