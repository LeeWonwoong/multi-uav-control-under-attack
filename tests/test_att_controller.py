"""attitude controller 선택: PX4 attitude 위의 자체 position loop (wiring att | A, att_controller px4) 와
자체 attitude loop (wiring C/D). harness position controller 만 쓴다."""
import numpy as np
import pytest

import main as entry
from common.logging import read_log
from common.params import load_profile
from controllers.base import Px4Attitude, attitude_controller_name, make_controllers
from sim.runner import run
from tests.conftest import profile


def test_default_follows_position_controller():
    cfg = load_profile(profile("numpy_default"))
    assert cfg["att_controller"] is None and attitude_controller_name(cfg) == "baseline_pd"
    cfg["controller"] = "hinf"
    assert attitude_controller_name(cfg) == "lqr"            # H∞ position loop 는 attitude LQR 을 쓴다
    cfg["att_controller"] = "px4"
    assert attitude_controller_name(cfg) == "px4"


@pytest.mark.parametrize("wiring", ["C", "D"])
def test_px4_attitude_refused_when_our_torque_flies(wiring):
    cfg = load_profile(profile("numpy_default"), [f"wiring={wiring}"])
    cfg["att_controller"] = "px4"
    with pytest.raises(ValueError, match="att_controller px4"):
        make_controllers(cfg)
    assert "att_controller px4" in entry.refuse_reason(cfg, "numpy")


@pytest.mark.parametrize("wiring", ["att", "A"])
def test_position_loop_with_px4_attitude(tmp_path, wiring):
    cfg = load_profile(profile("numpy_default"), ["trajectory.pattern=hover", f"wiring={wiring}"])
    cfg["att_controller"] = "px4"
    pos, att = make_controllers(cfg)
    assert isinstance(att, Px4Attitude)
    r = run(cfg, out_dir=str(tmp_path / wiring), duration=6.0)
    m = r.metrics
    assert not m["diverged"] and not m["nan_found"] and m["rms_pos_m"] <= 0.05
    assert m["att_controller"] == "px4" and m["wiring"] == wiring
    L = read_log(r.csv_path)
    assert set(L["ctrl_mode"]) == {wiring}
    assert np.all(np.asarray(L["ua1"], float) == 0.0)         # 자체 attitude loop 는 꺼져 있다
    assert np.ptp(np.asarray(L["thdraw2"], float)) > 0.0       # position loop 와 inversion 은 계속 명령을 낸다


def test_cli_att_wiring_and_refusals(tmp_path):
    base = ["--mode", "numpy", "--profile", profile("numpy_default"), "--traj", "hover", "--duration", "2"]
    assert entry.main(base + ["--wiring", "att", "--att-controller", "px4", "--out", str(tmp_path / "ok")]) == 0
    assert entry.main(base + ["--wiring", "C", "--att-controller", "px4",
                              "--out", str(tmp_path / "bad")]) == entry.EXIT_REFUSED
    assert entry.main(["--mode", "field", "--profile", profile("field_A"), "--wiring", "att",
                       "--out", str(tmp_path / "f")]) == entry.EXIT_REFUSED
