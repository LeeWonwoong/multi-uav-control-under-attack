"""LQI: config block, registry, design contract, 상수 외란 이론, Qi > 0 거부를 확인한다.
design / PositionLQI 가 아직 구현되지 않았으면 해당 시험은 skip 한다."""
import os
import subprocess
import sys

import numpy as np
import pytest

from common.params import load_profile, vehicle_params
from controllers import design
from controllers.base import attitude_controller_name, make_position_controller
from controllers.models import c2d_zoh, double_integrator
from tests.conftest import ROOT, profile

CFG = load_profile(profile("numpy_default"))
VEH = vehicle_params(CFG["vehicle"])


def call_or_skip(fn, *a, **k):
    try:
        return fn(*a, **k)
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")


def test_lqi_config_block():
    c = CFG["position"]["lqi"]
    assert c["integral"] is True and len(c["Qi_diag"]) == 3 and min(c["Qi_diag"]) > 0
    assert "{hz}" in c["gains_file"] and "lqi" in c["gains_file"]


def test_lqi_registered_and_defaults_to_attitude_lqr():
    assert attitude_controller_name({"controller": "lqi"}) == "lqr"
    from controllers.linear_feedback import LinearFeedback
    try:
        c = make_position_controller("lqi", CFG["position"], VEH, 0.02)
    except (NotImplementedError, FileNotFoundError):
        return                                      # __init__ 에서 예외를 내거나 LQI gain 이 아직 설계되지 않았다
    if not isinstance(c, LinearFeedback):
        pytest.skip("PositionLQI is not implemented")
    assert type(c).__name__ == "PositionLQI" and c.K.shape == (3, 9) and c.integral


@pytest.mark.parametrize("hz", (50, 100))
def test_lqi_gains_shape_and_stable(hz):
    out = call_or_skip(design.position_gains, CFG["position"], 1.0 / hz, "lqi")
    K = np.asarray(out["K"])
    assert K.shape == (3, 9)
    for blk in (K[:, 0:3], K[:, 3:6], K[:, 6:9]):   # [K_i | K_p | K_v]: 축마다 gain 하나, 축 사이 결합 없음
        assert np.all(np.diag(blk) > 0) and np.allclose(blk, np.diag(np.diag(blk)))
    assert np.all(np.abs(np.asarray(out["eig_cl"])) < 1.0)
    assert out["meta"]["integral"] is True and out["meta"]["kind"] == "lqi"


def test_lqi_cancels_constant_disturbance_lqr_does_not():
    """design model 과 controller 의 적분기(forward Euler, +-integral_max clamp)로 x 축 상수 w 를 넣어 본다."""
    dt, w = 0.02, 0.5
    k_lqr = np.asarray(call_or_skip(design.position_gains, CFG["position"], dt, "lqr")["K"])[0, [0, 3]]
    k_lqi = np.asarray(call_or_skip(design.position_gains, CFG["position"], dt, "lqi")["K"])[0, [0, 3, 6]]
    Ad, Bd = c2d_zoh(*double_integrator(1, False), dt)
    imax = float(CFG["position"]["lqi"]["integral_max"])
    for k, integ in ((k_lqr, False), (k_lqi, True)):
        x, xi = np.zeros(2), 0.0
        for _ in range(int(60.0 / dt)):
            u = -k @ (np.r_[xi, x] if integ else x)
            if integ:
                xi = float(np.clip(xi + x[0] * dt, -imax, imax))
            x = Ad @ x + Bd[:, 0] * (u + w)
        if integ:
            assert abs(x[0]) < 1e-3                             # e_p -> 0
        else:
            assert x[0] == pytest.approx(w / k[0], rel=1e-3)     # e_p -> w / k_p


def test_design_gains_refuses_zero_qi():
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    r = subprocess.run([sys.executable, "scripts/design_gains.py", "--kind", "lqi",
                        "--set", "position.lqi.Qi_diag=[0.0,0.0,0.0]"],
                       cwd=ROOT, capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 2 and "Qi_diag" in r.stdout, r.stdout + r.stderr


def test_stub_raising_in_init_is_reported_cleanly(tmp_path, monkeypatch, capsys):
    """__init__ 에서 NotImplementedError 를 내는 class 는 traceback 없이 EXIT_NOT_IMPLEMENTED 로 끝나는지 확인한다."""
    import main as entry
    import controllers.position_lqi as lqi_mod
    from controllers.base import PositionController

    class InitStub(PositionController):
        name = "lqi"

        def __init__(self, cfg, veh, dt):
            raise NotImplementedError("PositionLQI (test stub in __init__)")

        def compute(self, st, ref, dt):
            raise NotImplementedError("unused")

    monkeypatch.setattr(lqi_mod, "PositionLQI", InitStub)          # factory 가 호출마다 class 를 이름으로 import 한다
    rc = entry.main(["--mode", "numpy", "--profile", profile("numpy_default"), "--duration", "1", "--controller", "lqi",
                     "--wiring", "att", "--att-controller", "px4", "--out", str(tmp_path / "s")])
    assert rc == entry.EXIT_NOT_IMPLEMENTED
    assert "test stub in __init__" in capsys.readouterr().err


def test_missing_gains_hint_names_the_kind(tmp_path):
    """LQI gain 이 없을 때 거부 메시지가 LQR 기본값이 아닌 LQI 설계 명령(--kind lqi)을 알려 주는지 확인한다."""
    import main as entry
    cfg = load_profile(profile("numpy_default"), [f"position.lqi.gains_file={tmp_path}/none_{{hz}}hz.npz"])
    cfg["controller"], cfg["att_controller"], cfg["wiring"] = "lqi", "px4", "att"
    cfg.setdefault("_meta", {}).setdefault("profile", profile("numpy_default"))
    try:
        why = entry.preflight_controllers(cfg)
    except NotImplementedError:
        pytest.skip("PositionLQI is still the stub (it never loads gains)")
    if why is None:
        pytest.skip("controller did not need a gains file")
    assert "--kind lqi" in why and "FileNotFoundError" in why
