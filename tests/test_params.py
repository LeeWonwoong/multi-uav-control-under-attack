import glob
import os

import numpy as np
import pytest

from common.params import (apply_set, effective_cmd_filter, flatten_sources, iter_leaves, load_profile, load_yaml,
                           td_ff_budget, validate_rates, vehicle_params, VEHICLE_META_KEYS)
from tests.conftest import PROFILE_DIR, ROOT, profile

VEHICLES = sorted(glob.glob(os.path.join(ROOT, "config", "vehicle_*.yaml")))
PROFILES = sorted(glob.glob(os.path.join(PROFILE_DIR, "*.yaml")))


def test_three_vehicle_files():
    names = {os.path.basename(p) for p in VEHICLES}
    assert names == {"vehicle_isaac5_q250.yaml", "vehicle_isaac45_local.yaml", "vehicle_real_q250.yaml",
                     "vehicle_pegasus_iris.yaml"}       # 4 대 SITL 이 쓰는 기본 Pegasus Iris


@pytest.mark.parametrize("path", VEHICLES, ids=os.path.basename)
def test_every_vehicle_leaf_has_src(path):
    raw = load_yaml(path)
    missing = []
    for key, node in iter_leaves(raw):
        if key in VEHICLE_META_KEYS:
            continue
        if not (isinstance(node, dict) and node.get("src")):
            missing.append(key)
    assert not missing, f"leaves without src in {os.path.basename(path)}: {missing}"
    vals, src = flatten_sources(raw)
    veh = vehicle_params(vals, src)
    assert veh.mass > 0 and veh.inertia.shape == (3,) and 0 < veh.hover_thrust < 1


@pytest.mark.parametrize("path", PROFILES, ids=os.path.basename)
def test_profiles_compose(path):
    cfg = load_profile(path)
    for k in ("vehicle", "position", "attitude", "cmd_filter", "attack", "trajectory", "node", "sim"):
        assert k in cfg, k
    assert cfg["target"] in ("isaac5_q250", "isaac45_local", "real_q250")
    assert cfg["wiring"] in ("px4", "A", "C", "D")
    r = validate_rates(cfg)
    assert r["att_hz"] == 100 and r["pos_hz"] in (50, 100)


def test_set_override_and_profile_override():
    cfg = load_profile(profile("sitl_C"), ["position.lqr.R_diag=[2.0, 2.0, 2.0]", "vehicle.mass=1.5"])
    assert cfg["position"]["lqr"]["R_diag"] == [2.0, 2.0, 2.0]
    assert cfg["vehicle"]["mass"] == 1.5
    assert cfg["node"]["pilot_surrogate"]["enable"] is True          # profile 의 'overrides' block
    d = {}
    apply_set(d, "a.b.c=3")
    assert d == {"a": {"b": {"c": 3}}}


@pytest.mark.parametrize("hz", [50, 100])
def test_pos_rate_valid(hz):
    cfg = load_profile(profile("numpy_default"), [f"position.rate_hz={hz}"])
    r = validate_rates(cfg)
    assert r["pos_hz"] == hz and r["hold_ticks"] == 100 // hz
    assert abs(r["dt_pos"] - 1.0 / hz) < 1e-15


@pytest.mark.parametrize("bad", [30, 40, 75, 200, 0, 50.5, "fast"])
def test_pos_rate_invalid_rejected(bad):
    with pytest.raises(ValueError):
        load_profile(profile("numpy_default"), [f"position.rate_hz={bad}"])


def test_pos_rate_must_divide_attitude():
    with pytest.raises(ValueError):
        load_profile(profile("numpy_default"), ["position.allowed_rates_hz=[30]", "position.rate_hz=30"])


@pytest.mark.parametrize("hz,hold", [(50, "foh"), (100, "zoh")])
def test_cmd_filter_rate_preset(hz, hold):
    cfg = load_profile(profile("numpy_default"), [f"position.rate_hz={hz}"])
    cf = effective_cmd_filter(cfg)
    assert cf["input_hold"] == hold and cf["_pos_hz"] == hz
    assert set(cf["_from_preset"]) == {"input_hold", "td.h0"}
    # preset 은 rate 에 따라 바뀌는 key 만 담는다. 없으면 input_hold / h0 를 정하는 곳이 없어 명확한 에러가 난다
    cfg2 = load_profile(profile("numpy_default"), [f"position.rate_hz={hz}", "cmd_filter.use_rate_preset=false"])
    with pytest.raises(ValueError, match="input_hold"):
        effective_cmd_filter(cfg2)
    cfg3 = load_profile(profile("numpy_default"), [f"position.rate_hz={hz}", "cmd_filter.use_rate_preset=false",
                                                   "cmd_filter.input_hold=zoh", "cmd_filter.td.h0=[0.04,0.04,0.04]"])
    cf3 = effective_cmd_filter(cfg3)
    assert cf3["input_hold"] == "zoh" and cf3["td"]["h0"] == [0.04, 0.04, 0.04] and cf3["_from_preset"] == []


@pytest.mark.parametrize("hz", [50, 100])
def test_user_override_beats_rate_preset(hz):
    """top-level 값(YAML 또는 --set)이 두 rate 모두에서 preset 보다 우선하는지 확인한다."""
    cfg = load_profile(profile("numpy_default"), [f"position.rate_hz={hz}", "cmd_filter.td.h0=[0.05,0.05,0.05]",
                                                  "cmd_filter.input_hold=zoh"])
    cf = effective_cmd_filter(cfg)
    assert cf["td"]["h0"] == [0.05, 0.05, 0.05] and cf["input_hold"] == "zoh"
    assert cf["_from_preset"] == []
    assert cf["td"]["r"] == cfg["cmd_filter"]["td"]["r"]            # 건드리지 않은 key 는 그대로
    only_h0 = effective_cmd_filter(load_profile(profile("numpy_default"), [f"position.rate_hz={hz}",
                                                                          "cmd_filter.td.h0=[0.05,0.05,0.05]"]))
    assert only_h0["td"]["h0"] == [0.05, 0.05, 0.05] and only_h0["_from_preset"] == ["input_hold"]


@pytest.mark.parametrize("path", PROFILES, ids=os.path.basename)
@pytest.mark.parametrize("hz", [50, 100])
def test_td_feedforward_budget_every_profile(path, hz):
    """모든 profile 에서 J(0) r <= ff_budget_frac * tau_body_max (chain 이 실제로 거는 clip) 인지 확인한다."""
    cfg = load_profile(path, [f"position.rate_hz={hz}"])
    for gen in ("td", "cf"):
        b = td_ff_budget(load_profile(path, [f"position.rate_hz={hz}", f"cmd_filter.generator={gen}"]))
        assert b["ok"], (os.path.basename(path), gen, b)
        J = np.asarray(cfg["vehicle"]["inertia"], float)
        lim = np.asarray(b["acc_limit"], float)
        assert np.all(J * lim <= b["frac"] * np.asarray(cfg["attitude"]["limits"]["tau_body_max"], float) + 1e-12)
    bad = td_ff_budget(load_profile(path, [f"position.rate_hz={hz}", "cmd_filter.td.r=[40.0,30.0,8.0]"]))
    assert not bad["ok"]                                             # 큰 r (40, 30, 8) 은 budget 규칙을 어긴다
