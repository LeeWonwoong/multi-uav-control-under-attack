import copy
import warnings

import numpy as np
import pytest

from attack import AttackInjector, OUProfile, Window, make_profile
from common.params import load_profile, vehicle_params
from controllers.base import PositionController, make_controllers
from flight.pipeline import ControlPipeline
from plant.quad import QuadPlant
from common.params import plant_vehicle_params
from reference import make_trajectory
from tests._refsrc import load_ref
from tests.conftest import profile

CFG = load_profile(profile("numpy_default"))


def acfg(**ov):
    c = copy.deepcopy(CFG["attack"])
    c.update(ov)
    return c


def test_window_ramp():
    w = Window(2.0, 6.0, 0.5, 1.5)
    assert w.factor(1.9) == (0.0, False)
    g, on = w.factor(2.25)
    assert on and g == pytest.approx(0.75)
    assert w.factor(4.0)[0] == pytest.approx(1.5)
    assert w.factor(5.9)[0] == pytest.approx(0.3)
    assert w.factor(6.1) == (0.0, False)


def test_sine_parity_with_reference():
    ref = load_ref(["FDIAttack"])
    c = acfg(enabled=True, profile="sine")
    ra = ref["FDIAttack"](True, "sine", c["window"]["t0"], c["window"]["t1"], c["window"]["ramp"], c["gain"],
                          tuple(c["sine"]["amp"]), tuple(tuple(f) for f in c["sine"]["freq"]), c["opt"]["scale"])
    inj = AttackInjector(c)
    for t in np.linspace(0, 60, 601):
        a = ra.step(t, np.zeros(3))
        b, on = inj.w_at(t)
        assert np.allclose(a, b, atol=1e-14) and on == bool(ra.on)


def test_opt_disabled_without_controller_wstar():
    inj = AttackInjector(acfg(enabled=True, profile="opt", window={"t0": 0.0, "t1": 10.0, "ramp": 0.0}))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert np.allclose(inj.w_at(1.0, None, None)[0], 0.0)
        assert np.allclose(inj.w_at(2.0, None, None)[0], 0.0)
        assert len([x for x in w if issubclass(x.category, RuntimeWarning)]) == 1
    w_opt = np.array([0.3, -0.2, 0.1])
    assert np.allclose(inj.w_at(1.0, None, w_opt)[0], CFG["attack"]["gain"] * w_opt)


@pytest.mark.parametrize("name", ["step", "pulse", "burst", "ramp", "ou", "sine", "sinusoid"])
def test_profiles_basic(name):
    p = make_profile(acfg(profile=name), seed=3)
    ws = np.array([p.sample(t) for t in np.arange(0, 5, 0.02)])
    assert ws.shape == (250, 3) and np.isfinite(ws).all()


def test_pulse_ramp_ou_shapes():
    pu = make_profile(acfg(profile="pulse"))
    assert np.allclose(pu.sample(0.1), [1, 0, 0]) and np.allclose(pu.sample(1.5), 0)
    ra = make_profile(acfg(profile="ramp"))
    assert np.allclose(ra.sample(2.0), [0.4, 0, 0]) and np.allclose(ra.sample(20.0), [1.0, 0, 0])
    a = OUProfile(CFG["attack"]["ou"], seed=5)
    b = OUProfile(CFG["attack"]["ou"], seed=5)
    xa = [a.sample(t) for t in np.arange(0, 3, 0.02)]
    xb = [b.sample(t) for t in np.arange(0, 3, 0.02)]
    assert np.allclose(xa, xb)                                  # seed 가 같으면 결과가 같다
    assert np.allclose(np.array(xa)[:, 2], 0.0)                 # sigma_z = 0


def test_w_max_clip_and_disabled():
    inj = AttackInjector(acfg(enabled=True, profile="step", step={"w": [10.0, 0, 0]},
                              window={"t0": 0.0, "t1": 10.0, "ramp": 0.0}))
    w, on = inj.w_at(1.0)
    assert on and np.linalg.norm(w) == pytest.approx(CFG["attack"]["w_max"])
    off = AttackInjector(acfg(enabled=False, profile="step"))
    assert np.allclose(off.w_at(30.0)[0], 0.0)


def test_sites_accel_cmd_vs_ext_force():
    c = acfg(enabled=True, profile="step", window={"t0": 0.0, "t1": 10.0, "ramp": 0.0})
    a_cmd = np.array([0.1, 0.2, 0.3])
    inj = AttackInjector(c)
    a_bar, s = inj.apply(1.0, a_cmd)
    assert np.allclose(a_bar, a_cmd + c["gain"] * np.array(c["step"]["w"]))
    assert np.allclose(a_cmd, [0.1, 0.2, 0.3])                  # 입력은 바뀌지 않는다
    assert np.allclose(inj.ext_accel(1.0), 0.0)                 # accel_cmd site 는 plant 를 밀지 않는다
    c2 = dict(c, site="ext_force")
    inj2 = AttackInjector(c2)
    a_bar2, s2 = inj2.apply(1.0, a_cmd)
    assert np.allclose(a_bar2, a_cmd) and s2.site == "ext_force"
    assert np.allclose(inj2.ext_accel(1.0), c["gain"] * np.array(c["step"]["w"]))
    with pytest.raises(ValueError):
        AttackInjector(dict(c, site="torque"))


class Recorder(PositionController):
    """controller 를 감싸 받은 입력을 그대로 기록한다."""

    def __init__(self, inner):
        super().__init__(inner.cfg, inner.veh, inner.dt)
        self.inner = inner
        self.calls = []

    def compute(self, st, ref, dt):
        out = self.inner.compute(st, ref, dt)
        self.calls.append((st, ref, dt, out.a_cmd.copy()))
        return out


def test_controller_never_sees_w():
    """pipeline 에서 compute() 는 (State, Ref, dt) 만 받고, a_bar - a_cmd == w 이며 창 안에서 w 가 0 이 아닌지 확인한다."""
    cfg = copy.deepcopy(CFG)
    cfg["attack"].update(enabled=True, profile="step", window={"t0": 0.05, "t1": 1.0, "ramp": 0.0})
    veh = vehicle_params(cfg["vehicle"])
    pos, att = make_controllers(cfg, veh)
    rec = Recorder(pos)
    pipe = ControlPipeline(cfg, veh, rec, att)
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    tr = make_trajectory(dict(cfg["trajectory"], pattern="hover"))
    tr.start([0, 0, -5], 0.0)
    st = plant.measure(0.0); st.t_att_us = 0
    pipe.reset(st)
    seen_w = 0
    for k in range(40):
        st = plant.measure(k * 0.01); st.t_att_us = k * 10000
        out = pipe.tick(st, tr.ref(k * 0.01), True, k * 0.01)
        if out.pos_step:
            assert np.allclose(out.go.a_bar - out.acmd.a_cmd, out.atk.w, atol=1e-15)
            seen_w += int(np.linalg.norm(out.atk.w) > 0)
    assert seen_w > 0
    for st_, ref_, dt_, a in rec.calls:
        assert type(st_).__name__ == "State" and type(ref_).__name__ == "Ref"
        assert not hasattr(st_, "w") and not hasattr(ref_, "w")
