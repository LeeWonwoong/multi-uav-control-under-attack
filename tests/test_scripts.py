"""ROS · PX4 없이 도는 offline helper script 를 확인한다."""
import os
import sys

import numpy as np

from tests.conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, "scripts"))

import identify_alloc  # noqa: E402
import compare_cmd_filters  # noqa: E402
from common.params import effective_cmd_filter, load_profile  # noqa: E402
from tests.conftest import profile  # noqa: E402


def test_estimate_G_synthetic():
    rng = np.random.default_rng(0)
    t = np.arange(0, 4, 0.01)
    tau = np.zeros((len(t), 3))
    tau[100:105, 0] = 0.05
    tau[200:205, 1] = -0.04
    tau[300:305, 2] = 0.05
    G = np.array([192.3, 164.3, 37.31])
    od = tau * G + rng.normal(0, 0.05, tau.shape)
    est = identify_alloc.estimate_G(t, tau, t, od)
    assert np.allclose(est, G, rtol=0.02)


def test_compare_motors_identity():
    ts = np.arange(0, 1e6, 10000.0)
    u = np.random.default_rng(1).uniform(0.3, 0.4, (len(ts), 4))
    node = {"ts_att": ts, **{f"um{i + 1}": u[:, i] for i in range(4)}}
    px4 = {"timestamp_sample": ts, **{f"control[{i}]": u[:, i] for i in range(4)}}
    r = identify_alloc.compare_motors(node, px4)
    assert r["matched"] == len(ts) and max(r[f"rms_u{i}"] for i in (1, 2, 3, 4)) < 1e-12


def test_signal_comparison_rows():
    cf = effective_cmd_filter(load_profile(profile("numpy_default")))
    rows = {r["variant"]: r for r in compare_cmd_filters.signal_test(cf, 50)}
    # docs/CMD_FILTER.md §5: clip 에서 정한 r = [3.9, 3.8, 0.2] (ff_budget_frac 0.5) 이면 80 ms, z2dot RMS 0.089
    assert rows["td_foh_h0.02"]["lag_ms"] == 80.0 and rows["td_foh_h0.02"]["z2dot_rms"] < 0.1
    assert rows["lin3_6Hz"]["lag_ms"] == 80.0
    assert rows["fd"]["peak_z2dot"] > 50.0


def test_compare_attitude_commands():
    """scripts/compare_attitude.py 의 명령: PX4 attitude 는 wiring att, 자체 attitude 는 profile wiring 으로 날고,
    공격 run 에만 own-worst attack 이 붙으며 --pos-hz / --sensor-noise 가 넘어가는지 확인한다."""
    import argparse
    import compare_attitude as ca
    a = argparse.Namespace(profile="p.yaml", traj="figure8", duration=36.0, window=[8.0, 30.0], gamma=2.0, pos_hz=100,
                           sensor_noise="real", sensor_noise_scale=None)
    c = ca.command(a, "px4", "lqi", False, "out")
    assert c[c.index("--controller") + 1] == "lqi" and c[c.index("--att-controller") + 1] == "px4"
    assert c[c.index("--wiring") + 1] == "att" and "--attack" not in c
    assert c[c.index("--pos-hz") + 1] == "100" and c[c.index("--sensor-noise") + 1] == "real"
    c = ca.command(a, "sdre", "hinf", True, "out")
    assert "--wiring" not in c and c[c.index("--attack") + 1] == "opt"
    assert "attack.opt.source=own" in c and "attack.opt.gamma=2" in c and "attack.window.t0=8" in c
    assert [k for k, _, _ in ca.RUNS] == ["lqi_none", "hinf_none", "hinf_atk"]
