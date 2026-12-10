#!/usr/bin/env python3
"""목표 각도 미분 생성기 비교 (docs/CMD_FILTER.md §5, §7).

    python3 scripts/compare_cmd_filters.py signal [--pos-hz 50|100]          # S0: 계단 사인 + 0.2 rad step
    python3 scripts/compare_cmd_filters.py closed [--quick] [--pos-hz 50|100] # S1-S7 numpy 폐루프, baseline_pd
결과 CSV 표를 results/cmd_filter_cmp/<ts>/ 에 쓴다.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.params import deep_merge, effective_cmd_filter, load_profile  # noqa: E402
from guidance.attitude_ref import AttitudeRefBuilder  # noqa: E402
from guidance.cmd_filter import make_deriv_gen  # noqa: E402
from common.types import GuidanceOut  # noqa: E402

VARIANTS = {   # 이름: cmd_filter 덮어쓰기 (주기별 preset 을 끈 뒤 적용)
    "fd": {"generator": "fd", "input_hold": "zoh"},
    "td_zoh_h0.03": {"generator": "td", "input_hold": "zoh", "td": {"h0": [0.03, 0.03, 0.03]}},
    "td_foh_h0.02": {"generator": "td", "input_hold": "foh", "td": {"h0": [0.02, 0.02, 0.03]}},
    "td_zoh_h0.02": {"generator": "td", "input_hold": "zoh", "td": {"h0": [0.02, 0.02, 0.03]}},
    "lin3_6Hz": {"generator": "lin3", "input_hold": "zoh"},
    "cf_exact_wn30": {"generator": "cf", "input_hold": "zoh"},
    "cf_sat": {"generator": "cf", "input_hold": "zoh", "cf": {"saturate": True}},
}


def signal_test(cf_base: dict, pos_hz: int, att_hz: int = 100, T: float = 12.0):
    h = 1.0 / att_hz
    t = np.arange(0.0, T, h)
    hold = att_hz // pos_hz
    true, dtrue, ddtrue = 0.15 * np.sin(2 * t), 0.3 * np.cos(2 * t), -0.6 * np.sin(2 * t)
    rows = []
    for name, ov in VARIANTS.items():
        cf = deep_merge(cf_base, ov)
        gen = make_deriv_gen(cf, 35.0)
        rb = AttitudeRefBuilder(gen, cf, hold)
        Z = []
        for k, tk in enumerate(t):
            if k % hold == 0:
                rb.set_command(GuidanceOut(theta_d=np.array([true[k], 0.0, 0.0])))
            if k == 0:
                rb.reset(np.array([true[0], 0, 0]), np.array([dtrue[0], 0, 0]))
                rb.set_command(GuidanceOut(theta_d=np.array([true[0], 0.0, 0.0])))
            a = rb.step(tk, h)
            Z.append((a.z1[0], a.dtheta_d[0], a.ddtheta_d[0]))
        Z = np.array(Z)
        s = t > 2
        lags = np.arange(0, 30)
        err = [np.mean((Z[s, 0][l:] - true[s][:s.sum() - l]) ** 2) for l in lags]
        rows.append({"variant": name, "pos_hz": pos_hz, "lag_ms": float(lags[int(np.argmin(err))] * h * 1e3),
                     "z2_rms": float(np.sqrt(np.mean((Z[s, 1] - dtrue[s]) ** 2))),
                     "z2dot_rms": float(np.sqrt(np.mean((Z[s, 2] - ddtrue[s]) ** 2))),
                     "peak_z2dot": float(np.max(np.abs(Z[s, 2])))})
    return rows


SCENARIOS = {
    "S1_circle": {"trajectory.pattern": "circle"},
    "S2_lawnmower": {"trajectory.pattern": "lawnmower"},
    "S3_step": {"trajectory.pattern": "step"},
    "S4_atk_sine": {"trajectory.pattern": "circle", "attack.enabled": True, "attack.profile": "sine",
                    "attack.window.t0": 5.0, "attack.window.t1": 20.0},
    "S5_atk_step": {"trajectory.pattern": "hover", "attack.enabled": True, "attack.profile": "step",
                    "attack.window.t0": 5.0, "attack.window.t1": 15.0},
    "S6_gyro_noise": {"trajectory.pattern": "circle", "plant_vehicle.sensor.gyro_sigma": [0.066, 0.070, 0.044]},
    "S7_delay20ms": {"trajectory.pattern": "circle", "plant_vehicle.sensor.delay_s": 0.02},
}


def closed_loop(profile: str, pos_hz: int, quick: bool, out_dir: str, scenarios=None, variants=None):
    from sim.runner import run
    rows = []
    for sc, sets in SCENARIOS.items():
        if scenarios and sc not in scenarios:
            continue
        for name, ov in VARIANTS.items():
            if variants and name not in variants:
                continue
            ex = [f"{k}={v}" for k, v in sets.items()] + [f"position.rate_hz={pos_hz}", "cmd_filter.use_rate_preset=false"]
            cfg = load_profile(profile, ex)
            cfg["cmd_filter"] = deep_merge(cfg["cmd_filter"], ov)
            r = run(copy.deepcopy(cfg), out_dir=os.path.join(out_dir, sc, name), duration=12.0 if quick else 30.0)
            m = r.metrics
            rows.append({"scenario": sc, "variant": name, **{k: m.get(k) for k in (
                "rms_pos_m", "max_pos_err_m", "rms_att_deg", "peak_tau_n", "torque_tv", "peak_dthd", "peak_ddthd",
                "sat_tau_ratio", "diverged")}})
            print(sc, name, {k: rows[-1][k] for k in ("rms_pos_m", "peak_tau_n", "diverged")})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("signal", "closed"))
    ap.add_argument("--profile", default=os.path.join(ROOT, "config/profiles/numpy_default.yaml"))
    ap.add_argument("--pos-hz", type=int, choices=(50, 100), default=50)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--scenarios", help=f"쉼표로 구분한 목록, 값: {','.join(SCENARIOS)}")
    ap.add_argument("--variants", help=f"쉼표로 구분한 목록, 값: {','.join(VARIANTS)}")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(ROOT, "results", "cmd_filter_cmp", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    if a.what == "signal":
        cfg = load_profile(a.profile, [f"position.rate_hz={a.pos_hz}"])
        rows = signal_test(effective_cmd_filter(cfg), a.pos_hz)     # variant 가 input_hold / h0 을 덮어쓴다
    else:
        rows = closed_loop(a.profile, a.pos_hz, a.quick, out,
                           a.scenarios.split(",") if a.scenarios else None, a.variants.split(",") if a.variants else None)
    path = os.path.join(out, f"{a.what}_p{a.pos_hz}.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"[compare_cmd_filters] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
