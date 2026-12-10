#!/usr/bin/env python3
"""game MPC position step 의 계산 시간을 이 컴퓨터에서 잰다(실기 전에 Jetson 에서 돌린다).

ROS · PX4 없이 controllers/position_mpc.py 의 제어기가 이상적인 이중 적분기를 제약이 걸리는 세 경우로 날리고,
compute() 호출마다 시간을 잰다. position step 은 attitude tick 하나 안에서 돈다(attitude 100 Hz 면 10 ms,
position 50 Hz). 그래서 맞춰야 할 예산은 20 ms 가 아니라 attitude tick 이다.

    python3 scripts/bench_mpc.py                                    # numpy_default profile
    python3 scripts/bench_mpc.py --profile config/profiles/field_swarm1.yaml
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from common.params import load_profile, validate_rates, vehicle_params   # noqa: E402
from common.types import Ref, State                                     # noqa: E402
from controllers.base import make_position_controller                   # noqa: E402

CASES = {   # 이름: (시작 위치, 시작 속도, 원 기준궤적의 주기 [s] 또는 None = 원점 정지)
    "10 m step": ([-10.0, 0.0, 0.0], [0.0, 0.0, 0.0], None),
    "25 m off, flying away 4 m/s": ([25.0, -15.0, 3.0], [4.0, -3.0, 1.0], None),
    "circle R 3 m, 12 s, noisy state": ([3.0, 0.0, -2.0], [0.0, 0.0, 0.0], 12.0),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"))
    ap.add_argument("--seconds", type=float, default=15.0, help="경우마다 비행 시간 [s]")
    a = ap.parse_args()
    cfg = load_profile(a.profile)
    rates = validate_rates(cfg)
    dt, dta = rates["dt_pos"], rates["dt_att"]
    veh = vehicle_params(cfg["vehicle"])
    rng = np.random.default_rng(0)
    print(f"profile {os.path.relpath(a.profile, ROOT)}: position {1 / dt:.0f} Hz, attitude {1 / dta:.0f} Hz "
          f"-> budget = one attitude tick = {1e3 * dta:.0f} ms (shared with the attitude controller and the node)")
    worst = 0.0
    for name, (p0, v0, period) in CASES.items():
        c = make_position_controller("mpc", cfg["position"], veh, dt)
        c.drag_ff = False
        p, v = np.array(p0, float), np.array(v0, float)
        ms, it = [], []
        for k in range(int(a.seconds / dt)):
            t = k * dt
            if period is None:
                ref = Ref(p=np.zeros(3), v=np.zeros(3), a=np.zeros(3))
                pm, vm = p, v
            else:
                w, R = 2 * np.pi / period, 3.0
                ref = Ref(p=np.array([R * np.cos(w * t), R * np.sin(w * t), -2.0]),
                          v=np.array([-R * w * np.sin(w * t), R * w * np.cos(w * t), 0.0]),
                          a=np.array([-R * w * w * np.cos(w * t), -R * w * w * np.sin(w * t), 0.0]))
                pm, vm = p + rng.normal(0, 0.05, 3), v + rng.normal(0, 0.05, 3)
            n0 = getattr(c, "n_qp", 0)
            t0 = time.perf_counter()
            out = c.compute(State(t=t, p=pm, v=vm), ref, dt)
            ms.append(1e3 * (time.perf_counter() - t0))
            if getattr(c, "n_qp", 0) > n0:                        # 이번 tick 에 QP 를 풀었으면 OSQP 반복 횟수를 모은다
                it.append(max(getattr(q, "iters", 0) for q in c.qp))
            p, v = p + dt * v + 0.5 * dt * dt * out.a_cmd, v + dt * out.a_cmd
        ms, it = np.array(ms[1:]), np.array(it or [0])             # 첫 호출은 일회성 준비 작업이 섞여 있어 뺀다
        worst = max(worst, float(ms.max()))
        share = getattr(c, "n_qp", 0) / max(getattr(c, "n_call", 0), 1)
        print(f"  {name:32s} step median {np.median(ms):6.3f} ms, p99 {np.percentile(ms, 99):6.3f}, max {ms.max():6.3f} | "
              f"QP solved on {100 * share:3.0f}% of axis-ticks, OSQP iterations median {np.median(it):.0f}, max {it.max():.0f}"
              f" | failures {getattr(c, 'n_fail', 'n/a')}")
    frac = worst / (1e3 * dta)
    verdict = "OK" if frac < 0.3 else ("tight" if frac < 0.6 else "TOO SLOW")
    print(f"worst step {worst:.2f} ms = {100 * frac:.0f}% of the {1e3 * dta:.0f} ms attitude tick -> {verdict} "
          f"(aim below 30%: the attitude controller, the inversion and ROS share the same tick)")
    return 0 if verdict != "TOO SLOW" else 1


if __name__ == "__main__":
    sys.exit(main())
