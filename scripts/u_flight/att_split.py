#!/usr/bin/env python3
"""SITL run 의 attitude 오차를 원인별로 나눈다. trim torque 흔들림을 넣은 run 에만 쓴다.

simulator 는 각 기체에 넣은 trim 각가속도를 기록하고 (sim/gt.npz trim_acc, 50 Hz, body FLU), node 는 attitude, reference,
오차를 기록한다 (uav<i>/flight.csv, 100 Hz). attitude SMC + DOB 의 선형 모델 (att_loop.loop) 로 오차를 나눈다.

    trim 몫         (theta / d) x 기록된 trim                    loop 가 다 누르지 못한 외란
    reference 몫    (T - 1) x loop 가 받은 reference Theta_d      움직이는 reference 의 추종 오차
    나머지          둘로 설명되지 않는 것 (loop 를 거친 sensor noise, 모델 오차, yaw / 축 간 결합)

    python3 scripts/u_flight/att_split.py RUN [--uav 1] [--smc M4] [--tau 0.064]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import att_loop as A  # noqa: E402

# (lambda, k, eta, phi, l), run_u.py SMC 와 같은 값
SETS = {"O0": (4.0, 4.0, 1.0, 0.5, 5.0), "O4": (3.5, 3.0, 0.5, 0.5, 3.0), "M4": (4.0, 3.0, 0.5, 0.5, 3.5), "F": (5.0, 4.0, 0.5, 0.5, 4.0)}
FS = 100.0


def _filt(x, H_of_f):
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    H = np.zeros(len(f), complex)
    H[1:] = H_of_f(f[1:])
    return np.fft.irfft(np.fft.rfft(x - x.mean()) * H, len(x))


def _band(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1.0 / FS)
    X = np.fft.rfft(x - x.mean())
    X[(f < lo) | (f >= hi)] = 0.0
    return np.fft.irfft(X, len(x))


def split(run: str, uav: int, p, tau: float) -> dict:
    d = A.load_log(os.path.join(run, f"uav{uav}", "flight.csv"))
    g = np.load(os.path.join(run, "sim", "gt.npz"))
    m = (d["tqon"] > 0.5) & np.isfinite(d["tb1"]) & np.isfinite(d["th1"]) & np.isfinite(d["thd1"])
    t = d["t"][m]
    tu = np.arange(t[0], t[-1], 1.0 / FS)
    out = {"seconds": float(tu[-1] - tu[0])}
    tg, acc = g["t"], g["trim_acc"][:, uav - 1, :]
    for ax, name, col, sgn in (("1", "roll", 0, 1.0), ("2", "pitch", 1, -1.0)):      # FLU 를 node 의 roll / pitch (FRD) 로
        th, thd = np.interp(tu, t, d["th" + ax][m]), np.interp(tu, t, d["thd" + ax][m])
        e = np.degrees(th - thd)
        e = e - e.mean()
        e_ref = np.degrees(_filt(thd, lambda f: A.loop(f, *p, tau)[0] - 1.0))
        best = None
        for off in np.arange(-3.0, 3.01, 0.02):                # node 시계 (PX4) 와 simulator 시계의 차이: 상관이 가장 큰 값
            a = sgn * np.interp(tu + off, tg, acc[:, col])
            e_tr = np.degrees(_filt(a, lambda f: A.loop(f, *p, tau)[1]))
            c = float(np.corrcoef(e_tr[300:-300], (e - e_ref)[300:-300])[0, 1])
            if best is None or c > best[0]:
                best = (c, off, e_tr)
        c, off, e_tr = best
        k = slice(300, -300)
        rest = e - e_tr - e_ref
        var = float(np.var(e[k]))
        out[name] = {"rms": float(np.std(e[k])), "max": float(np.abs(e[k]).max()), "trim_rms": float(np.std(e_tr[k])),
                     "ref_rms": float(np.std(e_ref[k])), "rest_rms": float(np.std(rest[k])), "corr_trim": c, "clock_s": float(off),
                     "explained_trim": 1.0 - float(np.var((e - e_tr)[k])) / var, "explained_trim_ref": 1.0 - float(np.var(rest[k])) / var,
                     "slow_rms": float(np.std(_band(e, 0.0, 0.7)[k])), "fast_rms": float(np.std(_band(e, 0.7, 50.0)[k])),
                     "ref_slow_rms": float(np.degrees(np.std(_band(thd, 0.0, 0.7)[k]))), "ref_fast_rms": float(np.degrees(np.std(_band(thd, 0.7, 50.0)[k])))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--uav", type=int, default=1)
    ap.add_argument("--smc", default="M4", choices=sorted(SETS))
    ap.add_argument("--tau", type=float, default=0.064)
    a = ap.parse_args(argv)
    s = split(a.run, a.uav, SETS[a.smc], a.tau)
    print(f"{os.path.basename(a.run.rstrip('/'))} UAV {a.uav}: {s['seconds']:.0f} s on our attitude controller ({a.smc}, model delay {1e3 * a.tau:.0f} ms)")
    for name in ("roll", "pitch"):
        q = s[name]
        print(f"  {name}: error rms {q['rms']:.2f} max {q['max']:.2f} deg | trim part {q['trim_rms']:.2f} (corr {q['corr_trim']:.2f}, explains {100 * q['explained_trim']:.0f} %), "
              f"reference part {q['ref_rms']:.2f}, rest {q['rest_rms']:.2f} (trim + reference explain {100 * q['explained_trim_ref']:.0f} %) | "
              f"below 0.7 Hz {q['slow_rms']:.2f}, above {q['fast_rms']:.2f} | reference itself: below 0.7 Hz {q['ref_slow_rms']:.2f}, above {q['ref_fast_rms']:.2f} deg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
