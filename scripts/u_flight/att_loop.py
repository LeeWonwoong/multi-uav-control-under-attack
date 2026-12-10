#!/usr/bin/env python3
"""attitude SMC + DOB loop 의 비행 기록 분석과 그 선형 모델 (trim torque 흔들림, 1.3 ~ 1.8 Hz 흔들림 분석용).

    python3 scripts/u_flight/att_loop.py tf RUN [--uav 1]      # node 기록 (flight.csv / run.csv) 에서:
        Theta_d -> Theta (loop 가 reference 를 얼마나 키우는지), 그리고 torque command -> attitude 를 제어기 모델
        1 / (I w^2) 와 견준 gain 비 (1 = 모델과 같음) 와 추가 위상 지연을 delay [ms] 로 낸다
    python3 scripts/u_flight/att_loop.py model [--tau 0.05]    # 값 묶음별 모델 표:
        crossover, phase / gain margin, max |S|, 1.5 Hz 의 |T|, trim torque 흔들림에서의 attitude 오차

모델 (boundary layer 안, 축마다, u = 각가속도 명령):
    plant   th_ddot = e^{-tau s} u + d        tau = loop 전체 지연. Isaac SITL 기록에서 잰 값은 link buffer (8.3 ms +
                                              jitter) 가 있으면 0.05 s, 없으면 0.04 s. gain 은 모델 그대로 (비 0.96 ~ 1.04)
    law     u = r_ddot - (lam + K) e_dot - K lam e - d_hat,    K = k + eta / phi,    d_hat = Q (s th_dot - u),  Q = l / (s + l)
    =>      T = th / r = E (s^2 + C) / (D s^2 + E C)           E = e^{-tau s},  D = 1 + Q (E - 1),  C = (lam + K) s + K lam
            th / d = (1 - Q) / (D s^2 + E C)                   loop (plant 입력에서 끊음)  L = E (C + Q s^2) / (s^2 (1 - Q))
선형 모델과 Isaac SITL 비교 (O4). 1.0 / 1.2 / 1.5 / 1.8 Hz 의 |T|: 모델 1.26 / 1.38 / 1.57 / 1.72, SITL 1.23 / 1.38 / 1.55 / 1.69.
sine 꼴 trim 흔들림 5 / 10 / 14 rad/s^2 에서 attitude 오차 rms: 모델 1.75 / 3.51 / 4.91 deg, SITL 1.8 / 3.6 / 5.0 deg.
모델에는 DOB 추정 포화 (d_max) 와 torque 상한이 없다. SITL 의 trim 흔들림에서 실기 값 O0 가 버티지 못한 원인은 gain 이
아니라 이 두 한계다.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# 이름: roll / pitch 의 (lambda, k, eta, phi, l). O0, O4, O10, F, L3, M4 는 run_u.py SMC 와 같은 값
CANDS = {"O0 (flown gains)": (4.0, 4.0, 1.0, 0.5, 5.0), "O4": (3.5, 3.0, 0.5, 0.5, 3.0), "O10": (3.5, 2.5, 0.5, 0.5, 3.0),
         "F": (5.0, 4.0, 0.5, 0.5, 4.0), "L3": (3.0, 3.0, 0.5, 0.5, 3.0), "O4, l 4": (3.5, 3.0, 0.5, 0.5, 4.0),
         "O4, l 5": (3.5, 3.0, 0.5, 0.5, 5.0), "O4, l 6": (3.5, 3.0, 0.5, 0.5, 6.0), "lam 5, k 5, l 5": (5.0, 5.0, 0.5, 0.5, 5.0),
         "M4 (lam 4, k_s 4, l 3.5)": (4.0, 3.0, 0.5, 0.5, 3.5)}


def loop(f, lam, k, eta, phi, l, tau):
    """주파수 f [Hz] 에서의 (T, th / d, L)."""
    s = 2j * np.pi * np.asarray(f, float)
    K = k + eta / phi
    C = (lam + K) * s + K * lam
    E = np.exp(-tau * s)
    Q = l / (s + l) if l > 0 else 0.0 * s
    D = 1.0 + Q * (E - 1.0)
    den = D * s ** 2 + E * C
    return E * (s ** 2 + C) / den, (1.0 - Q) / den, E * (C + Q * s ** 2) / (s ** 2 * (1.0 - Q))


def margins(lam, k, eta, phi, l, tau):
    """L 의 (crossover [Hz], phase margin [deg], gain margin [-], max |S|)."""
    f = np.logspace(-2, 1.3, 20000)
    L = loop(f, lam, k, eta, phi, l, tau)[2]
    mag, ph = np.abs(L), np.degrees(np.unwrap(np.angle(L)))
    ph = ph - 360.0 * np.round((ph[0] + 180.0) / 360.0)        # 저주파 끝은 -180 deg 근처 (적분기 둘 + observer)
    ic = np.where((mag[:-1] > 1.0) & (mag[1:] <= 1.0))[0][-1]
    j = np.where((ph[:-1] > -180.0) & (ph[1:] <= -180.0) & (f[:-1] > f[ic]))[0]
    return float(f[ic]), float(180.0 + ph[ic]), (float(1.0 / mag[j[0]]) if len(j) else float("inf")), float(np.max(np.abs(1.0 / (1.0 + L))))


def wander_rms_deg(p, tau, pp, period=8.0):
    """peak-to-peak pp [rad/s^2] 인 sine 꼴 trim 흔들림에서의 attitude 오차 rms [deg] (isaac_multi.py --trim-wander 와 같은 꼴)."""
    return float(np.degrees(abs(loop([1.0 / period], *p, tau)[1][0]) * pp / 2.0) / np.sqrt(2.0))


def model_table(tau: float, levels=(5.0, 7.0, 10.0, 14.0)) -> str:
    rows = [f"loop delay {tau * 1e3:.0f} ms; trim wander = sine of period 8 s, peak-to-peak " + " / ".join(f"{x:g}" for x in levels) + " rad/s^2",
            "| values | lambda | k | eta / phi | l | crossover [Hz] | phase margin [deg] | gain margin | max abs S | abs T at 1.5 Hz | max abs T | "
            "attitude error rms under the wander [deg] |", "|" + "---|" * 12]
    fT = np.linspace(0.5, 5.0, 451)
    for n, (lam, k, eta, phi, l) in CANDS.items():
        p = (lam, k, eta, phi, l)
        fc, pm, gm, sm = margins(*p, tau)
        T = loop(fT, *p, tau)[0]
        rows.append(f"| {n} | {lam:g} | {k:g} | {eta / phi:g} | {l:g} | {fc:.2f} | {pm:.0f} | {gm:.2f} | {sm:.2f} | {abs(loop([1.5], *p, tau)[0][0]):.2f} | "
                    f"{np.abs(T).max():.2f} | " + " / ".join(f"{wander_rms_deg(p, tau, x):.2f}" for x in levels) + " |")
    return "\n".join(rows)


def load_log(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        if not fh.readline().startswith("#"):
            fh.seek(0)
        r = csv.reader(fh)
        h = next(r)
        rows = [x for x in r if len(x) == len(h)]
    d = {}
    for i, k in enumerate(h):
        col = np.full(len(rows), np.nan)
        for j, x in enumerate(rows):
            try:
                col[j] = float(x[i])
            except ValueError:
                pass
        d[k] = col
    return d


def welch_tf(t, x, y, fs=100.0, seg=10.0):
    """x -> y 의 (f, H = Sxy / Sxx, coherence). fs 로 다시 샘플링하고, 길이 seg s 의 Hann 구간을 반씩 겹쳐 평균한다."""
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(t)
    t, x, y = t[m], x[m], y[m]
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu, yu = np.interp(tu, t, x), np.interp(tu, t, y)
    n = int(seg * fs)
    w = np.hanning(n)
    Sxx = Syy = Sxy = 0.0
    for i0 in range(0, len(xu) - n + 1, n // 2):
        X = np.fft.rfft((xu[i0:i0 + n] - xu[i0:i0 + n].mean()) * w)
        Y = np.fft.rfft((yu[i0:i0 + n] - yu[i0:i0 + n].mean()) * w)
        Sxx, Syy, Sxy = Sxx + np.abs(X) ** 2, Syy + np.abs(Y) ** 2, Sxy + np.conj(X) * Y
    return np.fft.rfftfreq(n, 1.0 / fs), Sxy / Sxx, np.abs(Sxy) ** 2 / (Sxx * Syy)


def at(f, H, c, fq):
    i = int(np.argmin(np.abs(f - fq)))
    return H[i - 1:i + 2].mean(), float(c[i - 1:i + 2].mean())


def tf_report(run: str, uav: int = 1, inertia=None) -> str:
    path = run if run.endswith(".csv") else next(p for p in (os.path.join(run, f"uav{uav}", "flight.csv"), os.path.join(run, "run.csv")) if os.path.exists(p))
    if inertia is None:
        import yaml
        veh = "vehicle_isaac45_local.yaml" if "flight.csv" in path else "vehicle_isaac5_q250.yaml"
        inertia = yaml.safe_load(open(os.path.join(ROOT, "config", veh), encoding="utf-8"))["inertia"]["value"]
    d = load_log(path)
    m = np.isfinite(d["t_traj"]) & (d["t_traj"] > 0.5) if np.isfinite(d["t_traj"]).any() else np.ones(len(d["t"]), bool)
    t = d["t"][m]
    out = [f"{path}  (inertia {inertia[0]:g} / {inertia[1]:g} kg m^2, {t[-1] - t[0]:.0f} s)"]
    fqs = (0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 3.0)
    for ax, name in (("1", "roll"), ("2", "pitch")):
        f, H, c = welch_tf(t, d["thd" + ax][m], d["th" + ax][m])
        out.append(f"  Theta_d -> Theta, {name}: " + "  ".join(f"{q:g} Hz {abs(at(f, H, c, q)[0]):.2f} ({np.degrees(np.angle(at(f, H, c, q)[0])):+.0f} deg)" for q in fqs))
    for ax, name in (("1", "roll"), ("2", "pitch")):
        if not np.isfinite(d["tb" + ax][m]).any() or np.nanstd(d["tb" + ax][m]) == 0.0:
            continue                                            # PX4 가 attitude 를 날린 run: 자체 torque 가 없다
        f, H, c = welch_tf(t, d["tb" + ax][m], d["th" + ax][m], seg=8.0)
        g, dl = [], []
        for q in (1.5, 2.0, 2.5, 3.0, 4.0):
            Hm, cm = at(f, H, c, q)
            r = Hm * inertia[int(ax) - 1] * (2j * np.pi * q) ** 2      # 측정 / 모델
            g.append(abs(r))
            dl.append(-np.angle(r) / (2.0 * np.pi * q) * 1e3)
        out.append(f"  torque -> attitude against 1 / (I w^2), {name}: gain ratio {np.mean(g):.2f} ({min(g):.2f}-{max(g):.2f}), "
                   f"lag as a delay {np.mean(dl):.0f} ms ({min(dl):.0f}-{max(dl):.0f}) at 1.5-4 Hz")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("tf")
    a1.add_argument("runs", nargs="+")
    a1.add_argument("--uav", type=int, default=1)
    a2 = sub.add_parser("model")
    a2.add_argument("--tau", type=float, default=0.05, help="loop 지연 [s]: link buffer 가 있으면 0.05, 없으면 0.04 (Isaac SITL 기록에서 잰 값)")
    a = ap.parse_args(argv)
    if a.cmd == "tf":
        for r in a.runs:
            print(tf_report(r, a.uav))
    else:
        print(model_table(a.tau))
    return 0


if __name__ == "__main__":
    sys.exit(main())
