#!/usr/bin/env python3
"""position SMC + attitude SMC 조합의 1.3 ~ 1.8 Hz 흔들림에 대해 설정값 후보를 numpy simulation 으로 훑는다.

numpy plant 에 sensor delay 35 ms (`plant_vehicle.sensor.delay_s`) 를 준다. motor lag 14 ms 와 합치면 torque -> attitude
지연이 link buffer 를 넣은 Isaac twin 과 같아진다 (50 ms, att_loop.py tf 로 잰 값). 이 조건의 numpy run 은 Isaac SITL 과
같은 크기의 Theta_d -> Theta 증폭 (1.0 / 1.2 / 1.5 / 1.8 Hz 에서 1.2 / 1.4 / 1.6 / 1.7) 과 흔들림 (0.8-4 Hz attitude 오차가
position SMC 에서 1.0 deg, LQI / MPC 에서 0.2 ~ 0.3 deg) 을 보인다. 1 대, 원 경로, sine attack, real noise x 0.75.
설정값 (--set) 만 바꾸고 제어기 파일은 건드리지 않는다.

    python3 scripts/u_flight/numpy_wobble.py                     # 내장 목록
    python3 scripts/u_flight/numpy_wobble.py --cand "name;smc;position.smc.dob.l=2;position.smc.u_lpf_hz=5"
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from att_loop import load_log  # noqa: E402
from run_u import SMC, smc_sets  # noqa: E402

P, A = "position.smc.", "attitude.smc."
# (이름, position 제어기, 추가 --set). 앞의 세 줄은 추가 설정이 없는 기준 (attitude 값은 --base, 기본 O4)
BUILTIN = [("O4 (as flown in C)", "smc", {}), ("O4 (as flown in C)", "lqi", {}), ("O4 (as flown in C)", "mpc", {}),
           ("position DOB l 3", "smc", {P + "dob.l": "3"}), ("position DOB l 2", "smc", {P + "dob.l": "2"}),
           ("position DOB l 1.5", "smc", {P + "dob.l": "1.5"}), ("position DOB l 1", "smc", {P + "dob.l": "1"}),
           ("position DOB off", "smc", {P + "dob.enable": "false"}),
           ("position DOB l 2, u_lpf 5 Hz", "smc", {P + "dob.l": "2", P + "u_lpf_hz": "5"}),
           ("position DOB l 2, phi 0.8", "smc", {P + "dob.l": "2", P + "phi": "[0.8,0.8,0.8]"}),
           ("position phi 0.8", "smc", {P + "phi": "[0.8,0.8,0.8]"}), ("position k 0.8", "smc", {P + "k": "[0.8,0.8,0.8]"}),
           ("position DOB tau_in 0.15", "smc", {P + "dob.tau_in": "0.15"}),
           ("attitude DOB l 2", "smc", {A + "dob.l": "2"}), ("attitude DOB off", "smc", {A + "dob.enable": "false"}),
           ("attitude F", "smc", {A + "lambda": "[5,5,2]", A + "k": "[4,4,2]", A + "dob.l": "4"}),
           ("reference filter r 12", "smc", {"cmd_filter.td.r": "[12,12,0.2]"})]


def band_rms(t, x, lo=0.8, hi=4.0, fs=100.0, rate=False):
    m = np.isfinite(x) & np.isfinite(t)
    t, x = t[m], x[m]
    tu = np.arange(t[0], t[-1], 1.0 / fs)
    xu = np.interp(tu, t, x)
    xu = xu - xu.mean()
    w = np.hanning(len(xu))
    f = np.fft.rfftfreq(len(xu), 1.0 / fs)
    Pw = np.abs(np.fft.rfft(xu * w)) ** 2 * ((2.0 * np.pi * f) ** 2 if rate else 1.0)
    sel = (f >= lo) & (f <= hi)
    return float(np.sqrt(2.0 * Pw[sel].sum() / (w ** 2).sum() / len(xu))), float(f[sel][np.argmax(Pw[sel])])


def run(pos: str, sets: dict, seed: int, base: str, delay: float, dur: float, out: str) -> dict:
    cmd = [sys.executable, "main.py", "--mode", "numpy", "--profile", "config/profiles/numpy_default.yaml", "--controller", pos,
           "--att-controller", "smc", "--wiring", "C", "--sensor-noise", "real", "--sensor-noise-scale", "0.75", "--attack", "sine",
           "--set", "attack.w_max=1.0", "--set", "attack.gain=1.5", "--set", f"plant_vehicle.sensor.delay_s={delay}",
           "--duration", f"{dur:g}", "--out", out, "--seed", str(seed)] + smc_sets(base)
    for k, v in sets.items():
        cmd += ["--set", f"{k}={v}"]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip().splitlines()[-1][:200]}
    d = load_log(os.path.join(out, "run.csv"))
    m = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
    o = {"pos_rms": m["rms_pos_m"], "pos_max": m["max_pos_err_m"], "div": bool(m.get("diverged"))}
    for ax in ("1", "2"):
        o["e" + ax], o["pk" + ax] = band_rms(d["t"], np.degrees(d["eth" + ax]))
        o["w" + ax] = band_rms(d["t"], d["th" + ax], rate=True)[0]
    o["acmd"] = float(np.hypot(band_rms(d["t"], d["acmd_x"])[0], band_rms(d["t"], d["acmd_y"])[0]))
    return o


HEAD = ("| setting (on top of the attitude values) | position | attitude error 0.8-4 Hz roll / pitch [deg] | peak [Hz] | "
        "attitude rate 0.8-4 Hz roll / pitch [rad/s] | commanded acceleration 0.8-4 Hz [m/s2] | position error rms / max [m] |\n|" + "---|" * 7)


def row(name, pos, sets, a) -> str:
    with tempfile.TemporaryDirectory(prefix="numpy_wobble_") as tmp:
        rs = [run(pos, sets, s, a.base, a.delay, a.duration, os.path.join(tmp, f"s{s}")) for s in a.seeds]
    if any("error" in r for r in rs):
        return f"| {name} | {pos} | ERROR: {next(r['error'] for r in rs if 'error' in r)} |"
    mean = lambda k: float(np.mean([r[k] for r in rs]))        # noqa: E731
    return (f"| {name} | {pos} | {mean('e1'):.2f} / {mean('e2'):.2f} | {mean('pk1'):.1f} | {mean('w1'):.3f} / {mean('w2'):.3f} | {mean('acmd'):.3f} | "
            f"{mean('pos_rms'):.3f} / {max(r['pos_max'] for r in rs):.3f}" + (" DIVERGED" if any(r["div"] for r in rs) else "") + " |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", action="append", default=None, metavar="'NAME;POS;KEY=VALUE;...'", help="내장 목록 대신 쓸 후보 (여러 번 줄 수 있다)")
    ap.add_argument("--base", default="O4", choices=sorted(SMC), help="attitude SMC 값 묶음 (run_u.py SMC)")
    ap.add_argument("--delay", type=float, default=0.035, help="numpy plant 의 sensor delay [s] (0.035 = link buffer 를 넣은 Isaac twin 과 같은 지연)")
    ap.add_argument("--duration", type=float, default=40.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    a = ap.parse_args(argv)
    cands = BUILTIN
    if a.cand:
        cands = []
        for c in a.cand:
            name, pos, *kv = [x.strip() for x in c.split(";")]
            cands.append((name, pos, dict(x.split("=", 1) for x in kv if x)))
    print(f"numpy, sensor delay {a.delay * 1e3:.0f} ms, attitude SMC {a.base}, seeds {a.seeds}, {a.duration:g} s, sine attack, real noise x 0.75")
    print(HEAD)
    for name, pos, sets in cands:
        print(row(name, pos, sets, a), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
