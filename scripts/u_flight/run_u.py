#!/usr/bin/env python3
"""U(ㄷ자) 경로 Isaac SITL 실험의 실행기. 실험 이름 하나가 scripts/run_isaac_swarm.py 명령 한 줄에 대응하므로
이름만으로 같은 run 을 다시 돌릴 수 있다.

    python3 scripts/u_flight/run_u.py --list
    python3 scripts/u_flight/run_u.py A-P1 [--dry] [--scale 1.0] [--delay-ms 6.5 --jitter-ms 1.3] [--smc O4] [--tag x] [-- extra runner options]

VU = 3 대가 대형을 지어 나는 U 경로 (앞 9 m, 오른쪽 6 m, 뒤 9 m), VU1 = 같은 경로를 1 대로. 모든 run 은 twin 기체 (sim-to-real
정합 기체), lockstep off. "실기 조건" = real sensor noise + GNSS 5 Hz + 실기 FC 의 attitude / EKF parameter + 공중에서 compass off.
  W0-3  W0-4                      VU1, position MPC / PX4, attitude PX4, Pegasus 기본 sensor noise
  W0-5                            VU1, position MPC, attitude PX4, 실기 조건
  W1-1  W1-2                      VU, position MPC, attitude PX4, 실기 조건 (noise scale 0.5 / 1.0). 실기 기록과 noise 맞추기
  A-P0 .. A-P3                    position px4 | lqi | mpc | smc, attitude PX4, attack 없음, 실기 조건
  B-P0 .. B-P3                    A + 모든 기체에 sine attack, 경로 길이의 3/7 .. 5/7 구간 (w_max 1.0, gain 1.5)
  P-T1                            VU1 hover, attitude PX4 (C-T1 / C-T2h 의 비교 기준)
  C-T1  C-T2h  C-T4               attitude SMC + DOB 로 hover: VU1 실기 값 O0 / VU1 --smc 값 / VU 3 대 --smc 값
  C-T2  C-T3                      VU1, attitude SMC + DOB, B 와 같은 attack
  C-P1 .. C-P3                    position lqi | mpc | smc, attitude SMC + DOB, B 와 같은 attack
C run 의 link delay 는 --delay-ms (--jitter-ms, --delay-max-ms) 로 준다. 주지 않으면 delay 없이 난다.
Output: results/u_flight/<name>_<pos>_<att>[_...]/ . run 이 끝나면 analyze_run.py 가 analysis.json 을, plot_run.py 가 그림을 쓴다.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "u_flight")
GPS5 = os.path.join("config", "experiments", "sensor_noise_gps5hz.yaml")

# 실기 FC 의 PX4 attitude gain (parameter backup 에서 세 FC 모두 같은 값 = PX4 1.16.2 기본값). 모든 run 에 넣는다.
PX4_ATT = ["MC_ROLL_P=6.5", "MC_PITCH_P=6.5", "MC_ROLLRATE_P=0.15", "MC_PITCHRATE_P=0.15", "MC_ROLLRATE_I=0.2",
           "MC_PITCHRATE_I=0.2", "MC_ROLLRATE_D=0.003", "MC_PITCHRATE_D=0.003", "MC_ROLLRATE_K=1", "MC_PITCHRATE_K=1",
           "MC_RR_INT_LIM=0.3", "MC_PR_INT_LIM=0.3", "IMU_GYRO_CUTOFF=40"]
# 실기 FC 의 EKF 설정: GNSS check, compass off (EKF2_MAG_TYPE 5).
# EKF2_MAG_TYPE=5 를 부팅부터 주면 땅에서 heading 이 정해지지 않는다 (PX4 1.16.2 는 공중에서 GNSS 속도로만 heading 을
# 맞춘다). 그러면 위치 추정이 없어 surrogate pilot 이 arm / 이륙하지 못한다 (SITL 에서 확인). 그래서 --mag air (기본) 는
# compass 로 이륙하고, 모든 기체가 OFFBOARD 에 들어간 뒤 (GO 전) EKF2_MAG_TYPE=5 를 넣는다. mission 은 실기처럼 compass 없이 난다.
PX4_EKF = ["EKF2_REQ_PDOP=2.5", "EKF2_GPS_CHECK=1023"]

# attitude SMC + DOB 값 묶음 (--smc). 각 항목은 [roll, pitch, yaw], l 은 DOB 대역 [rad/s], d_max 는 DOB 추정 포화
# [rad/s^2], tau 는 torque 상한 [N m]. 제어 법칙은 그대로 두고 설정값만 바꾼다.
#   O0   실기 비행에서 쓴 값 (d_max 2, torque 상한 0.1752 N m)
#   O4   --smc 기본값. O0 보다 lambda, k, eta, l 을 낮추고 d_max 와 torque 상한을 넓혔다
#   O10  O4 에서 k 만 2.5
#   F    극을 올린 값 (lambda 5, k 4, l 4)
#   L3   극을 3 rad/s 까지 낮춘 값
#   M4   loop 지연 64 ms 의 선형 모델로 고른 값 (아래)
#   M5   M4 보다 빠른 값. link buffer 13.3 ms (loop 지연 54 ~ 56 ms) 의 SITL 에서 쓴다
#   M4c  M4 를 실기 torque 상한 0.1752 N m 로 묶은 값
SMC = {
    "O0": {"lambda": "[4,4,2]", "k": "[4,4,2]", "eta": "[1,1,0.05]", "phi": "[0.5,0.5,0.2]", "l": "5", "d_max": "[2,2,1.0]",
           "tau": "[0.1752,0.1752,0.10]"},
    "O4": {"lambda": "[3.5,3.5,2]", "k": "[3,3,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "3", "d_max": "[20,20,1.0]",
           "tau": "[0.5,0.5,0.10]"},
    "O10": {"lambda": "[3.5,3.5,2]", "k": "[2.5,2.5,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "3", "d_max": "[20,20,1.0]",
            "tau": "[0.5,0.5,0.10]"},
    "F": {"lambda": "[5,5,2]", "k": "[4,4,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "4", "d_max": "[20,20,1.0]",
          "tau": "[0.5,0.5,0.10]"},
    "L3": {"lambda": "[3,3,2]", "k": "[3,3,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "3", "d_max": "[20,20,1.0]",
           "tau": "[0.5,0.5,0.10]"},      # O4, O10, F 가 모두 안 될 때 쓰는 값
    # 선형 모델 (att_loop.py) 에서 실기에 맞춘 loop 지연 64 ms 로 고른 값. 튜닝 규칙 (극 3 ~ 5 rad/s, l <= lambda,
    # k_s = k + eta / phi 가 lambda 근처) 안에서 phase margin 약 28 deg 를 지키는 가장 빠른 묶음.
    # SITL 에서 64 ms 는 --delay-ms 21.3 --jitter-ms 1.5 --delay-max-ms 30 으로 만든다.
    "M4": {"lambda": "[4,4,2]", "k": "[3,3,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "3.5", "d_max": "[20,20,1.0]",
           "tau": "[0.5,0.5,0.10]"},
    "M5": {"lambda": "[4.5,4.5,2]", "k": "[3.5,3.5,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "4", "d_max": "[20,20,1.0]",
           "tau": "[0.5,0.5,0.10]"},
    # M4 에 실기 torque 상한 (config/field_caps.yaml 0.1752 N m) 을 그대로 둔 값: 상한을 올리지 않고 실기에서 날릴 때의 조건
    "M4c": {"lambda": "[4,4,2]", "k": "[3,3,2]", "eta": "[0.5,0.5,0.05]", "phi": "[0.5,0.5,0.2]", "l": "3.5", "d_max": "[20,20,1.0]",
            "tau": "[0.1752,0.1752,0.10]"},
}
POS = {"P0": "px4", "P1": "lqi", "P2": "mpc", "P3": "smc"}
# B, C 의 attack: 모든 기체에 sine, attack key 를 경로 길이 3/7 .. 5/7 구간에 자동으로 누른다 (w_max 1.0 m/s^2)
ATTACK = ["--atk", "all", "--kind", "sine", "--attack-key", "auto", "--set", "attack.w_max=1.0", "--set", "attack.gain=1.5"]


def smc_sets(name: str) -> list:
    c = SMC[name]
    return [x for kv in (f"attitude.smc.lambda={c['lambda']}", f"attitude.smc.k={c['k']}", f"attitude.smc.eta={c['eta']}",
                         f"attitude.smc.phi={c['phi']}", f"attitude.smc.dob.l={c['l']}", f"attitude.smc.dob.d_max={c['d_max']}",
                         f"attitude.limits.tau_body_max={c['tau']}") for x in ("--set", kv)]


def px4(params) -> list:
    return [x for kv in params for x in ("--px4-param", kv)]


def mag(mode: str) -> list:
    return {"air": ["--px4-param-air", "EKF2_MAG_TYPE=5"], "boot": ["--px4-param", "EKF2_MAG_TYPE=5"], "on": []}[mode]


def noise(scale) -> list:
    out = ["--sensor-noise", "real", "--sensor-noise-file", GPS5]
    return out + (["--sensor-noise-scale", f"{scale:g}"] if scale is not None else [])


def spec(name: str, a) -> tuple:
    """실험 이름 NAME 의 (runner 인자 목록, 출력 폴더 이름)."""
    twin = ["--start", "go", "--vehicle", "twin", "--lockstep", "off"]
    real = noise(a.scale) + px4(PX4_ATT + PX4_EKF) + mag(a.mag)
    delay = [] if a.delay_ms is None else ["--link-delay-ms", f"{a.delay_ms:g}"] + (
        ["--link-jitter-ms", f"{a.jitter_ms:g}"] if a.jitter_ms else []) + (
        ["--set", f"node.link_delay.max_ms={a.delay_max_ms:g}"] if a.delay_max_ms else [])
    dtag = "" if a.delay_ms is None else f"_d{a.delay_ms:g}" + (f"j{a.jitter_ms:g}" if a.jitter_ms else "")
    stag = "" if a.scale is None else f"_n{a.scale:g}".replace(".", "")
    if name in ("W0-3", "W0-4"):
        pos = "mpc" if name == "W0-3" else "px4"
        return (["--flight", "VU1", "--pos", pos, "--att", "px4"] + twin + ["--sensor-noise", "pegasus"] + px4(PX4_ATT),
                f"{name}_{pos}_px4_pegasus")
    if name == "W0-5":                                        # 1 대, 실기 조건
        return (["--flight", "VU1", "--pos", "mpc", "--att", "px4"] + twin + real, f"{name}_mpc_px4_real{stag}_mag{a.mag}")
    if name in ("W1-1", "W1-2"):
        if a.scale is None and name == "W1-2":
            a.scale = 1.0
            real = noise(a.scale) + px4(PX4_ATT + PX4_EKF) + mag(a.mag)
        return (["--flight", "VU", "--pos", "mpc", "--att", "px4"] + twin + real,
                f"{name}_mpc_px4_n{'05' if a.scale is None else f'{a.scale:g}'.replace('.', '')}")
    grp, _, k = name.partition("-")
    if grp in ("A", "B") and k in POS:
        pos = POS[k]
        return (["--flight", "VU", "--pos", pos, "--att", "px4"] + twin + real + (ATTACK if grp == "B" else []),
                f"{name}_{pos}_px4" + ("_sine" if grp == "B" else "") + stag)
    if grp == "C" and k in ("P1", "P2", "P3"):
        pos = POS[k]
        return (["--flight", "VU", "--pos", pos, "--att", "smc"] + twin + real + smc_sets(a.smc) + delay + ATTACK,
                f"{name}_{pos}_smc_sine_{a.smc}{dtag}{stag}")
    if name in ("C-T1", "C-T2h", "C-T4"):                    # hover 만: 1 대 (T1 = O0, T2h = --smc 값), 3 대 (T4)
        smc = "O0" if name == "C-T1" and a.smc_given is None else a.smc
        fl = "VU" if name == "C-T4" else "VU1"
        if a.att == "lqi":                                    # 설계값 그대로의 attitude LQI 로 같은 조건에서 hover
            return (["--flight", fl, "--pos", "mpc", "--att", "lqi", "--hover-only", f"{a.hover:g}"] + twin + real
                    + ["--set", f"attitude.limits.tau_body_max={SMC['M4']['tau']}"] + delay, f"{name}_mpc_lqi_hover{dtag}{stag}")
        return (["--flight", fl, "--pos", "mpc", "--att", "smc", "--hover-only", f"{a.hover:g}"] + twin + real + smc_sets(smc) + delay,
                f"{name}_mpc_smc_hover_{smc}{dtag}{stag}")
    if name == "P-T1":                                        # 1 대 hover, attitude PX4 (C-T1 / C-T2h 의 비교 기준)
        return (["--flight", "VU1", "--pos", "mpc", "--att", "px4", "--hover-only", f"{a.hover:g}"] + twin + real,
                f"{name}_mpc_px4_hover{stag}")
    if name in ("C-T2", "C-T3"):                              # VU1 1 대, B 와 같은 attack
        return (["--flight", "VU1", "--pos", "mpc", "--att", "smc"] + twin + real + smc_sets(a.smc) + delay + ATTACK,
                f"{name}_mpc_smc_sine_{a.smc}{dtag}{stag}")
    raise SystemExit(f"unknown run {name!r} (see --list)")


NAMES = ["W0-3", "W0-4", "W0-5", "W1-1", "W1-2"] + [f"{g}-{k}" for g in "AB" for k in POS] + ["P-T1", "C-T1", "C-T2h", "C-T2", "C-T3", "C-T4",
                                                                                         "C-P1", "C-P2", "C-P3"]


def clean(out: str) -> tuple:
    """(ok, why). ok = 모든 기체가 mission 을 시작했고, 멈춘 기체 (trip / abort / failure) 가 없고, 모든 node 가 0 으로 끝났다."""
    import glob
    import json
    try:
        m = json.load(open(os.path.join(out, "metrics.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return False, "no metrics.json (the run did not finish)"
    if any(c != 0 for c in (m.get("node_exit") or [1])):
        return False, f"node exit codes {m.get('node_exit')}"
    if m.get("diverged"):
        return False, f"diverged: {m.get('diverge_reason')}"
    for f in sorted(glob.glob(os.path.join(out, "uav[0-9]", "swarm.json"))):
        j = json.load(open(f, encoding="utf-8"))
        n = os.path.basename(os.path.dirname(f))
        if not j.get("started"):
            return False, f"{n} never started its mission"
        if j.get("trip") or j.get("aborted") or j.get("failed"):
            return False, f"{n} stopped: trip {j.get('trip')!r} aborted {j.get('aborted')!r} failed {j.get('failed')!r}"
    return True, ""


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="*", help="실험 이름. 여러 개면 차례로 날리고, clean 하게 끝나지 "
                                            "않은 run 에서 멈춘다")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--scale", type=float, default=None, help="--sensor-noise-scale (기본: runner 의 0.5)")
    ap.add_argument("--smc", default=None, choices=sorted(SMC), help="attitude SMC 값 묶음 (C run, 기본 O4. C-T1 은 따로 주지 않으면 O0)")
    ap.add_argument("--att", choices=("smc", "lqi"), default="smc",
                    help="hover run (C-T1, C-T2h, C-T4) 의 attitude 제어기. lqi = 설계값 그대로의 LQI (torque 상한은 M4 와 같음)")
    ap.add_argument("--delay-ms", type=float, default=None, help="node 가 thrust / torque 메시지마다 잡아 두는 link delay buffer [ms] (C run)")
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--delay-max-ms", type=float, default=0.0)
    ap.add_argument("--hover", type=float, default=20.0, help="hover 시간 [s] (P-T1, C-T1, C-T2h, C-T4)")
    ap.add_argument("--mag", choices=("air", "boot", "on"), default="air",
                    help="compass off (EKF2_MAG_TYPE=5) 시점: air = GO 전 공중에서 (기본), boot = 부팅부터 "
                         "(surrogate pilot 이 이륙하지 못한다), on = 끝까지 compass 사용")
    ap.add_argument("--trim", default=None, metavar="D | ROLL,PITCH",
                    help="모든 기체에 sine 꼴 trim torque 흔들림, 4 s 안에 움직이는 크기 [rad/s^2] (runner --trim-wander, 폴더 꼬리 _trimD)")
    ap.add_argument("--trim-file", default=None, metavar="CSV",
                    help="sine 대신 실기 trim 기록 (CSV) 을 재생 (runner --trim-wander-file, "
                         "폴더 꼬리 _trimR 또는 _trimRx<scale>)")
    ap.add_argument("--trim-scale", type=float, default=1.0)
    ap.add_argument("--tag", default="", help="출력 폴더 이름 꼬리")
    ap.add_argument("--no-analyze", action="store_true")
    a = ap.parse_args(argv)
    a.smc_given = a.smc
    a.smc = a.smc or "O4"
    if a.list or not a.name:
        for n in NAMES:
            args, folder = spec(n, argparse.Namespace(**vars(a)))
            print(f"{n:6s} {folder}")
        return 0
    rc = 0
    for name in a.name:
        args, folder = spec(name, argparse.Namespace(**vars(a)))
        if a.trim:                                            # 숫자가 하나면 roll, pitch 에 같은 크기
            tw = a.trim if "," in a.trim else f"{a.trim},{a.trim}"
            args = args + ["--trim-wander", tw]
            folder += "_trim" + a.trim.replace(",", "-")
        if a.trim_file:
            args = args + ["--trim-wander-file", a.trim_file, "--trim-wander-scale", f"{a.trim_scale:g}"]
            folder += "_trimR" + (f"x{a.trim_scale:g}" if a.trim_scale != 1.0 else "")
        out = os.path.join(OUT, folder + (f"_{a.tag}" if a.tag else ""))
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "run_isaac_swarm.py")] + args + extra + ["--out", out] + (["--dry"] if a.dry else [])
        print("[run_u] " + " ".join(shlex.quote(c) for c in cmd[1:]), flush=True)
        if not a.dry:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, "command.txt"), "w", encoding="utf-8") as f:
                f.write("python3 " + " ".join(shlex.quote(os.path.relpath(c, ROOT) if c.startswith(ROOT) else c) for c in cmd[1:]) + "\n")
        rc = subprocess.call(cmd, cwd=ROOT)
        if a.dry:
            continue
        if not a.no_analyze and os.path.exists(os.path.join(out, "multi.npz")):
            subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "u_flight", "analyze_run.py"), out], cwd=ROOT)
            subprocess.call([sys.executable, os.path.join(ROOT, "scripts", "u_flight", "plot_run.py"), out], cwd=ROOT)
        ok, why = clean(out)
        print(f"[run_u] {name}: {'CLEAN' if ok else 'NOT CLEAN -- ' + why}  ({out})", flush=True)
        if not ok:
            if len(a.name) > 1:
                print(f"[run_u] chain stopped at {name} (the runs after it were not flown: {a.name[a.name.index(name) + 1:]})", flush=True)
            return rc or 4
    return rc


if __name__ == "__main__":
    sys.exit(main())
