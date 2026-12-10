"""U 자 비행 VU / VU1 과 그 비행에 쓰는 부분을 확인한다.

  reference/room.py room_u          hover 점에서 앞 9 m, 오른쪽 6 m, 뒤 9 m. 공격은 길이의 3/7 .. 5/7 구간
  scripts/field/node_cmd.py         -pos px4 (PX4 position PID, attitude 도 언제나 PX4), -att px4, U 자용 -len / -s
  scripts/run_isaac_swarm.py        --vehicle twin, --lockstep, --attack-key auto, --hover-only, --link-delay-ms, --set 순서
  flight/link_delay.py              Jetson - FC link 지연을 SITL 에 넣는다 (기체마다 따로 draw)
  ros2_pegasus_isaac/node_core.py   px4 baseline: position + velocity 만 보내고, 공격은 acceleration feed-forward 에 싣는다
  config/experiments/sensor_noise_gps5hz.yaml   GNSS 를 5 Hz 로 바꾼 real profile
"""
import math
import os
import shlex
import sys

import numpy as np
import pytest

from common.params import load_profile
from tests.test_multi_node import STUB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P3 = os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml")
P1 = os.path.join(ROOT, "config", "profiles", "sitl_swarm1_local45.yaml")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))


# ------------------------------------------------------------------ 경로
def test_u_path_points_speeds_and_ends():
    from reference.room import CORNER_SPEED, SQUARE_SPEED, room_sets, u_cfg, u_points
    from reference.waypoint import Waypoint
    assert u_points(9.0, 6.0) == [[0.0, 0.0], [9.0, 0.0], [9.0, 6.0], [0.0, 6.0]]      # 앞, 오른쪽, 뒤
    c = u_cfg()
    assert (c["corner_r"], c["blend"], c["speed"], c["corner_speed"]) == (0.8, 0.5, SQUARE_SPEED, CORNER_SPEED)
    tr = Waypoint(c)
    tr.start(np.array([1.0, -2.0, -2.1]), 0.0)
    T = tr.duration()
    r0, r1 = tr.ref(0.0), tr.ref(T)
    assert np.allclose(r0.p, [1.0, -2.0, -2.1]) and np.allclose(r0.v, 0.0, atol=1e-9)        # hover 점에서 정지 상태로 시작
    assert np.allclose(r1.p, [1.0, 4.0, -2.1], atol=1e-6) and np.allclose(r1.v, 0.0, atol=1e-9)   # 오른쪽 6 m 에서 정지 상태로 끝
    assert np.allclose(tr.end_point(), [1.0, 4.0, -2.1], atol=1e-6)
    assert 23.0 < tr.plen < 24.0 and 20.0 < T < 30.0                         # 9 + 6 + 9 m 보다 조금 짧다, 약 20-25 s
    ts = np.arange(0.0, T, 0.02)
    P = np.array([tr.ref(t).p for t in ts]) - np.array([1.0, -2.0, -2.1])
    V = np.array([np.linalg.norm(tr.ref(t).v) for t in ts])
    assert V.max() <= SQUARE_SPEED + 0.02 and np.allclose(P[:, 2], 0.0)       # 직선 구간 1.5 m/s, 수평
    assert P[:, 0].max() <= 9.0 + 1e-6 and P[:, 1].max() <= 6.0 + 1e-6 and P.min() >= -1e-6
    for corner in ((9.0, 0.0), (9.0, 6.0)):                                   # 두 모서리에서 0.5 m/s
        near = np.linalg.norm(P[:, :2] - np.array(corner), axis=1) < 0.6
        assert near.any() and V[near].max() <= CORNER_SPEED + 0.03
    A = np.array([np.linalg.norm(tr.ref(t).a) for t in ts])
    assert A.max() < 1.6                                                      # 경로 방향 ACCEL 1.0 + 모서리 회전
    sets = room_sets("room_u")
    assert "multi.swarm.centre=hover" in sets and "multi.swarm.heading=hover" in sets
    assert "trajectory.waypoint.points=[[0.0,0.0],[9.0,0.0],[9.0,6.0],[0.0,6.0]]" in sets
    assert "trajectory.waypoint.points=[[0.0,0.0],[7.0,0.0],[7.0,5.0],[0.0,5.0]]" in room_sets("room_u", length=7.0, side=5.0)
    with pytest.raises(ValueError):
        room_sets("room_u", laps=2)
    with pytest.raises(ValueError):
        u_points(9.0, 0.0)


def test_u_attack_window_is_three_to_five_sevenths_of_the_length():
    from node_cmd import path_sets
    from reference.room import u_attack_window, u_cfg
    from reference.waypoint import Waypoint
    t_on, t_off, L = u_attack_window()
    tr = Waypoint(u_cfg())
    tr.start(np.zeros(3), 0.0)
    assert abs(L - tr.plen) < 1e-9
    ts = np.arange(0.0, tr.duration() + 1e-9, 0.001)
    sp = np.array([np.linalg.norm(tr.ref(t).v) for t in ts])
    s = np.concatenate([[0.0], np.cumsum(0.5 * (sp[1:] + sp[:-1]) * 0.001)])            # reference 가 지나간 호 길이
    assert abs(np.interp(t_on, ts, s) - 3.0 / 7.0 * L) < 0.02
    assert abs(np.interp(t_off, ts, s) - 5.0 / 7.0 * L) < 0.02
    p_on, p_off = tr.ref(t_on).p, tr.ref(t_off).p
    assert abs(p_on[0] - 9.0) < 1e-6 and 1.0 < p_on[1] < 1.7        # on: 옆 방향 구간, 첫 모서리를 조금 지난 곳
    assert abs(p_off[1] - 6.0) < 1e-6 and 6.3 < p_off[0] < 7.3      # off: 돌아오는 구간, 두 번째 모서리를 지난 곳
    assert t_off - t_on < 60.0                                       # attack.rc.max_s 안 (switch-on 한 번)
    sets, cap, win = path_sets("room_u")
    assert win == (round(t_on, 2), round(t_off, 2)) and cap == round(tr.duration() + 8.0)
    a, b, _ = u_attack_window(lo=0.0, hi=1.0)
    assert a == 0.0 and abs(b - tr.duration()) < 1e-6
    with pytest.raises(ValueError):
        u_attack_window(lo=0.6, hi=0.5)


@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_vu_formation_keeps_its_distance_and_turns_with_the_noses():
    """VU = U 자 경로 위의 VS 세로 대형: 세 자리가 내내 min_sep 0.8 m 이상 떨어져 있고, 대형 중심이 hover 무게중심에서 시작해
    머리 방향으로 앞 9 m, 오른쪽 6 m, 뒤 9 m 를 가는지 확인한다."""
    from node_cmd import flight_sets, resolve
    from ros2_pegasus_isaac.swarm_core import SwarmBoard
    f = resolve("VU")
    assert (f["uavs"], f["layout"], f["size"], f["height"], f["laps"], f["path"]) == (3, "stack", 0.8, 2.1, 1, "room_u")
    cfg = load_profile(P3, flight_sets(f, True))
    assert cfg["multi"]["swarm"]["min_sep_m"] == 0.8
    hover = np.array([2.0, -1.0])
    for psi in (0.0, math.pi / 2):
        b = SwarmBoard(cfg, 0)
        assert b.set_centre(tuple(hover), psi)
        T = b.duration
        fwd, right = np.array([math.cos(psi), math.sin(psi)]), np.array([-math.sin(psi), math.cos(psi)])
        cen, dmin = [], np.inf
        for t in np.r_[np.arange(0.0, T, 0.1), T]:
            S = b.cref.W @ b.leaders(t)[0]
            cen.append(S[:, :2].mean(axis=0))
            dmin = min(dmin, min(np.linalg.norm(S[i] - S[j]) for i in range(3) for j in range(i + 1, 3)))
        cen = np.array(cen) - hover
        assert dmin >= 0.8 + 0.5                                         # 옆으로 1.6 m, 위 기체까지 1.7 m
        assert np.allclose(cen[0], 0.0, atol=1e-9)                       # hover 무게중심에서 시작
        assert np.allclose(cen[-1], 6.0 * right, atol=1e-6)              # 그 오른쪽 6 m 에서 끝
        assert abs((cen @ fwd).max() - 9.0) < 1e-6 and (cen @ fwd).min() > -1e-6
        assert abs((cen @ right).max() - 6.0) < 1e-6 and (cen @ right).min() > -1e-6
        assert -b.leaders(0.0)[0][:, 2].mean() == pytest.approx(2.1)       # 수평, 2.1 m 높이
        assert np.allclose(b.leaders(T)[0][:, 2], b.leaders(0.0)[0][:, 2])


# ------------------------------------------------------------------ 비행 표와 node 명령
def test_vu_choices_px4_position_goes_with_px4_attitude():
    from node_cmd import PX4_POS_SETS, build, resolve, run_name
    f = resolve("VU", "px4")
    assert (f["controller"], f["att"], f["_tag"]) == ("px4", "px4", ["attpx4"])
    assert run_name("VU", f, "1206") == "1206_VU_px4_attpx4"
    assert resolve("VU", "px4", att="px4")["att"] == "px4"
    with pytest.raises(ValueError):
        resolve("VU", "px4", att="smc")                                   # PX4 position 은 PX4 attitude 와만 쓴다
    f = resolve("VU", "mpc", att="px4", length=7.0, side=5.0)
    assert (f["controller"], f["att"], f["length"], f["side"], f["_tag"]) == ("mpc", "px4", 7.0, 5.0, ["s5", "L7", "attpx4"])
    assert resolve("VU", "smc")["att"] == "smc" and resolve("VU1")["uavs"] == 1
    with pytest.raises(ValueError):
        resolve("VU", laps=2)
    with pytest.raises(ValueError):
        resolve("VS", length=9.0)                                         # 직선 / U 자 비행에만
    with pytest.raises(ValueError):
        resolve("VL", side=6.0)

    def opts(cmd):
        return [cmd[i + 1] for i, x in enumerate(cmd) if x == "--set"], cmd[cmd.index("--controller") + 1]
    sets, ctrl = opts(build(1, "VU", sitl_out="/tmp/x", ctrl="px4"))
    assert ctrl == "lqi" and all(x in sets for x in PX4_POS_SETS) and "position.drag_ff.scale=1.0" in sets
    assert "wiring=C" not in sets and not any(x.startswith("att_controller=") for x in sets)
    sets, ctrl = opts(build(2, "VU", sitl_out="/tmp/x", ctrl="mpc", att="px4"))
    assert ctrl == "mpc" and "wiring=A" in sets and "position.drag_ff.scale=1.0" in sets and "wiring=C" not in sets
    sets, ctrl = opts(build(3, "VU", sitl_out="/tmp/x", ctrl="smc"))
    assert ctrl == "smc" and "wiring=C" in sets and "att_controller=smc" in sets
    for kw in ({"ctrl": "px4"}, {"ctrl": "mpc", "att": "px4"}):          # field 에서는 거부 (Isaac 에서만 쓴다)
        with pytest.raises(ValueError):
            build(1, "VU", **kw)
    assert build(1, "VU1", sitl_out="/tmp/x")[build(1, "VU1", sitl_out="/tmp/x").index("--profile") + 1].endswith("sitl_swarm1_local45.yaml")


# ------------------------------------------------------------------ Isaac 실행기 (dry run)
def _dry(capsys, *argv):
    import run_isaac_swarm
    assert run_isaac_swarm.main(list(argv) + ["--out", "/tmp/u_dry", "--dry"]) == 0
    out = {}
    for line in capsys.readouterr().out.splitlines():
        if "DRY  " in line:
            k, _, v = line.split("DRY  ", 1)[1].partition(":")
            out[k.strip()] = v.strip()
    return out


def _sets(node_line):
    tok = shlex.split(node_line)
    return [tok[i + 1] for i, x in enumerate(tok) if x == "--set"], tok[tok.index("--controller") + 1]


@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_runner_dry_the_eleven_combinations(capsys):
    """A (공격 없음) 와 B (모든 기체에 3/7 .. 5/7 구간 sine) 는 PX4 attitude 에 position px4 | lqi | mpc | smc,
    C = B 에 SMC + DOB attitude 와 link delay, position lqi | mpc | smc. 모두 twin 기체, lockstep 끔으로 명령이 맞는지 확인한다."""
    base = ["--flight", "VU", "--start", "go", "--vehicle", "twin", "--lockstep", "off", "--sensor-noise", "real",
            "--sensor-noise-file", os.path.join(ROOT, "config", "experiments", "sensor_noise_gps5hz.yaml"),
            "--px4-param", "EKF2_MAG_TYPE=5", "--px4-param", "MC_ROLL_P=6.5"]
    atk = ["--atk", "all", "--kind", "sine", "--attack-key", "auto", "--set", "attack.w_max=1.0", "--set", "attack.gain=1.5"]
    for pos in ("px4", "lqi", "mpc", "smc"):
        for tag, extra in (("A", []), ("B", atk)):
            d = _dry(capsys, *base, "--pos", pos, "--att", "px4", *extra)
            assert "--twin-mass 1.34" in d["sim"] and "--no-lockstep" in d["sim"] and "--sensor-noise real" in d["sim"]
            assert "sensor_noise_gps5hz.yaml" in d["sim"] and "--px4-domains 11,12,13" in d["sim"]
            assert "THR_MDL_FAC=0.78" in d["px4"] and "EKF2_MAG_TYPE=5" in d["px4"] and "MC_ROLL_P=6.5" in d["px4"]
            sets, ctrl = _sets(d["uav1"])
            assert ctrl == ("lqi" if pos == "px4" else pos)
            assert ("wiring=px4" in sets) == (pos == "px4") and "wiring=C" not in sets
            assert "position.drag_ff.scale=1.0" in sets and "multi.swarm.start=go" in sets
            cfg = load_profile(P3, sets)
            assert cfg["wiring"] == ("px4" if pos == "px4" else "A")
            assert cfg["trajectory"]["pattern"] == "waypoint" and cfg["multi"]["swarm"]["heading"] == "hover"
            assert bool(cfg["node"]["px4_baseline"]["attack"]) == (pos == "px4")
            assert cfg["node"]["px4_baseline"]["acc_ff"] is (pos != "px4")
            if tag == "A":
                assert cfg["attack"]["enabled"] is False and "--auto-attack" not in d["ground"]
            else:                                           # 명령 줄의 상한이 field block 의 0.5 / 0.4 보다 우선한다
                assert cfg["attack"]["enabled"] and cfg["attack"]["w_max"] == 1.0 and cfg["attack"]["gain"] == 1.5
                assert cfg["attack"]["trigger"] == "rc" and cfg["attack"]["rc"]["source"] == "ground"
                assert cfg["multi"]["attack_uavs"] == "all"
                assert "--auto-attack 11.25,21.02 --attack-kind sine --attack-uavs all" in d["ground"]
    for pos in ("lqi", "mpc", "smc"):
        d = _dry(capsys, *base, "--pos", pos, "--att", "smc", "--link-delay-ms", "8", "--link-jitter-ms", "2", *atk,
                 "--set", "attitude.smc.dob.d_max=[20,20,1.0]")
        sets, ctrl = _sets(d["uav3"])
        cfg = load_profile(P3, sets)
        assert ctrl == pos and cfg["wiring"] == "C" and cfg["att_controller"] == "smc"
        assert cfg["node"]["link_delay"]["ms"] == 8 and cfg["node"]["link_delay"]["jitter_ms"] == 2
        assert cfg["attitude"]["smc"]["dob"]["d_max"] == [20, 20, 1.0] and cfg["attack"]["w_max"] == 1.0
        assert "--no-lockstep" in d["sim"] and "--twin-mass 1.34" in d["sim"]


@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_runner_dry_refusals_defaults_and_hover_only(capsys):
    import run_isaac_swarm
    for bad in (["--flight", "VU", "--pos", "px4", "--att", "smc"],                 # PX4 position 은 PX4 attitude 와만
                ["--flight", "VU", "--pos", "mpc", "--att", "smc", "--vehicle", "stock"],
                ["--flight", "VU", "--pos", "mpc", "--att", "px4", "--link-delay-ms", "8"],
                ["--flight", "VU", "--pos", "mpc", "--att", "smc", "--link-jitter-ms", "2"],
                ["--flight", "VU", "--pos", "mpc", "--att", "smc", "--lockstep", "on"],
                ["--flight", "VU1", "--pos", "mpc", "--att", "smc", "--hover-only", "20", "--attack-key", "auto"]):
        with pytest.raises(SystemExit):
            run_isaac_swarm.main(bad + ["--dry"])
        capsys.readouterr()
    d = _dry(capsys, "--flight", "VS", "--pos", "lqi", "--att", "px4")               # --vehicle 기본: stock Iris,
    assert "--twin-mass" not in d["sim"] and "--no-lockstep" not in d["sim"]        # lockstep 켬, twin PX4 parameter 없음
    assert "THR_MDL_FAC" not in d["px4"] and "position.drag_ff.scale=1.0" not in _sets(d["uav1"])[0]
    d = _dry(capsys, "--flight", "VS", "--pos", "lqi")                               # 비행의 attitude 가 smc 면 twin
    assert "--twin-mass 1.34" in d["sim"] and "--no-lockstep" in d["sim"] and "wiring=C" in _sets(d["uav1"])[0]
    # hover only: 경로 대신 S 초 hover, 1 대 또는 3 대, 모든 기체에 지연
    for flight, prof, n in (("VU1", P1, 1), ("VU", P3, 3)):
        d = _dry(capsys, "--flight", flight, "--start", "go", "--pos", "mpc", "--att", "smc", "--hover-only", "20",
                 "--link-delay-ms", "9")
        for k in range(n):
            sets, _ = _sets(d[f"uav{k + 1}"])
            cfg = load_profile(prof, sets)
            assert cfg["trajectory"]["pattern"] == "hover" and cfg["trajectory"]["hover"]["duration"] == 20
            assert cfg["sim"]["duration"] == 28 and cfg["node"]["link_delay"]["ms"] == 9
            assert not any(x.startswith("trajectory.waypoint.") for x in sets)
            assert cfg["attack"]["enabled"] is False


def test_runner_sets_px4_parameters_in_the_air(capsys, monkeypatch):
    """--px4-param-air (이륙 뒤 compass 끄기): dry run 에 보이고, 형식이 틀리거나 사람 조종사면 거부하며, helper 가
    instance 와 parameter 마다 PX4 자체 client 를 한 번씩 부르고 실패한 것을 알리는지 확인한다."""
    import run_isaac_swarm
    d = _dry(capsys, "--flight", "VU1", "--start", "go", "--pos", "mpc", "--att", "px4", "--vehicle", "twin",
             "--px4-param-air", "EKF2_MAG_TYPE=5")
    assert d["px4 in the air (every vehicle in OFFBOARD)"] == "EKF2_MAG_TYPE=5" and "EKF2_MAG_TYPE" not in d["px4"]
    for bad in (["--px4-param-air", "EKF2_MAG_TYPE"], ["--px4-param-air", "EKF2_MAG_TYPE=5", "--pilot", "human"]):
        with pytest.raises(SystemExit):
            run_isaac_swarm.main(["--flight", "VU1", "--pos", "mpc", "--att", "px4"] + bad + ["--dry"])
        capsys.readouterr()
    calls, said = [], []

    class R:
        def __init__(self, rc):
            self.returncode, self.stdout, self.stderr = rc, "", "no such parameter" if rc else ""
    monkeypatch.setattr(run_isaac_swarm, "px4_instances", lambda sid: [("/x/bin/px4-param", "0"), ("/x/bin/px4-param", "2")])
    monkeypatch.setattr(run_isaac_swarm.subprocess, "run",
                        lambda cmd, **kw: (calls.append(cmd), R(1 if cmd[4] == "NOPE" else 0))[1])
    done = run_isaac_swarm.px4_param_set(123, {"EKF2_MAG_TYPE": 5, "NOPE": 1}, said.append)
    assert calls == [["/x/bin/px4-param", "--instance", i, "set", k, v] for i in ("0", "2")
                     for k, v in (("EKF2_MAG_TYPE", "5"), ("NOPE", "1"))]
    assert done == [(0, "EKF2_MAG_TYPE", "5", True), (0, "NOPE", "1", False), (2, "EKF2_MAG_TYPE", "5", True), (2, "NOPE", "1", False)]
    assert len(said) == 2 and "FAILED" in said[0]


@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_named_runs_build_a_command_the_runner_accepts(capsys, tmp_path):
    """scripts/u_flight/run_u.py: 이름 붙은 run (W0 .. C) 이 모두 Isaac 실행기가 받는 명령 줄인지 확인한다. 실조건 run 은 compass 를
    공중에서 끄고 (boot 부터 끄면 surrogate pilot 이 이륙하지 못한다), C run 은 후보 설정과 link delay 를 싣고,
    깨끗하게 날지 못한 run 은 연쇄 실행을 멈춘다."""
    import argparse
    import json
    sys.path.insert(0, os.path.join(ROOT, "scripts", "u_flight"))
    import run_isaac_swarm
    import run_u
    base = dict(scale=None, smc="O4", smc_given=None, delay_ms=7.0, jitter_ms=1.3, delay_max_ms=16.5, hover=20.0, mag="air", tag="", att="smc")
    seen = set()
    for name in run_u.NAMES:
        args, folder = run_u.spec(name, argparse.Namespace(**base))
        assert folder.startswith(name + "_") and folder not in seen
        seen.add(folder)
        assert run_isaac_swarm.main(args + ["--out", str(tmp_path / folder), "--dry"]) == 0
        out = capsys.readouterr().out
        real = name not in ("W0-3", "W0-4")
        assert ("px4 in the air (every vehicle in OFFBOARD): EKF2_MAG_TYPE=5" in out) == real
        assert "--px4-param EKF2_MAG_TYPE=5" not in " ".join(args)
        assert ("sensor_noise_gps5hz.yaml" in out) == real and "--twin-mass 1.34" in out and "--no-lockstep" in out
        if name.startswith("C-"):
            assert "node.link_delay.ms=7" in out and "attitude.smc.dob.d_max=" in out and "wiring=C" in out
            assert ("trajectory.pattern=hover" in out) == (name in ("C-T1", "C-T2h", "C-T4"))
        if name.startswith("B-") or name in ("C-T2", "C-T3", "C-P1", "C-P2", "C-P3"):
            assert "--auto-attack 11.25,21.02 --attack-kind sine --attack-uavs all" in out
    assert "O0" in run_u.spec("C-T1", argparse.Namespace(**base))[1]           # C-T1 = 실기에서 날린 값 (O0)
    assert run_u.spec("W1-2", argparse.Namespace(**base))[1].endswith("_n1")   # 두 번째 noise 맞춤: scale 1.0
    assert run_u.mag("boot") == ["--px4-param", "EKF2_MAG_TYPE=5"] and run_u.mag("on") == []
    # 깨끗한 run: 모든 node exit 0, 모든 기체 출발, trip 없음
    d = tmp_path / "run"
    (d / "uav1").mkdir(parents=True)
    assert run_u.clean(str(d)) == (False, "no metrics.json (the run did not finish)")
    (d / "metrics.json").write_text(json.dumps({"node_exit": [0]}))
    (d / "uav1" / "swarm.json").write_text(json.dumps({"started": True, "trip": "", "aborted": False, "failed": False}))
    assert run_u.clean(str(d)) == (True, "")
    (d / "uav1" / "swarm.json").write_text(json.dumps({"started": True, "trip": "safety: tilt 15 deg"}))
    assert run_u.clean(str(d))[0] is False and "tilt 15 deg" in run_u.clean(str(d))[1]
    (d / "uav1" / "swarm.json").write_text(json.dumps({"started": False, "trip": ""}))
    assert "never started" in run_u.clean(str(d))[1]
    (d / "metrics.json").write_text(json.dumps({"node_exit": [3]}))
    assert "node exit codes" in run_u.clean(str(d))[1]


# ------------------------------------------------------------------ GNSS 5 Hz 실험 file
def test_gps_5hz_experiment_file_differs_only_in_the_gnss_rate():
    import yaml
    a = open(os.path.join(ROOT, "config", "sensor_noise.yaml"), encoding="utf-8").read().split("\n")
    b = open(os.path.join(ROOT, "config", "experiments", "sensor_noise_gps5hz.yaml"), encoding="utf-8").read().split("\n")
    b = [x for x in b if not x.startswith("# Use with:") and not x.startswith("# Rebuild / check:")]
    assert len(a) == len(b)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    assert len(diff) == 2 and all("value: 8.0" in x and "value: 5.0" in y and "rate_hz" in y for x, y in diff)   # 두 `real:` block 모두
    y0 = yaml.safe_load("\n".join(a))["profiles"]["real"]["sitl"]
    y1 = yaml.safe_load("\n".join(b))["profiles"]["real"]["sitl"]
    assert y0["gps"]["rate_hz"]["value"] == 8.0 and y1["gps"]["rate_hz"]["value"] == 5.0
    y1["gps"]["rate_hz"] = y0["gps"]["rate_hz"]
    assert y0 == y1


# ------------------------------------------------------------------ link delay
def test_link_delay_holds_keeps_the_order_and_drops_on_clear():
    from flight.link_delay import LinkDelay
    now = [0.0]
    got = []
    d = LinkDelay({"ms": 12.0}, lambda *a: got.append((round(now[0], 4), a)), now_fn=lambda: now[0], thread=False)
    assert d.enabled and d._thread is None
    for k in range(5):                               # 10 ms 마다 message 하나
        now[0] = 0.010 * k
        d.push(k)
        d.drain()
    assert [a[0] for _, a in got] == [0, 1, 2]       # push + 12 ms 이후 첫 tick 에서 보낸다
    assert [t for t, _ in got] == [0.02, 0.03, 0.04]
    now[0] = 0.0419                                  # message 3 (30 ms 에 push) 은 42 ms 에 보낼 때가 된다
    assert d.drain() == 0
    now[0] = 0.0421
    assert d.drain() == 1 and d.pending() == 1
    assert d.clear() == 1 and d.pending() == 0 and d.n_dropped == 1
    now[0] = 1.0
    assert d.drain() == 0 and d.n_sent == 4
    st = d.stats()
    assert st["sent"] == 4 and st["dropped"] == 1 and st["hold_ms_p50"] == pytest.approx(20.0, abs=0.2)
    off = LinkDelay({"ms": 0.0, "jitter_ms": 0.0}, lambda *a: None, thread=False)
    assert not off.enabled
    with pytest.raises(ValueError):
        LinkDelay({"ms": -1.0}, lambda *a: None, thread=False)
    with pytest.raises(ValueError):
        LinkDelay({"ms": 10.0, "max_ms": 5.0}, lambda *a: None, thread=False)


def test_link_delay_jitter_is_seeded_capped_and_never_reorders():
    from flight.link_delay import LinkDelay
    mk = lambda seed: LinkDelay({"ms": 10.0, "jitter_ms": 2.0, "max_ms": 21.5, "seed": seed}, lambda *a: None, thread=False)  # noqa: E731
    a, b, c = [np.array([d.draw() for _ in range(4000)]) for d in (mk(0), mk(0), mk(1))]
    assert np.array_equal(a, b) and not np.array_equal(a, c)              # seed 가 같으면 draw 가 같고, 다르면 다르다
    assert a.min() >= 10.0 and a.max() <= 21.5
    assert abs(np.median(a) - (10.0 + 0.674 * 2.0)) < 0.15                # half-normal: median 0.67 x, p95 1.96 x
    assert abs(np.percentile(a, 95) - (10.0 + 1.96 * 2.0)) < 0.3
    now = [0.0]
    got = []
    d = LinkDelay({"ms": 5.0, "jitter_ms": 8.0, "seed": 3}, lambda k: got.append(k), now_fn=lambda: now[0], thread=False)
    for k in range(200):                                                   # 1 ms 간격, 추가 지연은 수십 ms 까지
        now[0] = 0.001 * k
        d.push(k)
        d.drain()
    now[0] = 10.0
    d.drain()
    assert got == list(range(200))                                         # 뒤 message 가 앞 message 를 앞지르지 않는다


def test_link_delay_thread_sends_on_time():
    import time

    from flight.link_delay import LinkDelay
    got = []
    d = LinkDelay({"ms": 12.0}, lambda k, t0: got.append((k, 1e3 * (time.monotonic() - t0))))
    try:
        for k in range(20):
            d.push(k, time.monotonic())
            time.sleep(0.01)
        time.sleep(0.05)
    finally:
        d.close()
    assert [k for k, _ in got] == list(range(20))
    held = np.array([h for _, h in got])
    assert held.min() >= 12.0 and np.median(held) < 14.0                    # 12 ms 유지, 그 뒤 약 1 ms 안에 보냄


# ------------------------------------------------------------------ node: 기체별 지연, PX4 position + 공격
@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_node_delays_the_torque_on_every_vehicle_with_its_own_seed(tmp_path):
    """wiring C 에 node.link_delay: 각 기체의 thrust / torque 가 자기 delay line (seed + 기체 번호) 을 지나고, 일찍 보내는 것이 없으며,
    비행은 그대로 돌고, hold 에서는 대기 중인 것을 버리는지 확인한다."""
    from run_isaac_swarm import WIRING_C_SETS
    from tests.test_swarm import fly_swarm
    sets = WIRING_C_SETS("lqi") + ["node.link_delay.ms=12", "node.link_delay.jitter_ms=1.5", "node.link_delay.seed=40",
                                   "node.link_delay.thread=false", "node.safety.stale_att_s=1.0"]
    # OFFBOARD 뒤 7.5 s 에 wiring C 로 넘기고 profile 의 모이기를 거쳐 mission 은 약 17 s 에 시작한다
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path, sets=sets, t_end=22.0, profile=P3)
    assert all(c.board.started for c in cores)
    assert not any(c.core.fsm.safety_trip for c in cores), [c.core.fsm.reason for c in cores]
    assert [c.core.tq_delay.seed for c in cores] == [40, 41, 42]            # 기체마다 따로 draw
    for c, m in zip(cores, mets):
        st = m["summary"]["link_delay"]
        assert st["ms"] == 12 and st["sent"] > 300
        assert 19.9 <= st["hold_ms_p50"] <= 20.1                           # 12 ms 이상 (13.x ms 까지) 유지 -> 다음 10 ms tick (여기서는 thread 없음)
        assert st["hold_ms_max"] <= 30.1
    off, *_ = fly_swarm(tmp_path / "off", sets=WIRING_C_SETS("lqi") + ["node.safety.stale_att_s=1.0"], t_end=9.0, profile=P3)
    assert all(c.core.tq_delay is None for c in off)                        # 기본: delay line 없음


def test_link_delay_and_px4_attack_are_refused_in_field_mode(tmp_path):
    from ros2_pegasus_isaac.node_core import NodeCore
    prof = os.path.join(ROOT, "config", "profiles", "field_A_track.yaml")
    for sets in (["node.link_delay.ms=12"], ["wiring=px4", "node.px4_baseline.attack=true"]):
        cfg = load_profile(prof, sets)
        with pytest.raises(PermissionError):
            NodeCore(cfg, "field", object(), str(tmp_path))


@pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")
def test_px4_position_flies_the_containment_reference_and_takes_the_attack(tmp_path):
    """-pos px4: node 가 containment reference (position + velocity, acceleration 없음) 를 PX4 position controller 에 넘기고,
    지상 공격은 그 setpoint 의 acceleration feed-forward 에 실려 다른 제어기처럼 (w, on) 으로 기록되며,
    공격이 없으면 acceleration 칸이 비어 있는지 확인한다."""
    from node_cmd import PX4_POS_SETS
    from tests.test_swarm import _ground, fly_swarm
    g, _ = _ground()
    sets = PX4_POS_SETS + ["multi.swarm.start=go", "attack.enabled=true", "attack.profile=sine", "attack.trigger=rc",
                           "attack.rc.source=ground", "attack.w_max=1.0", "attack.gain=1.5", "multi.attack_uavs=all"]
    seen = {"off": [], "on": []}

    def watch(t, cores):
        for c, f in zip(cores, [c.core.link for c in cores]):
            if c.board.started and f.offboard_sp is not None and f.offboard_sp.kind == "pos" and c.core.fsm.tracking:
                on = bool(c.core.last_out.atk.on)
                seen["on" if on else "off"].append((f.offboard_sp.a_ff, f.offboard_sp.v_sp, np.asarray(c.core.last_out.atk.w)))
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path, sets=sets, t_end=11.0, ground=g, auto_go=1.0,
                                                       cmds=[(7.0, "atk_on"), (9.0, "atk_off")], on_tick=watch)
    assert all(c.board.started for c in cores) and not any(c.core.fsm.safety_trip for c in cores)
    assert all(c.core.fsm.ctrl_mode in ("px4",) or c.core.fsm.phase.name != "TRACK" for c in cores)
    assert set(k for f in fakes for k in f.kinds) == {"pos"}                # 언제나 position setpoint 만
    assert seen["off"] and all(a is None and v is not None for a, v, _ in seen["off"])   # position + velocity 만
    assert seen["on"] and all(a is not None and np.allclose(a, w) and np.linalg.norm(w) <= 1.0 + 1e-9
                              for a, _, w in seen["on"])                    # 공격이 곧 acceleration 칸이다
    assert max(np.linalg.norm(w) for _, _, w in seen["on"]) > 0.3
    for c in cores:                                                         # 다른 제어기처럼 기체 기록에
        on = np.asarray(c.rec["on"], bool)
        w = np.asarray(c.rec["w"], float)
        assert on.any() and not on[-1] and np.allclose(w[~on], 0.0) and np.abs(w[on]).max() > 0.3


def test_ground_presses_the_attack_key_at_the_mission_time_not_at_the_table_refresh():
    """자동 공격 키를 table 갱신 (terminal 없이 2 s 마다) 에 묶으면 공격이 run 마다 0.5-1.5 s 늦게 들어간다.
    GroundCore 가 마지막 message 의 나이만큼 앞으로 민 기체 mission time 으로 20 ms 마다 판단하는지 확인한다."""
    from ros2_pegasus_isaac.swarm_core import PHASE_CODE, pack
    from ros2_pegasus_isaac.swarm_ground import GroundCore
    t = [0.0]
    g = GroundCore(load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), []), now_fn=lambda: t[0])
    g.attack_kind, g.attack_uavs = "sine", "all"
    win = (11.25, 21.02)
    seq = [0]

    def hear(mission_t, started=True):
        for k in (1, 2, 3):
            seq[0] += 1
            g.on_state(pack(uav=k, seq=seq[0], phase=PHASE_CODE["TRACK"], ready=1, valid=1, started=1 if started else 0,
                            mission_t=mission_t, px=0.0, py=float(k), pz=-2.0, vx=0.0, vy=0.0, vz=0.0), rx=t[0])

    assert g.mission_time() == -1.0 and g.auto_attack(win) is None            # 아무도 안 들림
    hear(-1.0, started=False)
    assert g.auto_attack(win) is None and not g.attack_on                      # 출발 전
    t[0] = 100.0
    hear(11.20)
    assert g.auto_attack(win) is None                                          # 50 ms 이름
    t[0] = 100.04                                                              # 새 message 없음: clock 은 계속 간다
    assert abs(g.mission_time() - 11.24) < 1e-9 and g.auto_attack(win) is None
    t[0] = 100.06
    text = g.auto_attack(win)
    assert text is not None and text.startswith("atk_on ") and text.endswith(" sine all") and g.attack_on
    assert g.auto_attack(win) is None                                          # 한 번만
    t[0] = 109.0
    hear(20.99)
    assert g.auto_attack(win) is None
    t[0] = 109.04
    text = g.auto_attack(win)
    assert text is not None and text.startswith("atk_off ") and not g.attack_on
    t[0] = 112.0
    hear(24.0)
    assert g.auto_attack(win) is None and g.auto_attack(()) is None            # 창을 지나면 꺼진 채로
    # 조용한 기체는 끝없이 앞으로 밀지 않는다 (stale_s). 끊긴 link 가 혼자 키를 누를 수 없다
    g2 = GroundCore(load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), []), now_fn=lambda: t[0])
    t[0] = 200.0
    g2.on_state(pack(uav=1, seq=1, phase=PHASE_CODE["TRACK"], ready=1, valid=1, started=1, mission_t=5.0,
                     px=0.0, py=0.0, pz=-2.0, vx=0.0, vy=0.0, vz=0.0), rx=t[0])
    t[0] = 260.0
    assert g2.mission_time() == pytest.approx(5.0 + float(g2.sw["stale_s"])) and g2.auto_attack(win) is None
