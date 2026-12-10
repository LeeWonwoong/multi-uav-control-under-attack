"""Isaac 리허설과 실기 비행을 같은 절차로 돌리는 script (scripts/field/uav_up.sh, ground.sh, node_cmd.py) 를 확인한다.

비행 표 (config/field_flights.yaml) 가 유일한 기준이다: Jetson, 지상 노트북, 리허설이 같은 제어기, 공격 대상, 궤적으로 날아야 하고,
field node 는 bench 점검 뒤에만 wiring C 를 받는다."""
import math
import os
import re
import subprocess
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
import node_cmd  # noqa: E402

FLIGHTS = yaml.safe_load(open(os.path.join(ROOT, "config", "field_flights.yaml"), encoding="utf-8"))


def args(cmd):
    sets = [cmd[k + 1] for k, x in enumerate(cmd) if x == "--set"]
    opt = {cmd[k]: cmd[k + 1] for k in range(len(cmd) - 1) if cmd[k].startswith("--") and cmd[k] != "--set"}
    return opt, sets


def test_every_flight_builds_for_its_vehicles_and_refuses_others():
    for name, f in FLIGHTS.items():
        for n in range(1, f["uavs"] + 1):
            for sitl in (None, "/tmp/rehearsal"):
                opt, sets = args(node_cmd.build(n, name, sitl, date="1204"))
                assert opt["--uav"] == str(n) and opt["--controller"] == f["controller"]
                assert f"att_controller={f['att']}" in sets
                assert opt["--profile"].endswith(("swarm1.yaml", "swarm1_local45.yaml") if f["uavs"] == 1 else ("swarm3.yaml", "swarm3_local45.yaml"))
        with pytest.raises(ValueError):
            node_cmd.build(f["uavs"] + 1, name)
    with pytest.raises(ValueError):
        node_cmd.build(1, "M9")


def test_field_node_gets_wiring_c_only_after_the_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(node_cmd, "C_OK", str(tmp_path / ".uav_field_c_ok"))
    opt, sets = args(node_cmd.build(2, "M3", date="1204"))
    assert opt["--mode"] == "field" and "wiring=C" in sets and "field_c_allowed=true" not in sets
    assert opt["--out"] == os.path.join("results", "field", "1204_M3_mpc", "uav2")
    (tmp_path / ".uav_field_c_ok").write_text("")
    opt, sets = args(node_cmd.build(2, "M3", date="1204"))
    assert "field_c_allowed=true" in sets


def test_rehearsal_node_matches_the_field_flight_on_the_twin():
    _, field = args(node_cmd.build(1, "M7", date="1204"))
    opt, sitl = args(node_cmd.build(1, "M7", "/tmp/r"))
    assert opt["--mode"] == "sitl" and opt["--pilot"] == "human" and opt["--out"] == "/tmp/r/uav1"
    assert "multi.attack_uavs=all" in field and "multi.attack_uavs=all" in sitl
    for s in ("multi.swarm.start=go", "multi.swarm.frame=spawn", "position.drag_ff.scale=1.0", "attack.rc.source=ground",
              "attack.w_max=0.5", "attack.gain=0.4"):
        assert s in sitl, s
    assert not any(s.startswith("field_c_allowed") for s in sitl)
    _, one = args(node_cmd.build(1, "S2", "/tmp/r"))
    assert "multi.swarm.frame=start" in one


def test_the_rehearsal_profiles_fly_the_field_trajectory_and_layout():
    from common.params import load_profile
    for a, b in (("field_swarm1.yaml", "sitl_swarm1_local45.yaml"), ("field_swarm3.yaml", "sitl_swarm3_local45.yaml")):
        f = load_profile(os.path.join(ROOT, "config", "profiles", a))
        s = load_profile(os.path.join(ROOT, "config", "profiles", b))
        assert f["trajectory"]["pattern"] == s["trajectory"]["pattern"]
        key = f["trajectory"]["pattern"] if f["trajectory"]["pattern"] != "helix" else "circle"
        assert f["trajectory"].get(key) == s["trajectory"].get(key)
        assert f["multi"].get("attack_phase_deg") == s["multi"].get("attack_phase_deg")


def test_shell_scripts_parse():
    for sh in ("uav_up.sh", "ground.sh", "fetch.sh"):
        r = subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "field", sh)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


def test_laptop_picture_from_the_ground_record(tmp_path):
    """plot_ground.py 가 지상 도구의 ground_states.csv 만으로 비행 그림을 그리는지 확인한다 (Jetson 에서 복사 없음)."""
    from ros2_pegasus_isaac.swarm_core import FIELDS
    import numpy as np
    d = tmp_path / "ground"
    d.mkdir()
    rows = []
    for k, t in enumerate(np.arange(0.0, 12.0, 0.02)):
        for i in range(3):
            m = dict.fromkeys(FIELDS, 0.0)
            m.update(ver=1, uav=i + 1, seq=k, phase=2, ready=1, valid=1, started=1, mission_t=t,
                     px=2.0 * np.cos(i * 2.1) + 0.1 * t, py=2.0 * np.sin(i * 2.1), pz=-5.0)
            rows.append(f"{1e9 + t:.3f}," + ",".join(f"{float(m[f]):.4f}" for f in FIELDS))
    (d / "ground_states.csv").write_text("wall," + ",".join(FIELDS) + "\n" + "\n".join(rows) + "\n")
    import plot_ground
    assert plot_ground.main([str(d), "--flight", "M1", "--sitl"]) == 0
    assert (d / "ground3d.png").stat().st_size > 10000


def test_room_flights_fit_the_room_and_the_options_pick_controller_and_attack():
    """7 x 7 x 4 m 실내 공간: S, HC, HS, VC, VS 는 이름이 모양과 경로를 정하고 -c / -a 가 나머지를 고르는지 확인한다."""
    import numpy as np
    from common.params import load_profile
    from ros2_pegasus_isaac.swarm_core import SwarmBoard
    for name in ("HC", "HS", "VC", "VS"):
        f = node_cmd.resolve(name, laps=1)          # 평면 (1 바퀴): 실내 상자 안. 2 바퀴 이상은 상승한다 (실외, 아래)
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), node_cmd.flight_sets(f, True))
        b = SwarmBoard(cfg, 0)
        T = np.linspace(0.0, b.duration, 400)
        S = np.array([b.cref.W @ b.leaders(t)[0] for t in T])                 # 비행 동안 각 기체의 자리
        span = np.ptp(S[:, :, 0]), np.ptp(S[:, :, 1])
        up = -S[:, :, 2]
        assert max(span) <= 6.0, (name, span)                                   # 7 m 방, 벽마다 0.5 m 여유
        assert up.min() >= 1.4 and up.max() <= 3.3, (name, up.min(), up.max())   # 천장 4 m
        d = min(np.linalg.norm(S[:, i] - S[:, j], axis=1).min() for i in range(3) for j in range(i + 1, 3))
        assert d >= 1.15, (name, d)
    opt, sets = args(node_cmd.build(2, "VC", date="1204", ctrl="smc", atk="all"))
    assert opt["--controller"] == "smc" and "att_controller=smc" in sets and "multi.attack_uavs=all" in sets
    assert opt["--out"] == os.path.join("results", "field", "1204_VC_smc", "uav2")
    assert node_cmd.run_name("HS", node_cmd.resolve("HS", "mpc", "2,3"), "1204") == "1204_HS_mpc"   # 공격은 지상에서 고른다
    with pytest.raises(ValueError):
        node_cmd.resolve("VC", "pid")


def test_vertical_flights_stand_the_leaders_up_and_keep_the_vehicles_apart():
    """V 비행 = 논문 Fig. 3 을 세운 것. leader 삼각형을 기울여 기체 삼각형이 서 있게 하고 (다른 기체 아래에 있는 기체 없음),
    그 중심은 한 높이로 난다."""
    import numpy as np
    from ros2_pegasus_isaac.swarm_layout import layout
    lay = layout(3, "vertical", 10.0)
    sp = lay["spots"]
    up = -sp[:, 2]
    top = int(np.argmax(up))
    lo = [k for k in range(3) if k != top]
    assert abs(up[lo[0]] - up[lo[1]]) < 0.05 and up[top] - up[lo[0]] > 3.0            # 둘은 아래, 하나는 약 3.3 m 위
    assert min(abs(sp[i, 1] - sp[j, 1]) for i in range(3) for j in range(i + 1, 3)) > 1.8   # 옆으로 떨어져 있어 서로 아래에 있지 않다
    assert np.allclose(sp[:, 0], 0.0) and lay["min_spacing"] > 3.7 and min(lay["hull_margin"]) > 1.0
    _, field = args(node_cmd.build(3, "VS", date="1204"))
    _, sitl = args(node_cmd.build(3, "VS", "/tmp/r"))
    for sets in (field, sitl):
        assert any(s.startswith("multi.leaders.offsets=") for s in sets) and "trajectory.pattern=waypoint" in sets
        assert "multi.leaders.home=[0.0, 0.0, -2.1]" in sets
    assert not any(s.startswith("multi.start_p=") for s in field)       # field: UAV 1 의 전원 켠 자리는 profile 값 그대로
    assert any(s.startswith("multi.start_p=") for s in sitl)



def test_room_paths_are_centred_and_sized_from_the_command_line():
    """원 반지름, 사각형 한 변, 바퀴 수를 명령 줄 (-r / -s / -l) 로 정하고, 경로가 가운데 (= hover 점) 에서 시작해 끝나며,
    사각형은 각 방향으로 side / 2 까지 가고 모서리가 둥글며, 속도는 이전 실기 비행 속도보다 약 10 % 낮은지 확인한다."""
    import numpy as np
    from common.params import load_profile
    from reference import make_trajectory
    from reference.room import ORBIT_SPEED, SQUARE_SPEED, room_sets
    from node_cmd import path_sets, resolve, run_name
    for path, kw, half, vmax in (("room_circle", dict(laps=2, radius=1.5), 1.5, ORBIT_SPEED),
                                 ("room_square", dict(laps=2, side=6.0), 3.0, SQUARE_SPEED)):
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), room_sets(path, **kw))
        tr = make_trajectory(cfg["trajectory"])
        tr.start(np.array([2.0, -1.0, -2.0]), 0.0)
        T = tr.duration()
        P = np.array([tr.ref(t).p for t in np.arange(0.0, T, 0.02)])
        V = np.array([tr.ref(t).v for t in np.arange(0.0, T, 0.02)])
        climb = {"room_circle": 0.6, "room_square": 0.5}[path] * kw["laps"]         # 바퀴마다 올라가는 helix
        assert np.allclose(P[0], [2.0, -1.0, -2.0]) and np.allclose(tr.ref(T).p, [2.0, -1.0, -2.0 - climb], atol=1e-6)
        assert abs(-P[:, 2].max() - 2.0) < 1e-9 and abs(-P[:, 2].min() - (2.0 + climb)) < 1e-6
        assert abs(np.abs(P[:, :2] - [2.0, -1.0]).max() - half) < 0.02            # 각 방향으로 side / 2 (또는 R) 까지
        assert np.linalg.norm(V[:, :2], axis=1).max() <= vmax + 1e-6 and np.linalg.norm(tr.ref(T).v) < 1e-6   # 수평
        assert "multi.swarm.centre=hover" in room_sets(path, **kw)
    sets, cap, (w0, w1) = path_sets("room_square", 3, side=4.0)
    assert cap > 30 and 0 < w0 < w1 < cap
    f = resolve("VC", "mpc", None, 1.5, None, 2)
    assert f["radius"] == 1.5 and f["laps"] == 2 and run_name("VC", f, "1202") == "1202_VC_mpc_r1.5_l2"
    assert run_name("VS", resolve("VS", None, None, None, 5.0), "1202") == "1202_VS_lqi_s5"
    assert run_name("VS", resolve("VS", None, "all", None, 5.0, None, "gamma2"), "1202") == "1202_VS_lqi_s5"  # 공격 없음
    for bad in (dict(radius=2.0), ):
        with pytest.raises(ValueError):
            resolve("VS", None, None, **bad)
    with pytest.raises(ValueError):
        resolve("HC", None, None, None, 4.0)


def test_rehearsal_vehicle_runs_in_the_terminal_and_refuses_a_second_node(tmp_path):
    """--sitl 이면 node 가 tmux 없이 이 terminal 에서 돌고, PX4 topic 이 없으면 깔끔히 포기하며, 같은 기체의 두 번째 node 는
    거부되고 reset.sh 가 parse 되는지 확인한다. 가짜 ros2 (topic 없음) 와 가짜 'swarm_main --uav 3' process 를 쓰고 실제 node 는 띄우지 않는다."""
    import time
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "ros2").write_text("#!/bin/sh\nexit 0\n")
    (fake / "ros2").chmod(0o755)
    env = dict(os.environ, PATH=f"{fake}:{os.environ['PATH']}", UAV_ROS_SETUP=":", UAV_WAIT_TRIES="1")
    up = os.path.join(ROOT, "scripts", "field", "uav_up.sh")
    r = subprocess.run([up, "2", "VC", "-c", "lqi", "--sitl", str(tmp_path / "run")], env=env, capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 2 and "끝: Ctrl-C" in r.stdout and "PX4 토픽이 없다" in r.stdout and "tmux" not in r.stderr
    p = subprocess.Popen(["bash", "-c", "exec -a 'python3 -m ros2_pegasus_isaac.swarm_main --uav 3 x' sleep 30"])
    try:
        time.sleep(0.5)
        r = subprocess.run([up, "3", "VC", "--sitl", str(tmp_path / "run")], env=env, capture_output=True, text=True,
                           timeout=60)
        assert r.returncode == 2 and "이미 돌고 있다" in r.stdout
    finally:
        p.kill()
        p.wait()
    assert subprocess.run(["bash", "-n", os.path.join(ROOT, "scripts", "field", "reset.sh")]).returncode == 0


def test_rehearsal_runner_sets_an_old_run_aside(tmp_path):
    """다시 쓰는 --out 폴더에 지난 리허설의 uav<n>/swarm.json 이 남아 있으면 실행기가 Isaac 이 뜨자마자 멈춘다.
    옛 폴더를 옆으로 옮기고 시작 뒤에 끝난 node 만 세는지 확인한다."""
    import time
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_isaac_swarm import finished_nodes, set_aside_old_run
    out = tmp_path / "1202_VC_lqi"
    (out / "uav1").mkdir(parents=True)
    (out / "uav1" / "swarm.json").write_text("{}")
    moved = set_aside_old_run(str(out))
    assert moved and os.path.exists(os.path.join(moved, "uav1", "swarm.json")) and not out.exists()
    assert set_aside_old_run(str(tmp_path / "fresh")) is None
    (out / "uav1").mkdir(parents=True)
    f = out / "uav1" / "swarm.json"
    f.write_text("{}")
    old = time.time() - 600
    os.utime(f, (old, old))
    assert finished_nodes(str(out), 1, time.time()) == [False]
    os.utime(f, None)
    assert finished_nodes(str(out), 1, time.time()) == [True]


def test_reset_lists_and_skips_unfilled_jetsons():
    """reset.sh: -n 은 목록만 보이고, --all 은 field_hosts.yaml 의 모든 Jetson 에 묻되 주소가 아직 placeholder 인 것은
    건너뛰는지 확인한다."""
    r = subprocess.run([os.path.join(ROOT, "scripts", "field", "reset.sh"), "--all", "-n"], capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0
    hosts = yaml.safe_load(open(os.path.join(ROOT, "config", "field_hosts.yaml"), encoding="utf-8"))
    if all("<" in str(hosts.get(f"uav{n}", "")) for n in (1, 2, 3)):
        assert r.stdout.count("건너뜀") == 3
    assert subprocess.run([os.path.join(ROOT, "scripts", "field", "reset.sh"), "-x"], capture_output=True).returncode == 2


def test_next_flight_typed_inside_the_vehicles_tmux_window_runs_there(tmp_path):
    """Jetson 에서 기체의 tmux node 창 안에서 다음 비행을 치면 uav_up.sh 가 그 자리에서 node 를 돌리고
    ('session exists -> attach' 도 새 tmux 도 없음) agent 창은 건드리지 않는지 확인한다."""
    b = tmp_path / "bin"
    b.mkdir()
    (b / "tmux").write_text("#!/bin/sh\n[ \"$1\" = display-message ] && { echo uav2; exit 0; }\n"
                            "[ \"$1\" = has-session ] && exit 0\necho \"tmux $*\" >> \"$(dirname \"$0\")/calls\"\nexit 0\n")
    (b / "ros2").write_text("#!/bin/sh\nexit 0\n")
    for f in ("tmux", "ros2"):
        (b / f).chmod(0o755)
    env = dict(os.environ, PATH=f"{b}:{os.environ['PATH']}", TMUX="/tmp/fake,1,0", UAV_ROS_SETUP=":", UAV_WAIT_TRIES="1")
    r = subprocess.run([os.path.join(ROOT, "scripts", "field", "uav_up.sh"), "2", "VS", "-c", "mpc", "-s", "4", "-l", "2"],
                       env=env, capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert r.returncode == 2 and "끝: Ctrl-C" in r.stdout and "PX4 토픽이 없다" in r.stdout
    assert "이미 있다" not in r.stdout and not (b / "calls").exists()        # attach 없음, 새 session 없음


def test_live3d_accepts_every_option_ground_sh_passes():
    """ground.sh 가 live3d.py 로 넘기는 option (OPT) 이 모두 parse 되는지 확인한다. 모르는 option (예: '-k sine') 이 있으면
    live3d.py 가 바로 끝나 실시간 3D 창과 그림이 나오지 않는다."""
    txt = open(os.path.join(ROOT, "scripts", "field", "ground.sh"), encoding="utf-8").read()
    opt_line = next(line for line in txt.splitlines() if line.startswith("OPT="))
    flags = re.findall(r"(-{1,2}[A-Za-z]+) \$[A-Z]+", opt_line)
    assert set(flags) >= {"--pos", "--att", "-a", "-r", "-s", "-l", "-k", "-L"}, flags
    sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
    import live3d
    sample = {"--pos": "lqi", "--att": "smc", "-a": "all", "-r": "2", "-s": "4", "-l": "2", "-k": "gamma2", "-L": "8"}
    import argparse
    seen = {}
    real_parse = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        seen["ns"] = real_parse(self, args, namespace)
        raise SystemExit(0)                     # parse 직후 멈춘다
    argparse.ArgumentParser.parse_args = grab
    try:
        with pytest.raises(SystemExit) as ex:
            live3d.main(["somewhere", "--flight", "VC", "--sitl", "--parent", "1"] + [x for f in flags for x in (f, sample[f])])
        assert ex.value.code == 0 and seen["ns"].kind == "gamma2"
    finally:
        argparse.ArgumentParser.parse_args = real_parse


def test_flight_sets_command_works_without_ros_on_the_path():
    """'node_cmd.py ... --sets' (ground.sh 가 지상 도구에 넘긴다: hover 중심) 가 ROS 환경이 repository 를 PYTHONPATH 에
    넣어 주지 않아도 ModuleNotFoundError 없이 도는지 확인한다."""
    env = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin"}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "field", "node_cmd.py"), "1", "VS", "-s", "4", "-l", "2",
                        "--sitl", "/tmp/x", "--sets"], env=env, capture_output=True, text=True, timeout=120, cwd="/")
    assert r.returncode == 0, r.stderr[-400:]
    assert "multi.swarm.centre=hover" in r.stdout and "trajectory.waypoint.climb=1" in r.stdout


def test_live3d_draws_the_paper_style(tmp_path):
    """실시간 3D 창을 논문 그림처럼 그린다: UAV 마다 색 실선, 가상 leader 경로와 삼각형은 연한 회색 점선, UAV 사이 선 없음.
    짧게 지어낸 3 대 비행이 그려지는지 확인한다."""
    cols = ["wall", "ver", "uav", "seq", "phase", "ready", "valid", "started", "mission_t", "px", "py", "pz",
            "vx", "vy", "vz", "ax", "ay", "az", "t_own", "ref_lat", "ref_lon", "ref_alt", "stage", "cn", "ce", "atk"]
    lines = [",".join(cols)]
    for i in range(200):                                   # 기체마다 10 Hz 로 20 s
        t = 0.1 * i
        for k in (1, 2, 3):
            th = 0.2 * t + 2.1 * k
            row = dict.fromkeys(cols, 0.0)
            row.update(wall=1000.0 + t + 0.01 * k, ver=4, uav=k, seq=i, phase=2, ready=1, valid=1, started=1,
                       mission_t=t, px=2.0 * math.cos(th), py=2.0 * math.sin(th), pz=-2.0 - 0.02 * t - 0.5 * k,
                       stage=1 if i == 0 else 3, cn=0.0, ce=0.0, atk=1.0 if 5.0 < t < 12.0 else 0.0)
            lines.append(",".join(f"{row[c]:.4f}" for c in cols))
    (tmp_path / "ground_states.csv").write_text("\n".join(lines) + "\n")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "field", "live3d.py"), str(tmp_path), "--flight", "VC",
                        "--sitl", "-r", "2", "-l", "2", "--offline"],
                       capture_output=True, text=True, timeout=300, cwd=ROOT)
    assert r.returncode == 0, (r.stdout + r.stderr)[-600:]
    assert (tmp_path / "live3d.png").stat().st_size > 20000


def test_straight_flight_vl_takes_its_length_as_len():
    """VL = 직선 위의 세로 대형 (S 1.0 m). 길이는 -len 8 (-L, --len 도 같음) 로 주고, 사각형 / 원은 이를 거부하며,
    VL 은 바퀴 수를 거부하고, run 이름에 길이가 붙는지 (MMDD_VL_mpc_L8) 확인한다."""
    from reference.room import LINE_AMP, room_sets
    assert LINE_AMP == 1.0
    for opt in ("-len", "-L", "--len"):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "field", "node_cmd.py"), "1", "VL", "-pos", "mpc",
                            opt, "8", "--run-name"], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0 and r.stdout.strip().endswith("_VL_mpc_L8"), r.stdout + r.stderr
    sets = node_cmd.flight_sets(node_cmd.resolve("VL", "mpc", None, None, None, None, None, 6.0), True)
    assert "trajectory.sweep.length=6" in sets and "trajectory.sweep.back=3" in sets and "trajectory.sweep.amp=1" in sets
    assert "multi.swarm.heading=hover" in sets and "multi.swarm.centre=hover" in sets
    with pytest.raises(ValueError):
        node_cmd.resolve("VS", None, None, None, None, None, None, 6.0)
    with pytest.raises(ValueError):
        node_cmd.resolve("VL", None, None, None, None, 2, None, None)
    for sh in ("uav_up.sh", "ground.sh", "fetch.sh"):
        txt = open(os.path.join(ROOT, "scripts", "field", sh), encoding="utf-8").read()
        assert "-L|-len|--len|--length)" in txt and "${LEN:+-L $LEN}" in txt, sh
    assert room_sets("room_line", length=8.0)[1] == "trajectory.sweep.length=8"


def test_fc_params_targets_and_qgc_file(tmp_path):
    """기체별 FC parameter 묶음 (domain 10 + n, system id n, 기존 기체의 serial / RC 값) 과 그것으로 만든 QGC parameter
    file (tab 구분, INT32 = 6, REAL32 = 9) 을 확인한다. FC 는 필요 없다."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
    import fc_params
    for n in (1, 2, 3):
        t = fc_params.targets(n)
        assert t["UXRCE_DDS_DOM_ID"][0] == 10 + n and t["MAV_SYS_ID"][0] == n
        assert t["UXRCE_DDS_CFG"][0] == 102 and t["SER_TEL2_BAUD"][0] == 921600 and t["UXRCE_DDS_SYNCT"][0] == 0
        assert t["RC_MAP_OFFB_SW"][0] == 6 and t["THR_MDL_FAC"][1] == fc_params.REAL32
        assert all(src for _, _, src in t.values())                     # 모든 값에 출처가 있다
    assert "RC_MAP_ROLL" not in fc_params.targets(1, rc=False)
    f = tmp_path / "uav2.params"
    fc_params.qgc_file(2, fc_params.targets(2), str(f))
    rows = [ln.split("\t") for ln in f.read_text().splitlines() if not ln.startswith("#")]
    d = {r[2]: (r[3], r[4]) for r in rows}
    assert d["UXRCE_DDS_DOM_ID"] == ("12", "6") and d["THR_MDL_FAC"] == ("0.000000", "9") and rows[0][0] == "2"
    for raw in (11, 921600, 0, -1):                                     # INT32 값은 float 에 bit-cast 해서 보낸다
        assert fc_params.as_value(fc_params.as_raw(raw, fc_params.INT32), fc_params.INT32) == raw


def test_fc_baseline_for_a_vehicle_set_up_from_scratch():
    """설정이 전혀 없는 기체용 --baseline: 연구실 기존 Q250 기체 설정 (config/fc_baseline, airframe 4001, AUX 1-4 DShot motor,
    rotor geometry, 4S battery) 을 먼저 두고 field 값을 위에 얹으며, file 에 calibration 과 기체별 id 가 없는지 확인한다."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
    import fc_params
    b = fc_params.baseline()
    assert b["SYS_AUTOSTART"][0] == 4001 and b["CA_ROTOR_COUNT"][0] == 4 and b["BAT1_N_CELLS"][0] == 4
    assert [b[f"PWM_AUX_FUNC{i}"][0] for i in (1, 2, 3, 4)] == [102, 103, 104, 101] and b["PWM_AUX_TIM0"][0] == -4
    assert b["CA_ROTOR2_KM"][0] < 0 < b["CA_ROTOR0_KM" if "CA_ROTOR0_KM" in b else "CA_ROTOR0_PX"][0]
    assert not any(k.startswith(("CAL_", "RC_MAP_", "UXRCE_DDS_")) or k in ("MAV_SYS_ID", "EKF2_MAG_DECL")
                   or k.split("_")[0][:2] == "RC" and k.split("_")[0][2:].isdigit() for k in b)
    for n in (1, 2, 3):
        t = fc_params.targets(n, base=True)
        assert t["UXRCE_DDS_DOM_ID"][0] == 10 + n and t["MAV_SYS_ID"][0] == n and t["SYS_AUTOSTART"][0] == 4001
        assert len(t) == len(b) + len(fc_params.targets(n))
    assert "SYS_AUTOSTART" not in fc_params.targets(1)                  # --baseline 일 때만


def test_attitude_controller_is_chosen_on_its_own():
    """-pos 는 position controller, -att 는 attitude controller 를 고른다. 모든 비행의 attitude 기본값은 position controller 와
    무관하게 smc (SMC + DOB) 이고, -att lqi 는 attitude LQI 로 바꾸며 run 이름에 표시하고, -c 는 -pos 의 옛 이름으로 남는지 확인한다."""
    assert {f["att"] for f in FLIGHTS.values()} == {"smc"}
    for pos in ("lqi", "mpc", "smc"):
        f = node_cmd.resolve("VS", pos)
        assert f["controller"] == pos and f["att"] == "smc"
        _, sets = args(node_cmd.build(1, "VS", date="1204", ctrl=pos))
        assert "att_controller=smc" in sets
    _, sets = args(node_cmd.build(1, "VS", "/tmp/r", ctrl="mpc", att="lqi"))
    assert "att_controller=lqi" in sets
    assert node_cmd.run_name("VS", node_cmd.resolve("VS", "mpc", side=4, laps=2, att="smc"), "1204") == "1204_VS_mpc_s4_l2"
    assert node_cmd.run_name("VS", node_cmd.resolve("VS", "mpc", side=4, laps=2, att="lqi"), "1204") == "1204_VS_mpc_s4_l2_attlqi"
    with pytest.raises(ValueError):
        node_cmd.resolve("VS", "mpc", att="sdre")
    exe = [sys.executable, os.path.join(ROOT, "scripts", "field", "node_cmd.py"), "1", "VL"]
    for opt in (["-pos", "mpc", "-att", "lqi"], ["--pos", "mpc", "--att", "lqi"], ["-c", "mpc", "-att", "lqi"]):
        r = subprocess.run(exe + opt + ["-len", "8", "--run-name", "--date", "1204"], capture_output=True, text=True,
                           timeout=120)
        assert r.returncode == 0 and r.stdout.strip() == "1204_VL_mpc_L8_attlqi", (opt, r.stdout + r.stderr)
    for sh in ("uav_up.sh", "ground.sh", "fetch.sh"):
        txt = open(os.path.join(ROOT, "scripts", "field", sh), encoding="utf-8").read()
        assert "-pos|--pos|-c|--ctrl)" in txt and "-att|--att)" in txt and "${ATT:+--att $ATT}" in txt, sh
    import yaml as _y
    assert _y.safe_load(open(os.path.join(ROOT, "config", "attitude.yaml"), encoding="utf-8"))["smc"]["dob"]["l"] == 5.0


def test_find_jetsons_follows_moving_addresses(tmp_path, monkeypatch):
    """휴대폰 hotspot 이 172.20.10.x 주소를 다시 나눠 준다. --learn 이 각 Jetson 의 일련번호를 기억하고, 다음 scan 이 새 주소에서
    찾아 --update 가 uavN 줄만 (주석은 그대로) 다시 쓰는지 확인한다."""
    sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
    import find_jetsons
    fake = tmp_path / "bin"
    fake.mkdir()
    table = tmp_path / "table"                                   # 주소 -> 일련번호 (hotspot 이 오늘 나눠 준 것)
    (fake / "ssh").write_text("#!/bin/bash\nfor a; do t=$a; done\n"   # 마지막 인자는 원격 명령, 그 앞이 대상
                              "t=\"${@: -2:1}\"; ip=${t#*@}\n"
                              f"s=$(grep \"^$ip \" {table} | cut -d' ' -f2); [ -n \"$s\" ] || exit 255\n"
                              "echo $s; echo jetson\n")
    (fake / "ssh").chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    hosts = tmp_path / "field_hosts.yaml"
    hosts.write_text('repo: "~/projects/uav_lqr_hinf"\nuav1: "user@172.20.10.2"   # 3호기\n'
                     'uav2: "user@172.20.10.5"   # 4호기\nuav3: "user@172.20.10.4"   # 5호기\n')
    monkeypatch.setattr(find_jetsons, "HOSTS", str(hosts))
    table.write_text("172.20.10.2 S3\n172.20.10.5 S4\n172.20.10.4 S5\n")
    assert find_jetsons.main(["--learn"]) == 0
    assert yaml.safe_load(hosts.read_text())["serials"] == {"uav1": "S3", "uav2": "S4", "uav3": "S5"}
    table.write_text("172.20.10.3 S5\n172.20.10.6 S3\n172.20.10.2 S4\n")   # 다시 연결: 셋 모두 주소가 바뀜
    assert find_jetsons.main(["--update", "--last", "8"]) == 0
    h = yaml.safe_load(hosts.read_text())
    assert (h["uav1"], h["uav2"], h["uav3"]) == ("user@172.20.10.6", "user@172.20.10.2", "user@172.20.10.3")
    assert "# 3호기" in hosts.read_text() and h["serials"]["uav1"] == "S3"
    table.write_text("172.20.10.3 S5\n")                            # Jetson 하나 꺼짐: 못 찾음 -> exit 1, 다시 쓰지 않음
    assert find_jetsons.main(["--last", "8"]) == 1
