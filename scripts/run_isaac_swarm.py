#!/usr/bin/env python3
"""기체별 containment 노드(ros2_pegasus_isaac/swarm_node.py)의 Isaac SITL 비행. 실기와 같은 배치로 띄운다.

  isaac_multi.py --px4-domains 11,12,13,14   PX4 instance 마다 자기 ROS domain (UXRCE_DDS_DOM_ID), agent 는 하나
  4 x swarm_main --uav n                       기체마다 프로세스 하나, ROS_DOMAIN_ID = 그 PX4 의 domain. 모든 기체의
                                               상태는 공용 domain multi.swarm.domain_id 로 주고받는다
끝나면 기체별 기록을 multi.npz + metrics.json 으로 합친다 (swarm_core.merge_runs).

    python3 scripts/run_isaac_swarm.py --controller hinf --scenario none [--frame gps] [--set ...] [--dry]
먼저 guard 를 돌린다(같은 PC 의 다른 Isaac 실험 큐가 돌면 Isaac / PX4 를 띄우지 않는다. 거부되면 아무것도 띄우지 않는다).
출력 results/swarm_isaac/<name>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import run_isaac_containment as rc  # noqa: E402  (guard, 세션 정지, probe, ROS setup)

PROFILE = os.path.join(ROOT, "config", "profiles", "sitl_swarm_local45.yaml")


# 추가 궤적: 이름 -> (sets, 비행 시간 s, 기본 attack 구간 s, 라벨).
# boustro 는 연구실의 다른 실기 프로젝트(SWORL)가 날린 ㄹ자 경로와 같은 모양이다: 다리 4 개 x 8 m,
# 간격 1.5 m, 열린 경로 한 번, 같은 고도. 원래 속도는 직선 1.7 / 모서리 0.5 m/s, 여기서는 일정 1.0 m/s 에 모서리 R 0.6 m.
# helix_up 은 상승 나선.
TRAJ_EXTRA = {
    "boustro": (["trajectory.pattern=lawnmower", "trajectory.lawnmower.legs=4", "trajectory.lawnmower.leg=8.0",
                 "trajectory.lawnmower.spacing=1.5", "trajectory.lawnmower.speed=1.0", "trajectory.lawnmower.corner_r=0.6",
                 "trajectory.lawnmower.blend=0.15", "trajectory.lawnmower.ramp=3.0"], 46.0, (12.0, 30.0), "SWORL 실기 ㄹ자"),
    "helix_up": (["trajectory.pattern=helix", "trajectory.circle.radius=3.0", "trajectory.circle.period=25.0",
                  "trajectory.circle.turns=1.6", "trajectory.circle.ramp=3.0", "trajectory.circle.helix_rate=0.1"],
                 45.0, (15.0, 35.0), "나선 (상승)"),
    # --leaders vertical 용 같은 고도 경로 (세로 leader 삼각형의 중심이 한 높이로 난다)
    "flat_circle": (["trajectory.pattern=circle", "trajectory.circle.radius=3.0", "trajectory.circle.period=40.0",
                     "trajectory.circle.turns=1.0", "trajectory.circle.ramp=3.0", "trajectory.circle.helix_rate=0.0"],
                    48.0, (14.0, 32.0), "같은 고도 원 (반지름 3 m, 40 s)"),
    "square": (["trajectory.pattern=waypoint", "trajectory.waypoint.points=[[0,0],[6,0],[6,6],[0,6],[0,0]]",
                "trajectory.waypoint.speed=0.6", "trajectory.waypoint.ramp=3.0", "trajectory.waypoint.corner_r=0.9",
                "trajectory.waypoint.blend=0.6"], 52.0, (14.0, 32.0), "같은 고도 사각형 (한 변 6 m, 0.6 m/s)"),
    "line": (["trajectory.pattern=waypoint", "trajectory.waypoint.points=[[0,0],[12,0]]", "trajectory.waypoint.speed=0.5",
              "trajectory.waypoint.ramp=3.0", "trajectory.waypoint.corner_r=0.9", "trajectory.waypoint.blend=0.6"],
             36.0, (10.0, 24.0), "직선 (북쪽으로 12 m, 0.5 m/s: 논문 그림을 옆으로)"),
    # 논문 Fig. 3 을 옆으로 눕힌 꼴: 중심이 north(논문의 위쪽)로 가며 east 로 S 자(논문의 x 방향 S)를 그린다
    "sline": (["trajectory.pattern=waypoint", "trajectory.waypoint.points=[[0,0],[5,0],[15,4],[20,4]]",
               "trajectory.waypoint.speed=0.6", "trajectory.waypoint.ramp=3.0", "trajectory.waypoint.corner_r=3.0",
               "trajectory.waypoint.blend=0.6"], 46.0, (14.0, 30.0), "S 자로 북쪽 20 m (논문 그림 3 을 옆으로, SITL·그림용)"),
    "sline_field": (["trajectory.pattern=waypoint", "trajectory.waypoint.points=[[0,0],[2,0],[6,1.5],[8,1.5]]",
                     "trajectory.waypoint.speed=0.4", "trajectory.waypoint.ramp=3.0", "trajectory.waypoint.corner_r=1.5",
                     "trajectory.waypoint.blend=0.4"], 34.0, (10.0, 24.0), "S 자로 북쪽 8 m (실기: 시작점에서 9 m 안)"),
    # 7 x 7 x 4 m 비행 공간(약 2 m 높이)용 작은 같은 고도 경로. 각각 한 바퀴이고, 비행의 'laps' 가 반복한다
    # (scripts/field/node_cmd.py path_sets). 속도는 이전 실기 비행 기록의 기준 속도(원 1.29 m/s, waypoint 1.61-1.70 m/s)보다
    # 약 10 % 낮게 잡았다: 원 R 2 m 를 11 s 에 한 바퀴 = 1.14 m/s, 사각형 1.5 m/s.
    "room_circle": (["trajectory.pattern=circle", "trajectory.circle.radius=2.0", "trajectory.circle.period=11.0",
                     "trajectory.circle.turns=1.0", "trajectory.circle.ramp=4.0", "trajectory.circle.helix_rate=0.0"],
                    20.0, (5.0, 13.0), "방 안 원 (반지름 2 m, 한 바퀴 11 s, 1.14 m/s)"),
    "room_square": (["trajectory.pattern=waypoint",
                     "trajectory.waypoint.points=[[0,0],[0,2],[-4,2],[-4,-2],[0,-2],[0,0]]",
                     "trajectory.waypoint.speed=1.5", "trajectory.waypoint.ramp=4.0", "trajectory.waypoint.corner_r=0.8",
                     "trajectory.waypoint.blend=0.5"], 22.0, (5.0, 14.0), "방 안 둥근 사각형 (한 변 4 m, 1.5 m/s)"),
}


def WIRING_C_SETS(att: str) -> list:
    """attitude 제어기 `att` 로 wiring C 를 쓰는 --set 줄 (config/profiles/sitl_multi_C_local45.yaml 과 같은 설정)."""
    return [f"wiring=C", f"att_controller={att}",
            "attitude.lqr.gains_file=config/gains/attitude_lqr_{hz}hz_local45.npz",   # 정합 기체의 관성으로 설계한 이득
            "attitude.lqi.gains_file=config/gains/attitude_lqi_{hz}hz_local45.npz",
            "node.handover.trim_bias=all",                 # 적분기가 있어도 적용한다 (clip 이 크기를 제한한다)
            "node.handover.drag_moment_ff=true",
            "node.safety.stale_att_s=1.0",                 # wiring C 의 벽시계 기준 나이 검사 (sim 이 실시간보다 몇 % 느리다)
            "position.drag_ff.scale=1.0",                   # 정합 기체는 제어기 모델과 질량이 같다 (0.83 은 Iris 용)
            "position.smc.dob.tau_in=0.05"]                 # position.yaml 기본값: 자체 attitude loop 기준 (0.2 는 PX4 attitude, wiring A 용)


# --vehicle twin 에 PX4 attitude (wiring A / px4): 정합 기체는 제어기 모델과 질량이 같으므로 drag feed-forward 를
# Iris 용으로 줄이지 않는다 (위 wiring C 줄과 같은 설정)
TWIN_A_SETS = ["position.drag_ff.scale=1.0"]


def px4_instances(sid: int) -> list:
    """시뮬레이터 세션 SID 안 PX4 프로세스의 [(px4-param client 경로, instance 번호)]."""
    out = []
    for pid in rc.session_pids(sid):
        try:
            if open(f"/proc/{pid}/comm").read().strip() != "px4":
                continue
            exe = os.path.realpath(f"/proc/{pid}/exe")
            argv = open(f"/proc/{pid}/cmdline", "rb").read().decode(errors="replace").split("\0")
        except OSError:
            continue
        out.append((os.path.join(os.path.dirname(exe), "px4-param"), argv[argv.index("-i") + 1] if "-i" in argv[:-1] else "0"))
    return sorted(out, key=lambda x: int(x[1]))


def px4_param_set(sid: int, params: dict, log) -> list:
    """세션 SID 의 모든 PX4 instance 에 PX4 자체 client(bin/px4-param --instance k set NAME VALUE)로 PARAMS 를 넣는다.
    [(instance, name, value, ok)] 를 돌려준다."""
    done = []
    for client, inst in px4_instances(sid):
        for k, v in params.items():
            try:
                r = subprocess.run([client, "--instance", inst, "set", k, str(v)], capture_output=True, text=True, timeout=20)
                ok, msg = r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]
            except (OSError, subprocess.TimeoutExpired) as e:
                ok, msg = False, f"{type(e).__name__}: {e}"
            done.append((int(inst), k, str(v), ok))
            if not ok:
                log(f"px4-param --instance {inst} set {k} {v} FAILED: {msg}")
    return done


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", default="hinf")
    ap.add_argument("--att", "-att", default=None, choices=("px4", "lqr", "lqi", "sdre", "sdre_lqi", "smc", "adp"),
                    help="attitude 제어기 (기본 px4, --flight 면 그 비행의 값. smc = SMC + DOB). px4 = wiring A (PX4 가 attitude). "
                         "그 밖의 값은 wiring C: sim-to-real 정합 기체(profile plant vehicle 의 질량, 관성, rotor 상수, "
                         "토크 결합)에서 자체 attitude 제어기가 난다")
    ap.add_argument("--scenario", default="none", choices=("none", "atk"))
    ap.add_argument("--frame", default=None, choices=("spawn", "gps", "start"),
                    help="기본: --uavs 1 이면 start (궤적이 OFFBOARD 진입점에서 시작), 아니면 spawn")
    ap.add_argument("--traj", default="helix", choices=("helix", "lawnmower", "waypoint", "boustro", "helix_up",
                                                         "flat_circle", "square", "line", "sline", "sline_field",
                                                         "room_circle", "room_square"),
                    help="helix = profile 자체 경로 (swarm profile 에서는 같은 고도 원). boustro = 실기 ㄹ자 경로 "
                         "(다리 4 x 8 m, 간격 1.5 m, 1.0 m/s). helix_up = 상승 나선 (R 3 m, 25 s, +0.1 m/s)")
    ap.add_argument("--duration", type=float)
    ap.add_argument("--window", nargs=2, type=float)
    ap.add_argument("--phase", default="auto", help="UAV 별 사인 위상 [deg]. 'auto' = N 대에 0, 75, 150, ...")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--profile", default=None, help="기본: --uavs 로 고른다 (1: sitl_swarm1_local45, 3: sitl_swarm3_local45, 4: sitl_swarm_local45)")
    ap.add_argument("--uavs", type=int, choices=(1, 3, 4), default=4,
                    help="기체 수 (= PX4 instance 수). 1 = 같은 노드 / 지상국 / 조종기 경로로 하는 단일 추적 "
                         "(config/profiles/sitl_swarm1_local45.yaml)")
    ap.add_argument("--leaders", default=None, help="leader hull: 3 대면 equilateral | paper | vertical (세로 삼각형, "
                                                    "같은 고도 경로와 함께: --traj flat_circle | square | line), 4 대면 square. "
                                                     "기본: profile 값 (ros2_pegasus_isaac/swarm_layout.py)")
    ap.add_argument("--leader-size", type=float, default=None, help="m: 다리 길이 (paper) / 한 변 (equilateral, square)")
    ap.add_argument("--start-r", type=float, default=None, help="m: 각 자리 방향으로 이만큼 떨어진 시작점")
    ap.add_argument("--leader-height", type=float, default=None,
                    help="leader 중심(궤적)의 지면 위 높이 [m]. vertical 배치의 기본은 8")
    ap.add_argument("--out")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--physics-hz", type=float, default=200.0)
    ap.add_argument("--sensor-noise", default="pegasus", choices=("pegasus", "off", "real"),
                    help="real: 실측한 실기 센서 잡음 (isaac_multi.py --sensor-noise)")
    ap.add_argument("--sensor-noise-scale", type=float)
    ap.add_argument("--sensor-noise-file", default=None, help="실험용: 같은 형식의 다른 sensor_noise.yaml")
    ap.add_argument("--px4-param", action="append", default=[], metavar="NAME=VALUE",
                    help="모든 instance 에 줄 추가 PX4 파라미터 (PX4_PARAM_NAME), 예: EKF2_GPS_V_NOISE=0.1")
    ap.add_argument("--px4-param-air", action="append", default=[], metavar="NAME=VALUE",
                    help="모든 기체가 OFFBOARD 에 들어간 뒤(GO 전) 모든 instance 에 넣는 PX4 파라미터. 나침반을 끄는 run 용: "
                         "부팅부터 EKF2_MAG_TYPE=5 면 EKF 가 지상에서 heading 을 못 잡아 이륙할 수 없으므로, "
                         "이륙은 나침반으로 하고 공중에서 끈다")
    ap.add_argument("--ready-timeout", type=float, default=300.0)
    ap.add_argument("--settle", type=float, default=15.0)
    ap.add_argument("--node-timeout", type=float, default=330.0)
    ap.add_argument("--sim-max", type=float, default=600.0)
    ap.add_argument("--guard-wait", type=float, default=120.0)
    ap.add_argument("--start", default="auto", choices=("auto", "go"),
                    help="go: 노드가 지상국의 GO 를 기다린다. 지상 도구(swarm_ground.py)는 --auto-go 2 로 돈다 "
                         "(운용자 없이 실기와 같은 출발 경로)")
    ap.add_argument("--pilot", default="surrogate", choices=("surrogate", "human"),
                    help="human: 대리 조종사 없이 사람이 실제 조종기로 ros2_pegasus_isaac/rc_bridge.py 를 거쳐 날리고 "
                         "(config/rc_bridge.yaml 의 PX4 RC 파라미터를 넣는다) 지상국을 손으로 돌린다 "
                         "(g = GO, a = attack, h = 전체 hold). --start go 를 포함한다")
    ap.add_argument("--attack-key", default="", help="'T_ON,T_OFF': 지상 도구가 이 임무 시각에 'a' 를 누른다 "
                                                    "(attack.trigger rc + rc.source ground, 대리 조종사 run). 'auto' = "
                                                    "경로 자체의 구간 (U 비행: 경로 길이의 3/7 .. 5/7)")
    ap.add_argument("--vehicle", default=None, choices=("stock", "twin"),
                    help="twin = PX4 attitude(--att px4)에서도 sim-to-real 정합 기체(와 그 PX4 파라미터)를 쓴다. "
                         "stock = Pegasus Iris. 기본: 자체 attitude 제어기면 twin (wiring C 에 필요), "
                         "--att px4 면 stock")
    ap.add_argument("--lockstep", default="auto", choices=("auto", "on", "off"),
                    help="off = wiring A / px4 에서도 시뮬레이터가 물리 step 마다 PX4 를 기다리지 않는다 "
                         "(lockstep 할 수 없는 wiring C run 과 같은 타이밍). auto: wiring C / D 에서만 off")
    ap.add_argument("--hover-only", type=float, default=0.0, metavar="S",
                    help="경로 없이 GO 뒤 모든 기체가 자기 자리에서 S 초 호버하고 임무를 끝낸다 "
                         "(attitude 튜닝용: 자체 attitude 제어기로 호버, 1 대 또는 3 대)")
    ap.add_argument("--link-delay-ms", type=float, default=None,
                    help="thrust / torque 메시지를 보내기 전 노드에서 이만큼 붙잡는다 "
                         "(실기 Jetson - FC 링크 모사. node.link_delay.ms, wiring C 만, 모든 기체)")
    ap.add_argument("--link-jitter-ms", type=float, default=None,
                    help="... 메시지마다 더하는 |정규분포| 지연의 표준편차 [ms] "
                         "(node.link_delay.jitter_ms, 기체마다 따로 뽑는다)")
    ap.add_argument("--trim-wander", default=None, metavar="ROLL,PITCH",
                    help="모든 기체(twin 만)에 천천히 움직이는 트림 토크를 각가속도로 넣는다: 반주기 안에 움직이는 크기 "
                         "[rad/s^2] (isaac_multi.py --trim-wander). 실기 기록에서는 4 s 안에 중앙값 2.3-5.1, "
                         "최대 6.7-14.0 rad/s^2 움직였다")
    ap.add_argument("--trim-wander-period", type=float, default=8.0, help="... 그 사인의 주기 [s]")
    ap.add_argument("--trim-wander-seed", type=int, default=0, help="... 위상 씨앗 (기체 i 는 seed + i)")
    ap.add_argument("--trim-wander-file", default=None, metavar="CSV",
                    help="사인 대신 실기 트림 기록을 모든 기체(twin 만)에 재생한다 "
                         "(isaac_multi.py --trim-wander-file, ros2_pegasus_isaac/trim_record.py). 평균은 기본으로 뺀다")
    ap.add_argument("--trim-wander-file-t0", type=float, default=10.0, help="... 기체 1 의 시뮬레이션 시각 0 에 해당하는 기록 시각 [s]")
    ap.add_argument("--trim-wander-file-stride", type=float, default=90.0, help="... 기체 i 는 기록에서 (i - 1) x 이 값만큼 늦게 시작한다")
    ap.add_argument("--trim-wander-file-mean", default="remove", choices=("remove", "keep"))
    ap.add_argument("--trim-wander-scale", type=float, default=1.0, help="... 재생하는 기록의 배율")
    ap.add_argument("--kill-uav", type=int, default=0, help="이웃 손실 시험: 이 기체의 노드를 멈춘다 (SIGTERM) ...")
    ap.add_argument("--kill-at", type=float, default=15.0, help="... UAV 1 이 임무 시작을 기록한 뒤 이 벽시계 초가 지나면")
    ap.add_argument("--nodes", default="auto", choices=("auto", "manual"),
                    help="manual (리허설 = 실기 절차): Isaac, PX4, agent 만 띄우고 기다린다. 기체 노드 "
                         "(scripts/field/uav_up.sh N FLIGHT --sitl OUT)와 지상 도구(scripts/field/ground.sh FLIGHT "
                         "--sitl OUT)는 사람이 띄운다. --pilot human 포함. Ctrl-C 로 Isaac 을 끄고 기록을 합친다")
    ap.add_argument("--flight", default=None, help="config/field_flights.yaml 의 비행 이름 (S1.., M1.., V1..): --uavs 를 정하고, "
                    "세로 비행이면 --leaders / --leader-size / --traj 도 정한다 (--nodes manual 과 함께 쓰면 리허설)")
    ap.add_argument("--ctrl", "--pos", "-pos", dest="ctrl", default=None,
                    help="--flight 와 함께: position 제어기 lqi | hinf | mpc | smc (attitude 는 --att, 기본은 그 비행의 smc). "
                         "px4 = containment 기준을 PX4 자체 position PID 로 따라간다 (attitude 도 언제나 PX4)")
    ap.add_argument("--atk", default=None, help="--flight 와 함께: 공격받는 기체 1 | all | 2,3")
    ap.add_argument("--radius", type=float, default=None, help="--flight 와 함께: 원 반지름 [m] (S, HC, VC)")
    ap.add_argument("--side", type=float, default=None, help="--flight 와 함께: 사각형 한 변 [m] (HS, VS)")
    ap.add_argument("--length", "--len", "-len", dest="length", type=float, default=None,
                    help="--flight 와 함께: 직선 비행 길이 [m] (VL)")
    ap.add_argument("--laps", type=float, default=None, help="--flight 와 함께: GO 한 번의 바퀴 수")
    ap.add_argument("--kind", default=None, help="--flight 와 함께: attack 신호 sine | gamma2 | gamma16")
    ap.add_argument("--view", default=None, choices=("headless", "gui", "follow"),
                    help="Isaac 창: headless (창 없음, 자동 run 의 기본), gui (창), follow (창 + 카메라가 기체를 따라간다. "
                         "--nodes manual 리허설의 기본)")
    ap.add_argument("--follow-az", type=float, default=None, help="follow 에서 카메라가 있는 방위 [deg, ENU]")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.flight:
        import yaml as _y
        fl = _y.safe_load(open(os.path.join(ROOT, "config", "field_flights.yaml"), encoding="utf-8"))
        if a.flight.upper() not in fl:
            ap.error(f"unknown flight {a.flight!r}: {', '.join(fl)}")
        sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
        from node_cmd import resolve
        try:
            f = resolve(a.flight.upper(), a.ctrl, a.atk, a.radius, a.side, a.laps, a.kind, a.length,
                        a.att if a.att in ("smc", "lqi", "px4") else None)
        except ValueError as e:
            ap.error(str(e))
        if a.atk:
            a.set = [f"multi.attack_uavs={'all' if f['attack'] == 'all' else list(f['attack'])}"] + list(a.set)
        a.uavs = int(f["uavs"])
        if f.get("layout"):
            a.leaders = str(f["layout"])
            if a.leader_size is None:                  # 명령줄의 --leader-size 가 우선
                a.leader_size = float(f.get("size", 10.0))
            if f.get("height") is not None and a.leader_height is None:
                a.leader_height = float(f["height"])
            if f.get("start_r") is not None and a.start_r is None:
                a.start_r = float(f["start_r"])
        if f.get("path"):
            a.traj = str(f["path"])
            from node_cmd import path_sets
            a._path = path_sets(str(f["path"]), f.get("laps"), f.get("radius"), f.get("side"),
                                f.get("length"))                                          # (sets, cap, window)
        a.set = [str(x) for x in (f.get("sets") or [])] + list(a.set)
        a.controller, a.att = str(f["controller"]), (a.att or str(f["att"]))   # --att 가 비행 설정보다 우선
    a.pos_px4 = a.controller == "px4"                  # PX4 position PID 가 containment 기준을 따라 난다
    if a.pos_px4:
        if a.att not in (None, "px4"):
            ap.error(f"--pos px4 flies with PX4's attitude only (--att px4), not --att {a.att}")
        from node_cmd import PX4_POS_SHADOW
        a.controller, a.att = PX4_POS_SHADOW, "px4"    # 노드의 그림자 계산(기록용 position 출력)에 position 제어기가 필요하다
    if a.att is None:                                  # --att 를 주지 않았고 --flight 도 없으면 px4
        a.att = "px4"
    if a.vehicle == "stock" and a.att != "px4":
        ap.error("our attitude controllers (wiring C) fly the twin: --vehicle stock goes with --att px4 only")
    a.twin = a.vehicle == "twin" or (a.vehicle is None and a.att != "px4")
    if a.lockstep == "on" and a.att != "px4":
        ap.error("wiring C cannot be locked to PX4 (--lockstep on goes with --att px4 only)")
    if a.link_delay_ms is not None and a.att == "px4":
        ap.error("--link-delay-ms delays OUR thrust / torque messages (wiring C): it has no meaning with --att px4")
    if a.link_jitter_ms is not None and a.link_delay_ms is None:
        ap.error("--link-jitter-ms goes with --link-delay-ms")
    if a.trim_wander and a.trim_wander_file:
        ap.error("--trim-wander (sine) and --trim-wander-file (record) are one or the other")
    if a.trim_wander_file and not os.path.exists(a.trim_wander_file):
        ap.error(f"--trim-wander-file: no such file {a.trim_wander_file}")
    if (a.trim_wander or a.trim_wander_file) and not a.twin:
        ap.error("--trim-wander is a torque on the aligned vehicle (inertia x angular acceleration): it needs --vehicle twin")
    if a.hover_only < 0.0 or (a.hover_only and a.attack_key):
        ap.error("--hover-only wants a positive number of seconds and no --attack-key")
    if a.profile is None:
        a.profile = os.path.join(ROOT, "config", "profiles", {1: "sitl_swarm1_local45.yaml", 3: "sitl_swarm3_local45.yaml",
                                                             4: "sitl_swarm_local45.yaml"}[a.uavs])
    if a.leaders or a.leader_size or a.start_r:                # leader hull 과 시작점을 swarm_layout 에서 만든다
        from ros2_pegasus_isaac.swarm_layout import KINDS, overrides
        kind = a.leaders or KINDS[a.uavs][0]
        size = a.leader_size or (10.0 if a.uavs == 3 else 4.0)
        a.set = overrides(a.uavs, kind, size, a.start_r, z=-a.leader_height if a.leader_height is not None else -5.0) + list(a.set)
    if a.nodes == "manual":
        a.pilot = "human"
        if a.att == "px4":                             # manual 리허설은 정합 기체(wiring C)로 띄운다
            a.att = "lqi"
        a.sim_max = max(a.sim_max, 3600.0)             # 사람이 진행하므로 길게 둔다. 시동 한 번에 여러 비행
        if a.view is None:
            a.view = "follow"                          # 리허설은 카메라가 기체를 따라가며 보여 준다
    if a.pilot == "human":
        a.start = "go"
        a.node_timeout = max(a.node_timeout, 1800.0)
    import yaml

    from common.params import load_profile
    from portfolio_containment import TRAJ as _TRAJ
    TRAJ = {**_TRAJ, **TRAJ_EXTRA}
    from ros2_pegasus_isaac.swarm_core import merge_runs, px4_domain, swarm_cfg
    env_cfg = yaml.safe_load(open(os.path.join(ROOT, "config", "sitl_env.yaml"), encoding="utf-8"))
    psets, pdur, pwin = getattr(a, "_path", None) or (TRAJ[a.traj][0], TRAJ[a.traj][1], TRAJ[a.traj][2])
    if a.hover_only:                                   # 경로 대신 S 초 호버 (배치,
        psets = [x for x in psets if not x.startswith("trajectory.")] + [      # 중심 / heading 설정은 그대로)
            "trajectory.pattern=hover", f"trajectory.hover.duration={a.hover_only:g}"]
        pdur, pwin = a.hover_only + 8.0, (0.0, 0.0)
    t0, t1 = a.window or pwin
    if a.attack_key == "auto":                         # 경로 자체의 구간 (U: 길이의 3/7 .. 5/7)
        a.attack_key = f"{t0:g},{t1:g}"
    if a.frame is None:
        a.frame = "start" if a.uavs == 1 else "spawn"
    if a.frame == "start" and a.uavs != 1:
        ap.error("--frame start is for one vehicle (single tracking)")
    dur = float(a.duration or pdur)
    sets = list(psets) + [f"sim.duration={dur:g}", f"multi.swarm.frame={a.frame}", f"multi.swarm.start={a.start}"]
    if a.link_delay_ms is not None:                    # 실기 Jetson - FC 링크 지연 모사 (wiring C)
        sets.append(f"node.link_delay.ms={a.link_delay_ms:g}")
        if a.link_jitter_ms is not None:
            sets.append(f"node.link_delay.jitter_ms={a.link_jitter_ms:g}")
    if a.attack_key:                                   # 리허설 / 실기와 같은 지상 attack 키:
        sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))   # 모든 기체가 실기 한계를 씌운
        from node_cmd import ATTACK_SETS                              # attack 블록을 갖고, 지상이 신호와 기체를 고른다
        # 명령줄 --set 을 실기 블록 뒤에 둬서 --set attack.w_max=1.0 같은 값이 실기 한계에 덮이지 않게 한다.
        # 모든 기체가 attack 준비 상태로 남도록 'all' 을 마지막에 둔다
        sets += list(ATTACK_SETS) + list(a.set) + ["multi.attack_uavs=all"]
    elif a.scenario == "none":
        sets += list(a.set) + ["attack.enabled=false"]
    else:
        sets += list(a.set) + ["attack.enabled=true", "attack.profile=sine", f"attack.window.t0={t0:g}",
                               f"attack.window.t1={t1:g}", f"multi.attack_phase_deg=[{a.phase}]"]
    if a.phase == "auto":                              # N 은 profile 에서 읽는다 (3 또는 4 대)
        n0 = len(load_profile(a.profile, list(a.set))["multi"]["start_p"])
        sets = [x if not x.startswith("multi.attack_phase_deg=") else f"multi.attack_phase_deg=[{','.join(str(75 * k) for k in range(n0))}]"
                for x in sets]
    if a.att != "px4":                                 # wiring C 설정 (sitl_multi_C_local45.yaml 과 같다).
        sets = WIRING_C_SETS(a.att) + sets             # 뒤에 오는 --set 이 우선한다
    else:
        if a.twin:                                     # PX4 attitude 아래의 정합 기체
            sets = TWIN_A_SETS + sets
        if a.pos_px4:                                  # PX4 position PID 에 containment 기준을 준다
            from node_cmd import PX4_POS_SETS
            sets = PX4_POS_SETS + sets
    cfg = load_profile(a.profile, sets)
    cfg["controller"] = a.controller
    n = len(cfg["multi"]["start_p"])
    if n != a.uavs and not any(x.startswith("multi.start_p=") for x in sets) and a.profile.endswith(("sitl_swarm1_local45.yaml", "sitl_swarm3_local45.yaml", "sitl_swarm_local45.yaml")):
        print(f"[run_isaac_swarm] REFUSED: --uavs {a.uavs} but the profile has {n} vehicles", file=sys.stderr)
        return 2
    doms = [px4_domain(cfg, i) for i in range(n)]
    sw = swarm_cfg(cfg)
    name = f"{a.controller}_{a.scenario}_{a.frame}_{time.strftime('%m%d_%H%M%S')}"
    out = a.out or os.path.join(ROOT, "results", "swarm_isaac", name)
    moved = None
    if a.nodes == "manual" and not a.dry:
        moved = set_aside_old_run(out)          # 예전 run 의 swarm.json 이 남아 있으면 새 리허설이 바로 끝난다
    sim_dir = os.path.join(out, "sim")
    log_lines = []

    def log(msg):
        line = f"[run_isaac_swarm {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_lines.append(line)

    if moved:
        log(f"the folder held an earlier run: moved to {moved}")
    spawn = ";".join(f"{p[0]:g},{p[1]:g}" for p in cfg["multi"]["start_p"])
    unlocked = a.lockstep == "off" or str(cfg.get("wiring", "A")).upper() in ("C", "D")
    lock = "--no-lockstep" if unlocked else ""
    if a.twin:                                         # 기본 Iris 대신 정합 기체
        from run_isaac_containment import twin_args
        lock += " " + twin_args(cfg)
    view = a.view or "headless"
    view_args = {"headless": "--headless", "gui": "", "follow": "--follow"}[view] + (
        f" --follow-az {a.follow_az:g}" if (view == "follow" and a.follow_az is not None) else "")
    if view != "headless" and not os.environ.get("DISPLAY"):
        log("no DISPLAY: the Isaac window cannot open here -> headless (run from the desktop for --view gui | follow)")
        view_args = "--headless"
    sim_cmd = (f"{rc.ROS_SETUP}; MicroXRCEAgent udp4 -p 8888 > {shlex.quote(sim_dir)}/agent.log 2>&1 & "
               f"cd {shlex.quote(ROOT)} && exec \"$HOME/isaacsim/python.sh\" ros2_pegasus_isaac/isaac_multi.py "
               f"--spawn-ne={shlex.quote(spawn)} {view_args} --speed {a.speed:g} --physics-hz {a.physics_hz:g} "
               f"--px4-domains {','.join(map(str, doms))} --out {shlex.quote(sim_dir)} --max-time {a.sim_max:g} {lock} "
               f"--sensor-noise {a.sensor_noise}" + (f" --sensor-noise-scale {a.sensor_noise_scale:g}" if a.sensor_noise_scale is not None else "")
               + (f" --sensor-noise-file {shlex.quote(os.path.abspath(a.sensor_noise_file))}" if a.sensor_noise_file else "")
               + (f" --trim-wander={shlex.quote(a.trim_wander)} --trim-wander-period {a.trim_wander_period:g} "
                  f"--trim-wander-seed {a.trim_wander_seed}" if a.trim_wander else "")
               + (f" --trim-wander-file {shlex.quote(os.path.abspath(a.trim_wander_file))} --trim-wander-file-t0 {a.trim_wander_file_t0:g} "
                  f"--trim-wander-file-stride {a.trim_wander_file_stride:g} --trim-wander-file-mean {a.trim_wander_file_mean} "
                  f"--trim-wander-scale {a.trim_wander_scale:g}" if a.trim_wander_file else ""))
    node_cmd = lambda i: (f"{rc.ROS_SETUP}; cd {shlex.quote(ROOT)} && exec python3 -u -m ros2_pegasus_isaac.swarm_main "   # noqa: E731
                          f"--uav {i + 1} --profile {shlex.quote(a.profile)} --controller {a.controller} --mode sitl "
                          f"--pilot {a.pilot} "
                          f"--out {shlex.quote(os.path.join(out, f'uav{i + 1}'))} " + " ".join(f"--set {shlex.quote(s)}" for s in sets))
    air = {}
    for kv in a.px4_param_air:
        k, _, v = kv.partition("=")
        if not k.strip() or not v.strip():
            ap.error(f"--px4-param-air wants NAME=VALUE, got {kv!r}")
        air[k.strip()] = v.strip()
    if air and (a.pilot == "human" or a.nodes == "manual"):
        ap.error("--px4-param-air is for the unattended runs (surrogate pilot, the runner's own nodes)")
    ground_cmd = (f"{rc.ROS_SETUP}; cd {shlex.quote(ROOT)} && exec python3 -u -m ros2_pegasus_isaac.swarm_ground "
                  f"--profile {shlex.quote(a.profile)} --auto-go 2 --out {shlex.quote(os.path.join(out, 'ground'))} "
                  + (f"--auto-attack {a.attack_key} --attack-kind {a.kind or 'sine'} --attack-uavs {a.atk or '1'} "
                     if a.attack_key else "")
                  + " ".join(f"--set {shlex.quote(s)}" for s in sets))
    if a.dry:
        log(f"DRY  sim : {sim_cmd}")
        for i in range(n):
            log(f"DRY  uav{i + 1}: ROS_DOMAIN_ID={doms[i]} {node_cmd(i)}")
        if a.pilot != "human" and (a.start == "go" or a.attack_key):
            log(f"DRY  ground: {ground_cmd}")
        px4 = dict(rc.TWIN_PX4) if a.twin else {}
        px4.update(dict(kv.split("=", 1) for kv in a.px4_param if "=" in kv))
        log("DRY  px4 : " + " ".join(f"{k}={v}" for k, v in px4.items()))
        if air:
            log("DRY  px4 in the air (every vehicle in OFFBOARD): " + " ".join(f"{k}={v}" for k, v in air.items()))
        log(f"DRY  shared domain {sw['domain_id']}, frame {a.frame}, vehicle {'twin' if a.twin else 'stock'}, "
            f"wiring {cfg.get('wiring')}, lockstep {'off' if unlocked else 'on'}, out {out}")
        return 0
    ok, why = rc.guard_wait(a.guard_wait, log)
    if not ok:
        log(f"REFUSED by the guard (nothing started):\n{why}")
        return 2
    os.makedirs(sim_dir, exist_ok=True)
    base_env = dict(os.environ, UAVCTL_LAUNCH_ID=time.strftime("%Y%m%d_%H%M%S"), PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", ROS_DOMAIN_ID=str(env_cfg["ros_domain_id"]))
    base_env.pop("ROS_LOCALHOST_ONLY", None)
    base_env.update({k: str(v) for k, v in (env_cfg.get("env") or {}).items()})
    if a.pilot == "human":                             # 실제 조종기 경로 (rc_bridge.py): RC_* 를 실기 FC 와 같게
        rcb = yaml.safe_load(open(os.path.join(ROOT, "config", "rc_bridge.yaml"), encoding="utf-8"))
        base_env.update({f"PX4_PARAM_{k}": str(v) for k, v in (rcb.get("px4_params") or {}).items()})
    if a.twin:                                         # 정합 기체의 PX4 쪽 설정 (thrust curve THR_MDL_FAC 0.78 ...). 없으면 PX4
        from run_isaac_containment import TWIN_PX4     # 와 자체 정규화가 보는 호버 추력이 달라서 (0.52 대 0.33)
        base_env.update({f"PX4_PARAM_{k}": str(v) for k, v in TWIN_PX4.items()})   # 기체가 떨어진다
    for kv in a.px4_param:
        k, _, v = kv.partition("=")
        if not k or not v:
            ap.error(f"--px4-param wants NAME=VALUE, got {kv!r}")
        base_env[f"PX4_PARAM_{k.strip()}"] = v.strip()
    with open(os.path.join(sim_dir, "engine.log"), "w") as lf:
        sim = subprocess.Popen(["bash", "-c", sim_cmd], env=base_env, stdout=lf, stderr=subprocess.STDOUT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    sid = sim.pid
    log(f"simulator session {sid}: {n} PX4 in domains {doms}, physics {a.physics_hz:g} Hz, waiting for their topics")
    status, met = "sim_fail", {}
    procs, ground = [], None
    try:
        for i in range(n):
            ns = "" if i == 0 else f"/px4_{i}"
            want = f"{ns}/fmu/out/vehicle_status,{ns}/fmu/out/vehicle_attitude"
            r = rc.sh(f"{rc.ROS_SETUP}; python3 -c {shlex.quote(rc.PROBE)} {shlex.quote(want)} {a.ready_timeout:g}",
                      env=dict(base_env, ROS_DOMAIN_ID=str(doms[i])))
            if r.returncode != 0 or sim.poll() is not None:
                log(f"UAV {i + 1}: PX4 topics did not appear in domain {doms[i]} (see {sim_dir}/engine.log)")
                return 3
            log(f"UAV {i + 1}: PX4 topics up in domain {doms[i]} ({ns or '/'})")
        time.sleep(a.settle)
        if a.nodes == "manual":
            return _manual(a, n, out, cfg, doms, sw, log)
        files = []
        for i in range(n):
            os.makedirs(os.path.join(out, f"uav{i + 1}"), exist_ok=True)
            f = open(os.path.join(out, f"uav{i + 1}", "node.log"), "w")
            files.append(f)
            procs.append(subprocess.Popen(["bash", "-c", node_cmd(i)], env=dict(base_env, ROS_DOMAIN_ID=str(doms[i])),
                                          stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        log(f"{n} vehicle nodes started (shared domain {sw['domain_id']})")
        if a.pilot == "human":
            log("HUMAN PILOT: in two other terminals run\n"
                f"   python3 -m ros2_pegasus_isaac.rc_bridge --js auto --n {n}     # one radio per vehicle (2/6/7호기)\n"
                f"   python3 -m ros2_pegasus_isaac.swarm_ground --profile {a.profile} --out {shlex.quote(os.path.join(out, 'ground'))} "
                + " ".join(f"--set {shlex.quote(s)}" for s in sets) + "\n"
                "   arm / take off / hover / OFFBOARD each vehicle with the transmitter, then g (GO), a (attack), h (hold)")
        elif a.start == "go" or a.attack_key:
            gf = open(os.path.join(out, "ground.log"), "w")
            files.append(gf)
            ground = subprocess.Popen(["bash", "-c", ground_cmd], env=base_env, stdout=gf, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL)
            log("ground station started (auto GO 2 s after everybody is ready)")
        t_end = time.time() + (a.node_timeout + dur) / min(a.speed, 1.0)
        t_start, killed = None, False
        air_done = None if air else []
        while time.time() < t_end and any(p.poll() is None for p in procs):
            time.sleep(0.5 if air_done is None else 1.0)
            if air_done is None:
                try:
                    up = all("OFFBOARD entered" in open(os.path.join(out, f"uav{i + 1}", "node.log"), errors="replace").read()
                             for i in range(n))
                except OSError:
                    up = False
                if up:
                    air_done = px4_param_set(sid, air, log)
                    good = sorted(set(k for k, _, _, ok in air_done if ok))
                    log(f"in the air (every vehicle in OFFBOARD): set {air} on {len(set(k for k, *_ in air_done))} PX4 "
                        f"instances ({'ok' if air_done and all(x[3] for x in air_done) else 'FAILED'}, instances {good})")
            if a.kill_uav and not killed:
                if t_start is None:
                    try:
                        if "mission start" in open(os.path.join(out, "uav1", "node.log"), errors="replace").read():
                            t_start = time.time()
                    except OSError:
                        pass
                elif time.time() - t_start >= a.kill_at:
                    procs[a.kill_uav - 1].terminate()
                    killed = True
                    log(f"neighbour-loss test: UAV {a.kill_uav}'s node stopped {a.kill_at:g} s after the mission start")
        for p in procs + ([ground] if ground is not None else []):
            if p.poll() is None:
                p.terminate()
        for p in procs + ([ground] if ground is not None else []):
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for f in files:
            f.close()
        codes = [p.returncode for p in procs]
        arr, met = merge_runs([os.path.join(out, f"uav{i + 1}") for i in range(n)], cfg)
        if arr:
            import numpy as np
            from controllers.containment import ContainmentReference  # noqa: F401
            np.savez_compressed(os.path.join(out, "multi.npz"), **arr)
        met.update({"node_exit": codes, "controller": "px4" if a.pos_px4 else a.controller, "scenario": a.scenario,
                    "frame": a.frame, "px4_domains": doms, "swarm_domain": sw["domain_id"], "physics_hz": a.physics_hz,
                    # 이 run 의 비행 조건 (U run 끼리 비교할 때 쓴다)
                    "att": a.att, "wiring": str(cfg.get("wiring")), "vehicle": "twin" if a.twin else "stock",
                    "lockstep": not unlocked, "flight": a.flight, "hover_only_s": a.hover_only or None,
                    "attack_key": a.attack_key or None, "attack_kind": (a.kind or "sine") if a.attack_key else None,
                    "attack_uavs": a.atk if a.attack_key else None, "link_delay": cfg["node"].get("link_delay"),
                    "sensor_noise": a.sensor_noise, "sensor_noise_scale": a.sensor_noise_scale,
                    "sensor_noise_file": a.sensor_noise_file, "px4_param": list(a.px4_param), "set": list(a.set),
                    "px4_param_air": dict(air), "px4_param_air_done": [list(x) for x in (air_done or [])],
                    "trim_wander": ({"pp_rad_s2": [float(x) for x in a.trim_wander.split(",")], "period_s": a.trim_wander_period,
                                     "seed": a.trim_wander_seed} if a.trim_wander else None),
                    "trim_record": ({"file": os.path.abspath(a.trim_wander_file), "t0_s": a.trim_wander_file_t0,
                                     "stride_s": a.trim_wander_file_stride, "mean": a.trim_wander_file_mean,
                                     "scale": a.trim_wander_scale} if a.trim_wander_file else None)})
        with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fm:
            json.dump(met, fm, indent=2, default=float)
        status = ("node_fail" if not (arr and all(c == 0 for c in codes))
                  else "diverged" if met.get("diverged") else "ok")
        log(f"nodes exit {codes}, {status} {met.get('diverge_reason', '')}; metrics {os.path.join(out, 'metrics.json')}")
    finally:
        for p in procs + ([ground] if ground is not None else []):     # 노드를 남겨 두지 않는다
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        rc.stop_session(sid, log, keep_logs_to=sim_dir)
        with open(os.path.join(out, "run.log"), "a", encoding="utf-8") as fl:
            fl.write("\n".join(log_lines) + "\n")
    return 0 if status == "ok" else 4


def set_aside_old_run(out: str):
    """--nodes manual 은 모든 uav<n>/swarm.json 을 기다린다. 예전 run 의 폴더를 다시 쓰면 그 파일이 이미 있어 Isaac 이
    뜨자마자 멈춘다. 그런 폴더는 OUT_prevHHMMSS 로 옮기고(지우지 않는다) 새 이름을 돌려준다. 아니면 None."""
    old = [os.path.join(out, x) for x in ("uav1", "uav2", "uav3", "uav4", "ground", "multi.npz")]
    if not any(os.path.exists(x) for x in old):
        return None
    dst = f"{out.rstrip(os.sep)}_prev{time.strftime('%H%M%S')}"
    os.rename(out, dst)
    return dst


def finished_nodes(out: str, n: int, since: float) -> list:
    """`since` 이후에 쓴 uav<n>/swarm.json 이 있는지 (이번 리허설에서 끝난 노드)."""
    done = []
    for i in range(n):
        f = os.path.join(out, f"uav{i + 1}", "swarm.json")
        done.append(os.path.exists(f) and os.path.getmtime(f) >= since - 1.0)
    return done


def _manual(a, n, out, cfg, doms, sw, log) -> int:
    """--nodes manual: PX4 가 떠 있는 상태에서 사람이 실기 때처럼 기체 노드를 띄운다. 여기서는 기다렸다가 기록을 합친다."""
    from ros2_pegasus_isaac.swarm_core import merge_runs
    o = shlex.quote(os.path.abspath(out))
    lines = ["Isaac 이 떴다 (PX4 " + ", ".join(f"{i + 1}: 도메인 {d}" for i, d in enumerate(doms)) + ").  이제 실기와 같은 순서:",
             f"  터미널: python3 -m ros2_pegasus_isaac.rc_bridge --js auto --n {n}   # USB 조종기, 기체마다 하나 (UAV 1 = 2호기, 2 = 6호기, 3 = 7호기)"]
    lines += [f"  터미널: scripts/field/uav_up.sh {i + 1} <비행> --sitl {o}"
              for i in range(n)]
    lines += ["  (리허설의 기체 노드는 그 터미널에서 바로 돈다: Ctrl-C 나 터미널 닫기로 끝. 남은 것 정리: scripts/field/reset.sh)"]
    lines += [f"  터미널: scripts/field/ground.sh <비행> --sitl {o}",
              "  <비행> = config/field_flights.yaml 의 이름 (방: S 는 1 대, HC HS VC VS 는 3 대: 이 실행의 --flight / --uavs 와 맞출 것)",
              "  비행이 끝나도 Isaac 은 그대로 (다음 비행: 기체 터미널에서 노드를 다시). 다 끝나면 착륙 -> 여기서 Ctrl-C 또는 scripts/field/reset.sh"]
    msg = "\n".join(lines)
    log(msg)
    with open(os.path.join(out, "REHEARSAL.txt"), "w", encoding="utf-8") as f:
        f.write(msg + "\n")
    t0 = time.time()
    # 모든 노드가 끝나도 멈추지 않는다. 조종사가 시동 한 번에 여러 비행을 한다 (OFFBOARD 를 끄면 노드가 끝나고,
    # 다음 비행은 노드를 새로 띄운다). Isaac 은 여기서 Ctrl-C (또는 scripts/field/reset.sh) 로 끈다.
    try:
        announced = False
        while True:
            time.sleep(2.0)
            if all(finished_nodes(out, n, t0)) and not announced:
                announced = True
                log("every node finished: Isaac keeps running (next flight: start the nodes again; "
                    "end: land, then Ctrl-C here or scripts/field/reset.sh)")
            elif not all(finished_nodes(out, n, t0)):
                announced = False
            if time.time() - t0 > a.sim_max + a.node_timeout:
                log("time limit: stopping Isaac")
                break
    except KeyboardInterrupt:
        log("Ctrl-C: stopping Isaac")
    dirs = [os.path.join(out, f"uav{i + 1}") for i in range(n)]
    have = [d for d in dirs if os.path.exists(os.path.join(d, "swarm.json"))]
    if len(have) != n:
        log(f"only {len(have)}/{n} vehicles left a log ({', '.join(os.path.basename(d) for d in have) or 'none'}): no merge")
        return 4
    arr, met = merge_runs(dirs, cfg)
    if arr:
        import numpy as np
        np.savez_compressed(os.path.join(out, "multi.npz"), **arr)
    met.update({"node_exit": "manual", "controller": "see uav<n>/node args", "scenario": "rehearsal", "frame": a.frame,
                "px4_domains": doms, "swarm_domain": sw["domain_id"], "physics_hz": a.physics_hz})
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fm:
        json.dump(met, fm, indent=2, default=float)
    log(f"merged -> {os.path.join(out, 'multi.npz')}, metrics.json  (그림: python3 scripts/plot_swarm_flight.py {out})")
    return 0 if arr else 4


if __name__ == "__main__":
    sys.exit(main())
