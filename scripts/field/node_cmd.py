#!/usr/bin/env python3
"""비행 FLIGHT (config/field_flights.yaml)에서 기체 N 이 띄울 swarm_main 명령을 출력한다. 실기와 Isaac rehearsal 공통.

    python3 scripts/field/node_cmd.py N FLIGHT                 # 기체 N 의 Jetson 에서 (실기)
    python3 scripts/field/node_cmd.py N FLIGHT --sitl OUT      # 이 PC 의 Isaac rehearsal (run_isaac_swarm --nodes manual)

scripts/field/uav_up.sh 가 쓴다. stdout 에 셸 명령 한 줄을 내고 (ROS_DOMAIN_ID = 10 + N 은 호출하는 쪽이 정한다),
오류는 stderr 에 쓰고 종료 코드 2 로 끝난다. 실기의 wiring C 는 그 Jetson 의 bench 시험을 통과한 뒤에만 허용한다.
통과 표시 ~/.uav_field_c_ok 는 프로펠러 없는 bench 시험 뒤 손으로 만든다 (docs/FIELD_SETUP.md 5 절).
표시가 없으면 노드가 wiring C 를 거부한다.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)          # --sets 는 PYTHONPATH 에 ROS 환경이 없어도 저장소 package 를 import 해야 한다
C_OK = os.path.expanduser("~/.uav_field_c_ok")
# 운용자가 켜는 공격 설정. 실기와 rehearsal 이 같고, field_swarm1/3.yaml 의 attack.* 값과 같다
ATTACK_SETS = ["attack.enabled=true", "attack.profile=sine", "attack.trigger=rc", "attack.rc.source=ground",
               "attack.w_max=0.5", "attack.gain=0.4",
               "attack.rc.max_s=60"]          # 한 번 켠 공격은 최대 60 s 유지된다


def flights() -> dict:
    import yaml
    return yaml.safe_load(open(os.path.join(ROOT, "config", "field_flights.yaml"), encoding="utf-8"))


ATT_CHOICES = ("smc", "lqi", "px4")   # attitude loop 는 -att 로 따로 고른다. 기본 smc (SMC + DOB).
#                                       px4 = PX4 자체 attitude + rate loop (wiring A), 여기서는 SITL 전용
# position "px4" = PX4 자체 position PID 가 containment 기준을 따라간다 (노드는 position + velocity setpoint 를 보내는
# wiring px4, attitude 도 항상 PX4). 노드는 shadow 계산용 position 제어기가 따로 필요하다: PX4_POS_SHADOW.
# node.px4_baseline.attack: 공격 w 를 같은 setpoint 의 acceleration feed-forward 에 더한다 (ā = a_PX4 + w).
# 자체 제어기에서 공격을 넣는 자리와 같다.
PX4_POS_SHADOW = "lqi"
PX4_POS_SETS = ["wiring=px4", "node.px4_baseline.acc_ff=false", "node.px4_baseline.attack=true"]


def resolve(flight: str, ctrl: str | None = None, atk: str | None = None, radius=None, side=None, laps=None,
            kind=None, length=None, att: str | None = None) -> dict:
    """비행 항목에 명령줄에서 고른 값을 얹어 돌려준다.
    ctrl: position 제어기 lqi | hinf | mpc | smc | px4 (-pos)
    att: attitude 제어기 smc | lqi | px4 (-att). 비행 기본값은 position 제어기와 상관없이 smc (SMC + DOB)
    atk: 1 | all | 2,3 (운용자의 a 키가 공격하는 기체)
    radius [m]: 원 경로, side [m]: 사각형 경로의 한 변 또는 U 경로의 옆 구간,
    length [m]: 직선 경로의 길이 또는 U 경로(room_u)의 앞 구간, laps: GO 한 번의 바퀴 수, kind: 공격 신호
    여기서 고른 값은 run 이름에 붙는다 (run_name. 비행 기본값이 아닌 attitude 는 _att<name>).
    -pos px4 (PX4 position PID, SITL)는 항상 -att px4 와 같이 난다. -att px4 는 자체 position 제어기 아래에 PX4 attitude."""
    fl = flights()
    if flight not in fl:
        raise ValueError(f"unknown flight {flight!r}: one of {', '.join(fl)} (config/field_flights.yaml)")
    f = dict(fl[flight])
    if ctrl:
        if ctrl not in ("lqi", "hinf", "mpc", "smc", "lqr", "px4"):
            raise ValueError(f"position controller (-pos) {ctrl!r}: lqi | hinf | mpc | smc | px4")
        f["controller"] = ctrl
    if str(f["controller"]) == "px4":             # PX4 position 은 항상 PX4 attitude 와 같이 난다
        if att not in (None, "px4"):
            raise ValueError(f"-pos px4 flies with PX4's attitude only (-att px4), not -att {att}")
        att = "px4"
    att_default = str(f.get("att", "smc"))
    if atk:
        f["attack"] = "all" if str(atk) == "all" else [int(x) for x in str(atk).split(",")]
        f["_atk_cli"] = True
    tag = []
    path = str(f.get("path", ""))
    if radius is not None:
        if path != "room_circle":
            raise ValueError(f"-r/--radius is for the circle flights (path room_circle), not {flight} ({path})")
        f["radius"] = float(radius)
        tag.append(f"r{float(radius):g}")
    if side is not None:
        if path not in ("room_square", "room_u"):
            raise ValueError(f"-s/--side is for the square / U flights (path room_square, room_u), not {flight} ({path})")
        f["side"] = float(side)
        tag.append(f"s{float(side):g}")
    if length is not None:                        # 직선 비행 (VL) 의 길이, U 비행의 앞 구간 [m]
        if path not in ("room_line", "room_u"):
            raise ValueError(f"-L/--length is for the straight / U flights (path room_line, room_u), not {flight} ({path})")
        f["length"] = float(length)
        tag.append(f"L{float(length):g}")
    if laps is not None:
        if path == "room_line":
            raise ValueError(f"-l/--laps does not apply to the straight flight {flight} (one pass; -len sets its length)")
        if path == "room_u" and float(laps) != 1.0:
            raise ValueError(f"-l/--laps does not apply to the U flight {flight} (one pass; -len and -s set its legs)")
        f["laps"] = float(laps)
        tag.append(f"l{float(laps):g}")
    if kind is not None:                          # 공격 신호 (attack/presets.py), 기본 sine
        sys.path.insert(0, ROOT)
        from attack.presets import preset_name
        k = preset_name(str(kind))
        if k is None:
            raise ValueError(f"-k/--kind {kind!r}: sine | gamma2 | gamma16")
        f["attack_kind"] = k                     # 기체가 처음 쓰는 신호. 실제 신호는 지상의 a 키가 고른다
    if att:                                       # attitude 제어기를 따로 고른다
        if att not in ATT_CHOICES:
            raise ValueError(f"attitude controller (-att) {att!r}: {' | '.join(ATT_CHOICES)}")
        f["att"] = att
        if att != att_default:
            tag.append(f"att{att}")
    f["_tag"] = tag
    return f


def run_name(flight: str, f: dict, date: str | None = None) -> str:
    """Jetson, 지상 노트북, fetch.sh 가 같이 쓰는 비행 이름: MMDD_FLIGHT_POSITIONCTRL[_rR][_sL][_LM][_lN][_attATT]
    (attitude 는 비행 기본값 smc 가 아닐 때만 붙는다). 공격은 비행 중 지상에서 신호와 기체를 고르므로 이름에 넣지 않는다."""
    extra = "".join(f"_{x}" for x in f.get("_tag", []))
    return f"{date or time.strftime('%m%d')}_{flight}_{f['controller']}{extra}"


def path_sets(path: str, laps=None, radius=None, side=None, length=None):
    """이름 붙은 평면 경로를 laps 바퀴 날 때의 --set 줄, 임무 상한 sim.duration [s], 공격 창 (t_on, t_off) [s].
    GO 한 번 = laps 바퀴. room_* 경로는 reference/room.py, 나머지는 run_isaac_swarm.TRAJ_EXTRA 에서 온다.
    circle 은 turns = laps, waypoint 는 닫힌 polyline 을 laps 번 잇는다.
    상한은 궤적 자체의 길이 (reference.make_trajectory) + 8 s. TRAJ_EXTRA 경로의 공격 창은 두 번째 바퀴부터 마지막 바퀴까지."""
    sys.path.insert(0, ROOT)
    if path == "room_line":                           # 직선, hover 지점이 가운데 (reference/room.py)
        from common.params import load_profile
        from reference import make_trajectory
        from reference.room import room_sets
        sets = room_sets(path, None, None, None, length)
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), sets)
        T = float(make_trajectory(cfg["trajectory"]).duration())
        return sets, round(T + 8.0), (round(0.2 * T, 1), round(0.85 * T, 1))
    if path == "room_u":                              # hover 지점에서 앞, 오른쪽, 뒤로 난다. 공격 창은
        from common.params import load_profile       # 경로 길이의 3/7 .. 5/7 (reference/room.py)
        from reference import make_trajectory
        from reference.room import room_sets, u_attack_window
        sets = room_sets(path, laps, None, side, length)
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), sets)
        T = float(make_trajectory(cfg["trajectory"]).duration())
        t_on, t_off, _ = u_attack_window(length, side)
        return sets, round(T + 8.0), (round(t_on, 2), round(t_off, 2))
    if path in ("room_circle", "room_square"):        # hover 지점이 중심 (reference/room.py)
        from common.params import load_profile
        from reference import make_trajectory
        from reference.room import room_sets
        sets = room_sets(path, laps, radius, side)
        cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), sets)
        T = float(make_trajectory(cfg["trajectory"]).duration())
        n = 1.0 if laps is None else float(laps)
        lead = 0.2 * T / (n + 1.0)                    # 나선 진입과 ramp 에 드는 시간의 대략값
        return sets, round(T + 8.0), (round(lead + (T - 2 * lead) / n, 1), round(T - lead, 1))
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from run_isaac_swarm import TRAJ_EXTRA
    sets, dur, win, _ = TRAJ_EXTRA[path]
    sets = list(sets)
    if laps is None or float(laps) == 1.0:
        return sets, float(dur), tuple(win)
    laps = float(laps)
    pat = next(x.split("=", 1)[1] for x in sets if x.startswith("trajectory.pattern="))
    if pat == "circle":
        sets = [x for x in sets if not x.startswith("trajectory.circle.turns=")] + [f"trajectory.circle.turns={laps:g}"]
    elif pat == "waypoint":
        if laps != int(laps):
            raise ValueError(f"path {path}: laps must be a whole number for a waypoint loop, got {laps:g}")
        k = next(i for i, x in enumerate(sets) if x.startswith("trajectory.waypoint.points="))
        pts = json.loads(sets[k].split("=", 1)[1])
        if pts[0] != pts[-1]:
            raise ValueError(f"path {path}: laps need a closed polyline (first point = last point)")
        full = pts + pts[1:] * (int(laps) - 1)
        keep = [full[0]]                          # 직선 위에 놓인 이음점 (변 가운데의 시작점)은 뺀다. 0 도짜리
        for i in range(1, len(full) - 1):         # 모서리도 corner 의 접선 길이를 차지하기 때문이다
            (ax, ay), (bx, by), (cx, cy) = keep[-1], full[i], full[i + 1]
            u, v = (bx - ax, by - ay), (cx - bx, cy - by)
            if abs(u[0] * v[1] - u[1] * v[0]) < 1e-9 and u[0] * v[0] + u[1] * v[1] > 0:
                continue
            keep.append(full[i])
        keep.append(full[-1])
        sets[k] = "trajectory.waypoint.points=" + json.dumps(keep, separators=(",", ":"))
    else:
        raise ValueError(f"path {path}: laps only for circle / waypoint, not {pat}")
    from common.params import load_profile
    from reference import make_trajectory
    cfg = load_profile(os.path.join(ROOT, "config", "profiles", "sitl_swarm3_local45.yaml"), sets)
    T = float(make_trajectory(cfg["trajectory"]).duration())
    lap = (T - 2.0) / laps
    return sets, round(T + 8.0), (round(2.0 + lap, 1), round(T - 1.0, 1))


def flight_sets(f: dict, sitl: bool) -> list:
    """비행의 leader 배치와 평면 경로 --set 줄 (키 layout / size / path). 노드와 그림이 같은 값을 쓴다.
    실기: profile 의 start_p 를 그대로 둔다 (UAV 1 의 EKF 원점 = mission frame 의 start_p[0]).
    SITL: layout 의 시작 위치를 쓴다 (기체마다 자기 자리 아래에서 spawn)."""
    out = []
    if f.get("layout"):
        from ros2_pegasus_isaac.swarm_layout import overrides
        z = -float(f["height"]) if f.get("height") is not None else -5.0     # height = leader 중심 높이 [m, 위 +], z 는 NED
        out += [s for s in overrides(int(f["uavs"]), str(f["layout"]), float(f.get("size", 10.0)),
                                     f.get("start_r"), z=z)
                if sitl or not s.startswith("multi.start_p=")]
    if f.get("path"):
        sets, dur, _ = path_sets(str(f["path"]), f.get("laps"), f.get("radius"), f.get("side"), f.get("length"))
        out += list(sets) + [f"sim.duration={dur:g}"]
    out += [str(x) for x in (f.get("sets") or [])]                       # 그 밖에 비행에 필요한 설정
    return out


def build(n: int, flight: str, sitl_out: str | None = None, date: str | None = None,
          ctrl: str | None = None, atk: str | None = None, radius=None, side=None, laps=None, kind=None,
          length=None, att: str | None = None) -> list:
    f = resolve(flight, ctrl, atk, radius, side, laps, kind, length, att)
    uavs = int(f["uavs"])
    if not 1 <= n <= uavs:
        raise ValueError(f"flight {flight} flies {uavs} vehicle(s): vehicle number must be 1..{uavs}, got {n}")
    # 모든 기체가 지상의 공격 키를 받을 준비를 한다 (신호와 기체는 지상에서 고른다).
    # 기체 쪽 명령의 -a 는 대상을 더 좁힌다
    atk = f.get("attack", "all") if f.get("_atk_cli") else "all"
    atk = "all" if atk == "all" else "[" + ",".join(str(int(x)) for x in atk) + "]"
    sitl = sitl_out is not None
    if sitl:
        prof = {1: "sitl_swarm1_local45.yaml", 3: "sitl_swarm3_local45.yaml"}[uavs]
        out = os.path.join(sitl_out, f"uav{n}")
    else:
        prof = {1: "field_swarm1.yaml", 3: "field_swarm3.yaml"}[uavs]
        out = os.path.join("results", "field", run_name(flight, f, date), f"uav{n}")
    sys.path.insert(0, ROOT)
    sets = flight_sets(f, sitl) + [f"multi.attack_uavs={atk}"]
    if not sitl and "px4" in (str(f["controller"]), str(f["att"])):
        raise ValueError("-pos px4 / -att px4 are for Isaac SITL runs only; field flights use "
                         "-att smc | lqi")
    if sitl:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from run_isaac_swarm import TWIN_A_SETS, WIRING_C_SETS   # twin 기체의 wiring C 설정 (이득, trim 편향, drag ff 1.0 등)
        wiring = (PX4_POS_SETS + TWIN_A_SETS if str(f["controller"]) == "px4" else
                  ["wiring=A"] + TWIN_A_SETS if f["att"] == "px4" else WIRING_C_SETS(f["att"]))
        sets += wiring + ATTACK_SETS + [f"multi.swarm.frame={'start' if uavs == 1 else 'spawn'}",
                                        "multi.swarm.start=go"]
        if uavs > 1:                                       # USB 조종기 하나로 세 기체를 차례로 띄우므로 더 오래 기다린다
            sets.append("multi.swarm.start_timeout_s=600")
    else:
        sets += ["wiring=C", f"att_controller={f['att']}"]
        if os.path.exists(C_OK):
            sets.append("field_c_allowed=true")
    if f.get("attack_kind"):                       # profile / ATTACK_SETS 뒤에 둔다. trigger rc 와 지상 키 설정은 그대로 남는다
        from attack.presets import PRESETS
        sets += [f"attack.{k}={str(v).lower() if isinstance(v, bool) else v}" for k, v in PRESETS[f["attack_kind"]].items()]
    cmd = ["python3", "-u", "-m", "ros2_pegasus_isaac.swarm_main", "--uav", str(n), "--mode", "sitl" if sitl else "field",
           "--profile", os.path.join("config", "profiles", prof), "--controller",
           PX4_POS_SHADOW if str(f["controller"]) == "px4" else str(f["controller"]), "--out", out]
    if sitl:
        cmd += ["--pilot", "human"]
    for s in sets:
        cmd += ["--set", s]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("n", type=int)
    ap.add_argument("flight")
    ap.add_argument("--sitl", metavar="OUT", default=None, help="Isaac rehearsal: run_isaac_swarm --nodes manual 의 run 폴더")
    ap.add_argument("--date", default=None, help="실기 기록 폴더 이름의 앞머리 (기본: 오늘의 MMDD)")
    ap.add_argument("--out-dir", action="store_true", help="기체 기록 폴더만 출력한다 (uav_up.sh 가 node.log 를 그곳에 tee 한다)")
    ap.add_argument("-pos", "--pos", "-c", "--ctrl", dest="ctrl", default=None,
                    help="position 제어기 lqi | hinf | mpc | smc (기본: 비행에 정한 값, -c 는 옛 이름); "
                         "px4 = PX4 자체 position PID (Isaac 전용)")
    ap.add_argument("-att", "--att", dest="att", default=None,
                    help="attitude 제어기 smc | lqi (기본: 비행에 정한 값, smc = SMC + DOB); "
                         "px4 = PX4 attitude loop (Isaac 전용)")
    ap.add_argument("-a", "--atk", default=None, help="공격받는 기체 1 | all | 2,3 (기본: 비행에 정한 값)")
    ap.add_argument("-r", "--radius", type=float, default=None, help="원 비행 (S, HC, VC): 반지름 [m] (기본 2)")
    ap.add_argument("-s", "--side", type=float, default=None,
                    help="사각형 비행 (HS, VS): 한 변 [m] (기본 4); U 비행 (VU, VU1): 옆 구간 [m] (기본 6)")
    ap.add_argument("-l", "--laps", type=float, default=None, help="GO 한 번의 바퀴 수 (기본: 비행에 정한 값, 3)")
    ap.add_argument("-k", "--kind", default=None, help="공격 신호 sine | gamma2 | gamma16 (기본 sine)")
    ap.add_argument("-L", "-len", "--len", "--length", dest="length", type=float, default=None,
                    help="직선 비행 (VL): 길이 [m] (기본 8); U 비행 (VU, VU1): 앞 구간 [m] (기본 9)")
    ap.add_argument("--run-name", action="store_true", help="run 이름 MMDD_FLIGHT_POS[_options] 만 출력하고 끝낸다")
    ap.add_argument("--sets", action="store_true", help="비행의 --set 줄만 출력한다 (한 줄에 하나; ground.sh, live3d 가 쓴다)")
    a = ap.parse_args(argv)
    if a.run_name:
        try:
            print(run_name(a.flight.upper(), resolve(a.flight.upper(), a.ctrl, a.atk, a.radius, a.side, a.laps, a.kind,
                                                     a.length, a.att), a.date))
        except ValueError as e:
            print(f"[node_cmd] {e}", file=sys.stderr)
            return 2
        return 0
    try:
        if a.sets:
            print("\n".join(flight_sets(resolve(a.flight.upper(), a.ctrl, a.atk, a.radius, a.side, a.laps, a.kind,
                                                 a.length, a.att), a.sitl is not None)))
            return 0
        cmd = build(a.n, a.flight.upper(), a.sitl, a.date, a.ctrl, a.atk, a.radius, a.side, a.laps, a.kind,
                    a.length, a.att)
    except ValueError as e:
        print(f"[node_cmd] {e}", file=sys.stderr)
        return 2
    if a.out_dir:
        print(cmd[cmd.index("--out") + 1])
        return 0
    if a.sitl is None and not os.path.exists(C_OK):
        print(f"[node_cmd] note: {C_OK} is missing -> the node will refuse wiring C (do the bench check first)",
              file=sys.stderr)
    print(" ".join(shlex.quote(x) for x in cmd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
