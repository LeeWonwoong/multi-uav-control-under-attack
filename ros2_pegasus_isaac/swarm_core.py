"""containment 기체 한 대를 자기 프로세스에서 돌리는 ROS 없는 핵심 (실기: Jetson 마다 하나, SITL: PX4 instance 마다 하나).

ros2_pegasus_isaac/multi_node.py 는 모든 기체를 한 프로세스에서 날리고 이웃 상태를 메모리에서 읽는다. 여기서는 기체마다
자기 PX4 옆에서 이 core 를 돌리고, 다른 기체는 상태 메시지로만 안다 (swarm_node.py 는 공용 ROS domain 으로, 시험은 메모리로
나른다). 제어 법칙은 같다: NodeCore, ContainmentReference, config/multi.yaml 의 같은 graph / leader / beta.

한 프로세스 형태에 더한 것 (config/multi.yaml swarm 블록):
  frame      PX4 마다 local NED 원점이 따로 있다. spawn: world = local + start_p (SITL, simulator 가 기체를 그 위치에 놓는다).
             gps: world = local + 공통 원점에서 기체 자신의 EKF 원점(vehicle_local_position ref_lat / ref_lon)까지의 NED offset
             (swarm.origin: 측량한 점, 또는 'uav1' = UAV 1 의 EKF 원점이며 UAV 1 이 메시지에 실어 보낸다).
             swarm.use_alt 가 아니면 Down offset 은 0 (GNSS 고도는 기체마다 몇 m 씩 다르다)
  clock      기체마다 mission 시각은 자기가 모두의 ready 를 본 때부터 잰 자기 연속 PX4 시각이다. 제어에는 시계 동기가
             필요 없다. 시작 순간은 network 지연만큼 다르다 (수십 ms, reference 로는 cm 수준)
  start      ready = TRACK 중 (wiring C/D 면 자체 attitude 제어기가 넘겨받은 뒤) 이고 frame 이 유효함. 모든 기체가 ready 가
             되기 전까지 각자 자체 제어기로 출발점을 유지한다 (multi_node.py 와 같음)
  neighbour  age = 메시지 도착 뒤 수신 쪽 벽시계 시간 (시계 동기 없음). age > stale_s, 메시지 없음, 또는 이웃이 HOLD / DONE /
             invalid frame 을 보고하면 그 이웃 대신 자리 s_j = (W x_leaders)_j 와 leader 의 속도, 가속도를 쓴다
             ("말이 없는 이웃은 그 자리로 대신한다"). 마지막 메시지에서 비행 중이던 이웃이 age > lost_s 면 lost_action 을
             따른다: hold (PX4 position hold 로 trip, 기본) 또는 spot (자리를 계속 쓴다). HOLD / DONE 을 알린 뒤 조용해진
             이웃은 "out" 으로 남고 trip 하지 않는다
  separation 듣는 이웃만이 아니라 어느 기체든 min_sep_m 보다 가까워지면 PX4 position hold 로 trip
메시지 (std_msgs/Float64MultiArray, 아래 FIELDS, 판 번호 VER): world position / velocity, 이웃이 feedforward 로 쓰는
가속도 (neighbor_ff), phase, ready, frame 유효, mission 시각, 자기 EKF 원점, sequence 번호.
"""
from __future__ import annotations

import copy
import json
import os
import threading
import time

from dataclasses import replace

import numpy as np

from common.geo import ned_offset
from common.types import Ref

from .node_core import NodeCore

VER = 5                                      # 메시지 판: 2 = + stage, 3 = + cn, ce (경로 중심), 4 = + atk (지금 attack 중),
#                                              5 = + yaw (지금 자기 heading, rad), hd (쓰고 있는 경로 heading, rad)
FIELDS = ("ver", "uav", "seq", "phase", "ready", "valid", "started", "mission_t", "px", "py", "pz", "vx", "vy", "vz",
          "ax", "ay", "az", "t_own", "ref_lat", "ref_lon", "ref_alt", "stage", "cn", "ce", "atk", "yaw", "hd")
STAGE = {"wait": 0, "gather": 1, "at_spot": 2, "mission": 3}   # GO 뒤 t = 0 자리에 모인 다음 mission 시작
IDX = {k: n for n, k in enumerate(FIELDS)}
PHASE_CODE = {"IDLE": 0, "ALIGN": 1, "TRACK": 2, "HOLD": 3, "DONE": 4}
STATUS = ("ok", "stale", "out", "none", "lost")          # 이웃의 최신 메시지를 쓰는 방식 (기록 코드 0..4)

SWARM_DEFAULTS = {"domain_id": 20, "px4_domain_base": 10, "topic": "/swarm/uav{n}/state", "frame": "spawn",
                  "origin": "uav1", "use_alt": False, "stale_s": 0.3, "lost_s": 1.5, "lost_action": "hold",
                  "min_sep_m": 1.0, "extrapolate": False, "start_timeout_s": 240.0, "px4_ns": "auto",
                  "start": "auto", "cmd_topic": "/swarm/cmd", "go_window_s": 3.0,
                  # GO 뒤 (start auto 면 'all ready' 뒤) 모든 기체는 먼저 mission 시각 0 의 자기 자리로 간다 (leader 정지).
                  # 자리의 tol_m 안에 hold_s 동안 있으면 stage at_spot 을 알린다. 모두가 dwell_s 동안 자리에 있으면
                  # mission 시계가 시작한다. GO 뒤 timeout_s 안에 다 모이지 않으면 PX4 position hold 로 trip.
                  # enabled false 면 GO 즉시 시작
                  "gather": {"enabled": False, "tol_m": 0.3, "hold_s": 2.0, "dwell_s": 3.0, "timeout_s": 30.0},
                  # 공통 frame 지면 위 최저 reference 높이 [m] (frame spawn / gps 의 z 기준은 이륙한 지면). 수렴하는 동안
                  # 이웃이나 낮은 virtual leader 가 containment reference 를 끌어내릴 수 있다. null = 끔
                  "ref_floor_m": 1.0,
                  # 원 / 사각형 경로의 중심을 출발 때 기체들이 hover 하는 위치에 맞춘다 (리허설과 실기 공통).
                  # hover = GO 가 기체들의 hover 무게중심 (north, east; 지상 도구가 상태 메시지에서 계산) 을 싣고, 모든
                  # node 가 leader home 을 그곳으로 옮긴다 (높이 유지). GO 를 놓친 기체는 이웃 메시지에서 받는다.
                  # config = multi.leaders.home
                  "centre": "config",
                  # 직선 비행 VL 용. hover = GO 가 기체들의 평균 기수 방향도 싣고, 모든 node 가 경로와 leader 배치를
                  # 경로 시작점 기준으로 그만큼 돌린다 (앞 = 기수 방향. 각 기체의 OFFBOARD heading 은 그대로).
                  # config = 설정값 그대로
                  "heading": "config"}
CMDS = ("go", "hold", "atk_on", "atk_off")             # 지상국에서 모든 기체로 (std_msgs/String "<cmd> <seq>")


def pack_cmd(kind: str, seq: int, centre=None, attack=None, heading=None) -> str:
    """'<kind> <seq>'. centre 가 있는 GO: 'go <seq> <north> <east>' (공통 frame 의 world NED, m). 지상에서 고른 attack 을
    싣는 attack on: 'atk_on <seq> <signal> <all | 1,3>' (attack = (signal, 'all' | [uav 번호]))."""
    if kind not in CMDS:
        raise ValueError(f"swarm command must be one of {CMDS}, got {kind!r}")
    if attack is not None:
        if kind != "atk_on":
            raise ValueError("only atk_on carries an attack choice")
        sig, who = attack
        who = "all" if who == "all" else ",".join(str(int(x)) for x in who)
        if not str(sig).isidentifier() or not who:
            raise ValueError(f"bad attack choice {attack!r}")
        return f"atk_on {int(seq)} {sig} {who}"
    if centre is not None:
        if kind != "go":
            raise ValueError("only GO carries a centre")
        cn, ce = (float(x) for x in centre)
        if not (np.isfinite(cn) and np.isfinite(ce)):
            raise ValueError(f"GO centre must be finite, got {centre}")
        if heading is not None and np.isfinite(float(heading)):          # 평균 기수 방향 [rad] 을 덧붙인다
            return f"go {int(seq)} {cn:.3f} {ce:.3f} {float(heading):.4f}"
        return f"go {int(seq)} {cn:.3f} {ce:.3f}"
    if heading is not None:
        raise ValueError("a GO heading needs the centre")
    return f"{kind} {int(seq)}"


def unpack_cmd(text):
    """(kind, seq), ('go', seq, (north, east)), ('go', seq, (north, east, heading)), ('atk_on', seq, (signal,
    'all' | [uav 번호])). 이 프로젝트의 명령 형식이 아니면 None."""
    parts = str(text).split()
    if (len(parts) not in (2, 4, 5) or parts[0] not in CMDS or (len(parts) == 4 and parts[0] not in ("go", "atk_on"))
            or (len(parts) == 5 and parts[0] != "go")):
        return None
    try:
        if len(parts) == 4 and parts[0] == "atk_on":
            who = "all" if parts[3] == "all" else [int(x) for x in parts[3].split(",")]
            if not parts[2].isidentifier() or (who != "all" and not who):
                return None
            return parts[0], int(parts[1]), (parts[2], who)
        if len(parts) in (4, 5):
            cn, ce = float(parts[2]), float(parts[3])
            if not (np.isfinite(cn) and np.isfinite(ce)):
                return None
            if len(parts) == 5:
                hd = float(parts[4])
                return (parts[0], int(parts[1]), (cn, ce, hd)) if np.isfinite(hd) else None
            return parts[0], int(parts[1]), (cn, ce)
        return parts[0], int(parts[1])
    except ValueError:
        return None


def swarm_cfg(cfg: dict) -> dict:
    user = dict((cfg.get("multi") or {}).get("swarm") or {})
    sw = dict(SWARM_DEFAULTS, **user)
    sw["gather"] = dict(SWARM_DEFAULTS["gather"], **(user.get("gather") or {}))
    if sw["frame"] not in ("spawn", "gps", "start"):
        raise ValueError(f"multi.swarm.frame must be spawn | gps | start, got {sw['frame']!r}")
    if sw["heading"] not in ("config", "hover"):
        raise ValueError(f"multi.swarm.heading must be config | hover, got {sw['heading']!r}")
    if sw["lost_action"] not in ("hold", "spot"):
        raise ValueError(f"multi.swarm.lost_action must be hold | spot, got {sw['lost_action']!r}")
    if not 0.0 < float(sw["stale_s"]) < float(sw["lost_s"]):
        raise ValueError("multi.swarm needs 0 < stale_s < lost_s")
    if sw["start"] not in ("auto", "go"):
        raise ValueError(f"multi.swarm.start must be auto | go, got {sw['start']!r}")
    return sw


def px4_domain(cfg: dict, i: int) -> int:
    """기체 i (0 부터) 의 PX4 link ROS domain: px4_domain_base + i + 1 (그 FC 의 UXRCE_DDS_DOM_ID)."""
    sw = swarm_cfg(cfg)
    return int(sw["px4_domain_base"]) + i + 1


def pack(**kw) -> list:
    out = [float("nan")] * len(FIELDS)
    out[0] = float(VER)
    for k, v in kw.items():
        out[IDX[k]] = float(v)
    return out


def unpack(data):
    """메시지 dict. 구조나 판이 다르면 None."""
    d = [float(x) for x in data]
    if len(d) != len(FIELDS) or int(round(d[0])) != VER:
        return None
    m = {k: d[n] for k, n in IDX.items()}
    if not all(np.isfinite(m[k]) for k in ("uav", "seq", "phase")):
        return None                                  # 잘못된 메시지 때문에 수신 쪽이 멈추면 안 된다
    for k in ("uav", "seq", "phase"):
        m[k] = int(round(m[k]))
    for k in ("ready", "valid", "started"):
        m[k] = bool(m[k] > 0.5)
    m["stage"] = int(round(m["stage"])) if np.isfinite(m["stage"]) else 0
    m["centre"] = (m["cn"], m["ce"]) if (np.isfinite(m["cn"]) and np.isfinite(m["ce"])) else None
    m["heading"] = m["hd"] if np.isfinite(m["hd"]) else None
    m["atk"] = bool(np.isfinite(m["atk"]) and m["atk"] > 0.5)
    m["p"] = np.array(d[IDX["px"]:IDX["px"] + 3])
    m["v"] = np.array(d[IDX["vx"]:IDX["vx"] + 3])
    m["a"] = np.array(d[IDX["ax"]:IDX["ax"] + 3])
    return m


class Peers:
    """기체별 최신 메시지. thread-safe: swarm executor thread 가 쓰고 control tick 이 읽는다."""

    def __init__(self, n: int, now_fn=time.monotonic):
        self.n, self.now_fn = int(n), now_fn
        self._lock = threading.Lock()
        self._last = {}            # uav (1 부터) -> (메시지 dict, 수신 벽시계 시각)
        self.count = {}
        self.bad = 0

    def put(self, data, rx=None) -> bool:
        m = unpack(data)
        if m is None or not 1 <= m["uav"] <= self.n:
            self.bad += 1
            return False
        rx = self.now_fn() if rx is None else rx
        with self._lock:
            old = self._last.get(m["uav"])
            if old is not None and m["seq"] <= old[0]["seq"] and m["seq"] > old[0]["seq"] - 1000:
                return False                       # 중복 / 순서 뒤바뀜 (seq 가 1000 넘게 작으면 재시작한 node 로 보고 받는다)
            self._last[m["uav"]] = (m, rx)
            self.count[m["uav"]] = self.count.get(m["uav"], 0) + 1
        return True

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._last)


class SwarmBoard:
    """기체 i 의 관점: graph, leader, 자기 frame offset 과 mission 시계, 마지막으로 들은 이웃 상태."""

    def __init__(self, cfg: dict, i: int):
        from controllers.containment import ContainmentReference
        from reference import make_trajectory
        from sim.multi_runner import multi_config, trusted_graph
        _, _, self.offsets, self.start_p, home, self.yaw0 = multi_config(cfg)
        self.home = np.asarray(home, dtype=float)
        A, G, self.beta = trusted_graph(cfg)
        self.cref = ContainmentReference(A, G)
        self.N, self.F = G.shape
        if not 0 <= i < self.N:
            raise ValueError(f"vehicle index {i} outside 0..{self.N - 1}")
        self.i = int(i)
        self.listen = [j for j in range(self.N) if j != self.i and abs(A[self.i, j]) > 0.0]
        self.traj = make_trajectory(cfg["trajectory"])
        self.traj.start(home, self.yaw0)
        td = float(self.traj.duration())
        dur = (cfg.get("sim") or {}).get("duration")
        self.duration = float(min(td, dur) if (dur is not None and np.isfinite(td)) else (dur if dur is not None else td))
        self.sw = swarm_cfg(cfg)
        if self.sw["frame"] == "start" and self.N != 1:
            raise ValueError("multi.swarm.frame start is for ONE vehicle (single tracking): N vehicles need spawn | gps")
        self.start_local = None                 # frame start: 자기 OFFBOARD 점 (local NED), SwarmTraj.start 가 정한다
        self.spawn = np.array([[p[0], p[1], 0.0] for p in self.start_p], dtype=float)
        nff = cfg["multi"].get("neighbor_ff", "reference")
        self.neighbor_ff = {True: "reference", False: "none"}.get(nff, nff)
        if self.neighbor_ff not in ("reference", "none"):
            raise ValueError("multi.neighbor_ff 'command' is not supported by the per-vehicle node (use reference | none)")
        self.offset = None                      # 자기 PX4 의 world - local (NED). 알기 전까지 None
        self.P = np.full((self.N, 3), np.nan)
        self.V = np.zeros((self.N, 3))
        self.A = np.zeros((self.N, 3))
        self.status = ["none"] * self.N
        self.status[self.i] = "ok"
        self.age = np.full(self.N, np.inf)
        self.peer_ready = np.zeros(self.N, bool)
        self.ready = False
        self.t_us = None                        # 자기 연속 PX4 시각 [us]
        self.t0_us = None
        self.a_own = np.zeros(3)                # 이웃의 feedforward 용으로 보내는 가속도
        self.last_ref = None
        self.joined = None                      # 이웃 시계로 합류한 mission 시각, 없으면 None
        self.gather_t0_us = None                # 모이기를 시작한 자기 시각 (GO / all ready), 없으면 None
        self.spot_since_us = None               # t = 0 자리의 tol_m 안에 들어온 시각
        self.at_spot = False
        self.all_since_us = None                # 모두가 자기 자리에 있게 된 시각
        self.peer_stage = np.zeros(self.N, int)
        self.shift = np.zeros(3)                # GO centre 로 leader 를 옮긴 양 (north, east, 0)
        self.centre_set = False
        self._centre = None
        self.psi = None                         # 경로와 leader 배치를 돌린 heading [rad] (없으면 None)

    # ---- 경로 중심 (multi.swarm.centre hover) 과 heading (multi.swarm.heading hover)
    def set_centre(self, centre, heading=None) -> bool:
        """leader home (= 중심 정렬 경로의 중심) 을 공통 frame 의 (north, east) 로 mission 당 한 번 옮긴다. 쓰지 않으면
        False (centre config / 값 없음 / 이미 설정). multi.swarm.heading hover 이고 heading [rad] (GO 가 실은 기체 평균
        기수 방향) 이 유한하면, 먼저 경로와 leader 배치를 경로 시작점 기준으로 그만큼 돌린다."""
        if self.sw["centre"] != "hover" or centre is None or self.centre_set or self.started:
            return False
        cn, ce = (float(x) for x in centre)
        if not (np.isfinite(cn) and np.isfinite(ce)):
            return False
        self.psi = (float(heading) if (self.sw["heading"] == "hover" and heading is not None
                                       and np.isfinite(float(heading))) else None)
        # leader 기준점이 아니라 기체 자리들의 무게중심을 centre 에 둔다. 그래서 기체 삼각형의 중심이 hover 점 둘레로
        # 원 / 사각형을 난다. leader 기준점은 mission 시각 0 이 아니라 경로 home (경로 중심) 에서 잡는다. 원 / 사각형은
        # home 에서 시작하므로 결과가 같고, home 보다 `back` m 뒤에서 시작하는 직선 VL 은 hover 점이 가운데에 온다
        self.shift = np.zeros(3)
        if self.psi is None:
            off = self.offsets
        else:
            c, s = np.cos(self.psi), np.sin(self.psi)
            off = self.offsets @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]).T
        spots0 = self.cref.W @ (self.home + off)
        c0 = spots0[:, :2].mean(axis=0)
        self.shift = np.array([cn - c0[0], ce - c0[1], 0.0])
        self._centre = (cn, ce)
        self.centre_set = True
        return True

    def centre(self):
        """쓰고 있는 경로 중심의 (north, east) (= mission 시각 0 의 기체 자리 무게중심), 없으면 None."""
        return self._centre if self.centre_set else None

    def heading(self):
        """경로와 leader 배치를 돌린 heading [rad] (multi.swarm.heading hover), 없으면 None."""
        return self.psi

    # ---- frame
    def frame_offset(self, st, peers: dict):
        if self.sw["frame"] == "spawn":
            return self.spawn[self.i].copy()
        if self.sw["frame"] == "start":         # 단일 추적: 조종사가 넘겨준 위치에서 궤적이 시작한다
            return None if self.start_local is None else self.home - self.start_local
        if not (getattr(st, "xy_global", False) and np.isfinite(st.ref_lat) and np.isfinite(st.ref_lon)):
            return None
        o = self.sw["origin"]
        if isinstance(o, dict):
            lat0, lon0, alt0 = float(o["lat"]), float(o["lon"]), float(o.get("alt", st.ref_alt))
        elif o == "uav1":
            if self.i == 0:
                lat0, lon0, alt0 = st.ref_lat, st.ref_lon, st.ref_alt
            else:
                m = peers.get(1)
                if m is None or not np.isfinite(m[0]["ref_lat"]) or not np.isfinite(m[0]["ref_lon"]):
                    return None
                lat0, lon0, alt0 = m[0]["ref_lat"], m[0]["ref_lon"], m[0]["ref_alt"]
        else:
            raise ValueError(f"multi.swarm.origin must be 'uav1' or {{lat, lon, alt}}, got {o!r}")
        off = ned_offset(st.ref_lat, st.ref_lon, st.ref_alt, lat0, lon0, alt0, use_alt=bool(self.sw["use_alt"]))
        if o == "uav1":                     # UAV 1 의 EKF 원점이 mission frame 의 start_p[0] 이므로 leader / 자리가
            off = off + self.spawn[0]       # config/multi.yaml 위치에 온다 (UAV 1 을 그 위치에 둔다)
        return off

    # ---- 시계
    @property
    def started(self) -> bool:
        return self.t0_us is not None

    @property
    def gathering(self) -> bool:
        return self.gather_t0_us is not None and not self.started

    def stage(self) -> int:
        if self.started:
            return STAGE["mission"]
        if self.gathering:
            return STAGE["at_spot"] if self.at_spot else STAGE["gather"]
        return STAGE["wait"]

    def begin(self, centre=None, heading=None):
        """GO 를 받았을 때 (start auto 면 all ready 일 때): multi.swarm.gather.enabled 면 먼저 모이고, 아니면 바로 시작한다.
        centre: GO 의 hover 무게중심 (multi.swarm.centre hover), heading: GO 의 평균 기수 방향 (multi.swarm.heading hover).
        자리를 쓰기 전에 설정한다."""
        if self.started or self.gather_t0_us is not None:
            return
        self.set_centre(centre, heading)
        if self.sw["gather"]["enabled"]:
            self.gather_t0_us = self.t_us
        else:
            self.t0_us = self.t_us

    def gather_step(self):
        """모이는 동안 tick 마다: 자기 at-spot 표시를 갱신하고, 모두가 dwell_s 동안 자리에 있으면 mission 을 시작한다."""
        g = self.sw["gather"]
        if not self.gathering or self.offset is None or self.t_us is None:
            return
        d = float(np.linalg.norm(self.P[self.i] - self.spot_world(self.i, 0.0)))
        tol = float(g["tol_m"])
        if d <= tol:
            if self.spot_since_us is None:
                self.spot_since_us = self.t_us
            if (self.t_us - self.spot_since_us) * 1e-6 >= float(g["hold_s"]):
                self.at_spot = True
        elif d > 1.5 * tol:                     # 약간의 hysteresis: 경계의 잡음으로 표시가 뒤집히지 않게
            self.spot_since_us, self.at_spot = None, False
        everyone = self.at_spot and all(self.peer_stage[j] >= STAGE["at_spot"] and self.status[j] == "ok"
                                        for j in range(self.N) if j != self.i)
        if not everyone:
            self.all_since_us = None
            return
        if self.all_since_us is None:
            self.all_since_us = self.t_us
        if (self.t_us - self.all_since_us) * 1e-6 >= float(g["dwell_s"]):
            self.t0_us = self.t_us

    def gather_timed_out(self) -> bool:
        return (self.gathering and self.t_us is not None
                and (self.t_us - self.gather_t0_us) * 1e-6 > float(self.sw["gather"]["timeout_s"]))

    def mission_t(self) -> float:
        if self.t0_us is None or self.t_us is None:
            return 0.0
        return max((self.t_us - self.t0_us) * 1e-6, 0.0)

    def done(self) -> bool:
        return self.started and self.mission_t() >= self.duration

    # ---- tick 마다
    def update(self, st, ready_local: bool, peers: dict, now: float, v_own=None):
        """v_own: 자기 position loop 가 되먹임하는 속도 (position.vel_blend). raw EKF 속도 대신 이 값을 이웃에게 보내
        이웃의 containment ref_v 가 자기 position 과도 맞게 한다. None 이면 st.v."""
        self.offset = self.frame_offset(st, peers)
        t = getattr(st, "t_att_c_us", None)
        self.t_us = int(t if t is not None else st.t_att_us)
        i = self.i
        if self.offset is not None:
            self.P[i] = np.asarray(st.p, float) + self.offset
            self.V[i] = np.asarray(st.v if v_own is None else v_own, float)
        self.ready = bool(ready_local) and self.offset is not None
        self.peer_ready[i] = self.ready
        stale, lost = float(self.sw["stale_s"]), float(self.sw["lost_s"])
        for j in range(self.N):
            if j == i:
                continue
            got = peers.get(j + 1)
            if got is None:
                self.status[j], self.age[j], self.peer_ready[j] = "none", np.inf, False
                continue
            m, rx = got
            age = max(now - rx, 0.0)
            self.age[j] = age
            self.peer_ready[j] = m["ready"] and age <= stale
            self.peer_stage[j] = int(m.get("stage", 0)) if age <= stale else 0
            p = m["p"] + (m["v"] * age if self.sw["extrapolate"] else 0.0)
            if m["valid"] and np.all(np.isfinite(p)):
                self.P[j], self.V[j], self.A[j] = p, m["v"], m["a"]
            gone = not m["valid"] or (self.started and m["phase"] in (PHASE_CODE["HOLD"], PHASE_CODE["DONE"]))
            if gone:                       # 떠난다고 알린 이웃 (trip, 종료, 착륙) 은 그 뒤 조용해도 정상이다
                self.status[j] = "out"     # (착륙한 이웃의 node 가 끝나도 자기 기체는 trip 하지 않는다)
            elif age > lost:
                self.status[j] = "lost"
            elif age > stale:
                self.status[j] = "stale"
            else:
                self.status[j] = "ok"
        if not self.started and self.peer_ready.all() and self.sw["start"] == "auto":
            self.begin()
        if (not self.started and self.ready and self.gather_t0_us is None and self.sw["gather"]["enabled"]
                and any(self.peer_stage[j] in (STAGE["gather"], STAGE["at_spot"]) for j in range(self.N) if j != i)):
            self.begin(*self._peer_go(peers))      # 이웃이 모이는 중이면 (GO 를 놓침) 같이 모인다
        if not self.started and self.ready:
            self._join(peers, now)
        self.gather_step()

    def _join(self, peers: dict, now: float):
        """'all ready' (또는 GO) 를 다른 기체보다 늦게 본 기체 (그 순간 link 가 stale 했거나 GO 를 거부해야 했던 경우) 는
        그대로 두면 몇 초 늦게 시작해 mission 내내 leader 에 그 offset 을 지닌다. 새 이웃 메시지가 mission 진행 중이라고
        하면 그 이웃의 mission 시계 (+ 메시지 age) 로 지금 시작한다."""
        best = None
        for j in range(self.N):
            got = peers.get(j + 1) if j != self.i else None
            if got is None:
                continue
            m, rx = got
            age = max(now - rx, 0.0)
            if m["started"] and m["mission_t"] >= 0.0 and age <= float(self.sw["stale_s"]):
                tm = m["mission_t"] + age
                best = tm if best is None else max(best, tm)
        if best is not None:
            self.set_centre(*self._peer_go(peers))               # 진행 중인 mission 이 쓰는 centre (와 heading)
            self.t0_us = int(self.t_us - best * 1e6)
            self.joined = best

    def _peer_centre(self, peers: dict):
        """이웃이 알리는 경로 중심 (놓친 GO), 없으면 None."""
        return self._peer_go(peers)[0]

    def _peer_go(self, peers: dict):
        """이웃이 알리는 (centre, heading) (놓친 GO). 아무도 알리지 않으면 (None, None)."""
        for j in range(self.N):
            got = peers.get(j + 1) if j != self.i else None
            if got is not None and got[0].get("centre") is not None:
                return got[0]["centre"], got[0].get("heading")
        return None, None

    def leaders(self, t: float):
        lr = self.traj.ref(t)
        if self.psi is None:
            return lr.p + self.offsets + self.shift, np.tile(lr.v, (self.F, 1)), np.tile(lr.a, (self.F, 1))
        c, s = np.cos(self.psi), np.sin(self.psi)             # 경로와 배치를 경로 시작점 기준으로 돌린다
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        p = self.home + R @ (np.asarray(lr.p, float) - self.home)
        return (p + self.offsets @ R.T + self.shift, np.tile(R @ np.asarray(lr.v, float), (self.F, 1)),
                np.tile(R @ np.asarray(lr.a, float), (self.F, 1)))

    def spot_world(self, j: int, t: float | None = None) -> np.ndarray:
        LP, _, _ = self.leaders(self.mission_t() if t is None else t)
        return (self.cref.W @ LP)[j]

    def ref_world(self, t: float | None = None) -> Ref:
        t = self.mission_t() if t is None else float(t)
        LP, LV, LA = self.leaders(t)
        if self.gathering:                       # leader 는 mission 시각 0 위치에 멈춰 있다
            LV, LA = np.zeros_like(LV), np.zeros_like(LA)
        P, V, A = self.P.copy(), self.V.copy(), self.A.copy()
        spots = self.cref.W @ LP
        for j in self.listen:
            if self.status[j] != "ok":           # stale / out / none / lost: 그 자리와 leader 의 v, a 로 대신한다
                P[j], V[j], A[j] = spots[j], LV[0], LA[0]
        ref = self.cref.ref(self.i, t, P, V, A, LP, LV, LA, self.yaw0)
        floor = self.sw.get("ref_floor_m")
        if floor is not None and self.sw["frame"] != "start" and -float(ref.p[2]) < float(floor):
            p, v, a = (np.asarray(x, float).copy() for x in (ref.p, ref.v, ref.a))
            p[2], v[2], a[2] = -float(floor), min(v[2], 0.0), min(a[2], 0.0)       # NED: 더 내려가지 않게
            jj = np.asarray(ref.j, float).copy()
            jj[2] = 0.0
            ref = replace(ref, p=p, v=v, a=a, j=jj)
        self.a_own = np.asarray(ref.a, float) if self.neighbor_ff == "reference" else np.zeros(3)
        return ref

    def safety(self) -> str | None:
        """자기 기체를 PX4 position hold 로 trip 할 이유, 없으면 None."""
        i = self.i
        if self.started and not self.done() and self.sw["lost_action"] == "hold":
            for j in self.listen:
                if self.status[j] in ("lost", "none"):
                    return (f"neighbour UAV {j + 1} lost ({'no message' if self.status[j] == 'none' else f'{self.age[j]:.1f} s'}"
                            f" > lost_s {self.sw['lost_s']:g} s)")
        if self.offset is not None:
            for j in range(self.N):
                if j == i or self.status[j] == "none" or not np.all(np.isfinite(self.P[j])):
                    continue                # lost / out 기체도 마지막으로 알려진 위치의 장애물로 본다
                                            # (node 가 죽어도 그 PX4 가 기체를 그 자리에 hold 한다)
                d = float(np.linalg.norm(self.P[i] - self.P[j]))
                if d < float(self.sw["min_sep_m"]):
                    return f"UAV {j + 1} only {d:.2f} m away (< min_sep_m {self.sw['min_sep_m']:g})"
        return None


class SwarmTraj:
    """NodeCore / FlightProcedure 가 보는 'trajectory' (자기 PX4 의 local NED). multi_node.ContainmentTraj 와 같은 구조."""

    def __init__(self, board: SwarmBoard):
        self.b = board
        self.home = np.zeros(3)
        self.yaw = 0.0

    def start(self, home, yaw):
        new = np.asarray(home, float).copy()
        if self.b.start_local is None:          # frame start: OFFBOARD 점이 multi.leaders.home 이 된다
            self.b.start_local = new.copy()
        else:                                   # 이후 호출 = EKF xy reset 뒤의 FlightProcedure.shift_frame:
            self.b.start_local = self.b.start_local + (new - self.home)     # 기준점도 local frame 과 같이 옮긴다
        self.home, self.yaw = new, float(yaw)   # (옮기지 않으면 reference 가 delta_xy 만큼 튄다)

    def describe(self):
        return f"containment (per-vehicle node), UAV {self.b.i + 1} of {self.b.N}, {self.b.duration:.0f} s"

    def duration(self):
        return self.b.duration

    def done(self, t):
        return self.b.done()

    def end_point(self):
        off = self.b.offset if self.b.offset is not None else np.zeros(3)
        return self.b.spot_world(self.b.i) - off

    def ref(self, t):
        b = self.b
        if b.gathering and b.offset is not None:          # 먼저 mission 시각 0 의 자기 자리로 간다
            w = b.ref_world(0.0)
            r = Ref(t=0.0, p=np.asarray(w.p, float) - b.offset, v=np.asarray(w.v, float), a=np.asarray(w.a, float),
                    yaw=self.yaw)
        elif not b.started or b.offset is None:
            r = Ref(t=0.0, p=self.home.copy(), v=np.zeros(3), a=np.zeros(3), yaw=self.yaw)
        else:
            w = b.ref_world()
            r = Ref(t=b.mission_t(), p=np.asarray(w.p, float) - b.offset, v=np.asarray(w.v, float),
                    a=np.asarray(w.a, float), yaw=self.yaw)
        b.last_ref = r
        return r


class SwarmCore:
    """기체 i 의 NodeCore + SwarmBoard + 보내는 상태 메시지. publish(list_of_floats) 는 node (또는 시험 bus) 가 준다.
    on_peer(data, rx) 는 받은 메시지마다 불린다 (자기 메시지도 돌아오지만 무시한다)."""

    def __init__(self, cfg: dict, i: int, link, out_dir: str, mode: str = "sitl", publish=None, say=None,
                 now_fn=time.monotonic, pilot: bool = True):
        from sim.multi_runner import attacked_set

        from .multi_node import vehicle_cfg
        self.cfg, self.i, self.mode, self.now_fn = cfg, int(i), mode, now_fn
        self.say = say or (lambda level, msg: print(f"[{level}] [UAV {i + 1}] {msg}"))
        self.board = b = SwarmBoard(cfg, i)
        self.peers = Peers(b.N, now_fn)
        m = cfg["multi"]
        attacked = attacked_set(m.get("attack_uavs", "all"), b.N) if cfg["attack"].get("enabled") else []
        phases = m.get("attack_phase_deg")
        if phases is not None and len(phases) != b.N:
            raise ValueError(f"multi.attack_phase_deg must list one angle per UAV ({b.N}), got {phases!r}")
        self.attacked = i in attacked
        ci = vehicle_cfg(cfg, i, attacked, phases, pilot and mode == "sitl")
        if mode == "field":
            ci["node"]["pilot_surrogate"]["enable"] = False
        if ci["node"].get("link_delay"):          # 기체마다 Jetson link 가 따로 있으므로 jitter 난수도 따로 뽑는다
            ci["node"]["link_delay"] = dict(ci["node"]["link_delay"],
                                            seed=int(ci["node"]["link_delay"].get("seed", 0) or 0) + i)
        self.core = NodeCore(ci, mode, link, out_dir, say=self.say, now_fn=now_fn)
        tr = SwarmTraj(b)
        self.core.traj = tr
        self.core.fsm.traj = tr
        self.core.t_attack = lambda: b.mission_t() if b.started else -1.0     # attack 창은 자기 mission 시계 기준
        atk = ci["attack"]
        self.ground_switch = None
        if atk.get("enabled") and atk.get("trigger") == "rc" and (atk.get("rc") or {}).get("source", "rc") == "ground":
            from attack.rc_gate import GroundSwitch
            self.ground_switch = GroundSwitch(on_change=lambda on: self.say("warn", f"attack switch (ground): {'ON' if on else 'off'}"))
            link.rc_switch = self.ground_switch           # NodeCore._attack_gate 가 link.rc_switch 를 읽는다
        self.publish = publish or (lambda data: None)
        self.link = link
        self.out_dir = out_dir
        self.seq = int(time.time() * 1000)        # 벽시계 ms: 다시 시작한 node 가 옛 node 로 오인되지 않게
        self.t_wall0 = now_fn()
        self.aborted = False
        self.finished = False
        self.rec = {k: [] for k in ("t", "p", "v", "r", "rv", "ra", "lead", "w", "on", "ufb", "acmd", "P", "status", "age")}
        self._was_started = False
        self._cmd_seq = {k: -1 for k in CMDS}     # 마지막으로 실행한 명령 sequence (지상은 명령마다 반복해 보낸다)
        self._go_req = False                      # swarm thread 가 세우고 control tick 이 처리한다
        self._go_centre = None                    # GO 의 hover 무게중심 (north, east), 없으면 None
        self._go_heading = None                   # GO 의 평균 기수 방향 [rad], 없으면 None
        self._atk_req = []                        # 지상에서 온 (on, seq, signal), control tick 에서 적용
        self._hold_req = False
        self._go_until = None                     # 모두 ready 가 되기 전에 온 GO 는 이 시각까지 유효
        self._last_phase = None
        self._last_st = None
        self.t_ready0 = None                      # 자기 기체가 처음 ready 가 된 벽시계 시각 (start timeout 기준)
        self.cmd_log = []                         # (벽시계, kind, seq, 처리 결과)

    # ---- 입력
    def on_peer(self, data, rx=None):
        m = unpack(data)
        if m is not None and m["uav"] == self.i + 1:
            return                                   # 공용 topic 에서 돌아온 자기 메시지
        self.peers.put(data, rx)

    def on_cmd(self, text):
        """지상 명령 (swarm thread): 'go <seq>' / 'hold <seq>' / 'atk_on ...' / 'atk_off <seq>'. 이미 실행한 sequence 의
        반복은 무시한다."""
        c = unpack_cmd(text)
        if c is None:
            return
        kind, seq = c[0], c[1]
        if kind in ("atk_on", "atk_off"):        # 운용자의 attack 스위치. attack 대상이 아닌 기체는 무시한다
            if self.ground_switch is None:
                return
            choice = c[2] if len(c) > 2 else None   # 지상에서 고른 (signal, 'all' | [uavs])
            if kind == "atk_on" and choice is not None and choice[1] != "all" and (self.board.i + 1) not in choice[1]:
                return                            # 지상이 고른 대상이 아님
            self._atk_req.append((kind == "atk_on", seq, None if choice is None else choice[0]))
            return
        if kind == "hold":                        # 중복 제거하지 않는다: 비상 정지가 번호에 좌우되면 안 된다
            self._cmd_seq[kind] = max(self._cmd_seq[kind], seq)
            self._hold_req = True
            return
        if seq <= self._cmd_seq[kind]:            # GO 반복. sequence = 지상 벽시계 ms
            return                                # (지상 도구를 다시 켜도 단조 증가)
        self._cmd_seq[kind] = seq
        self._go_centre = tuple(c[2][:2]) if len(c) > 2 else None
        self._go_heading = c[2][2] if (len(c) > 2 and len(c[2]) > 2) else None      # 평균 기수 방향
        self._go_req = True

    def on_attitude(self, st):
        b, c = self.board, self.core
        now = self.now_fn()
        while self._atk_req:                      # 지상 attack 스위치 (와 신호) 는 control thread 에서 적용한다
            on, seq, sig = self._atk_req.pop(0)
            if on and sig is not None:
                c.set_attack_kind(sig)            # attack 중이면 거부되고 기존 신호를 유지한다
            self.ground_switch.set(on, seq)
        ready_local = c.fsm.tracking and (c.fsm.target not in ("C", "D") or c.fsm.tq_reached)
        b.update(st, ready_local, self.peers.snapshot(), now, v_own=getattr(c.pipe, "v_fb", None))
        if self._hold_req:                        # 지상 "all hold": 자기 기체를 PX4 position hold 로
            self._hold_req = False
            done = "tripped" if c.fsm.phase.name in ("ALIGN", "TRACK") and not c.fsm.safety_trip else "nothing to hold"
            if done == "tripped":
                c._trip("ground: all hold", st)
            self.cmd_log.append((now, "hold", self._cmd_seq["hold"], done))
            self.say("warn", f"ground command HOLD: {done}")
        if self._go_req:                          # 지상 GO: 모두 ready 면 지금 시작, 아니면 잠시 유효하게 둔다
            self._go_req = False
            if b.started:
                what = "already started"
            elif b.peer_ready.all():
                b.begin(getattr(self, "_go_centre", None), getattr(self, "_go_heading", None))
                what = "started" if b.started else "gathering at the spots (mission starts when all are there)"
                if b.centre() is not None:
                    what += f", path centre N {b.centre()[0]:.2f} E {b.centre()[1]:.2f} m"
                if b.heading() is not None:
                    what += f", heading {np.degrees(b.heading()):.0f} deg"
                elif b.sw["centre"] == "hover":
                    what += " (NO centre in the GO: multi.leaders.home kept)"
            else:
                self._go_until = now + float(b.sw["go_window_s"])
                what = f"armed for {b.sw['go_window_s']:g} s, not all ready {b.peer_ready.astype(int).tolist()}"
            self.cmd_log.append((now, "go", self._cmd_seq["go"], what))
            self.say("info" if what == "started" else "warn", f"ground command GO: {what}")
        elif self._go_until is not None and not b.started:
            if b.peer_ready.all():
                b.begin(getattr(self, "_go_centre", None), getattr(self, "_go_heading", None))
                self._go_until = None
                self.cmd_log.append((now, "go", self._cmd_seq["go"], "started (armed GO)"))
                self.say("info", "ground command GO: started (everybody became ready within the window)")
            elif now > self._go_until:
                self._go_until = None
                self.cmd_log.append((now, "go", self._cmd_seq["go"], "expired, not all ready"))
                self.say("warn", f"ground command GO expired: not all ready {b.peer_ready.astype(int).tolist()}")
        if b.ready and self.t_ready0 is None:
            self.t_ready0 = now
        st_now = b.stage()
        if st_now != getattr(self, "_last_stage", 0):
            self._last_stage = st_now
            self.say("info", {1: "gather: flying to my spot of mission time 0 (leaders held still)",
                              2: "gather: at my spot, waiting for the others",
                              3: "gather: everybody at the spots"}.get(st_now, f"stage {st_now}"))
            if st_now == STAGE["gather"]:
                self.cmd_log.append((now, "gather", self._cmd_seq["go"], "begin"))
        if b.gather_timed_out() and not self.aborted:
            self.aborted = True
            self.say("error", f"gather: not everybody at the spots within {b.sw['gather']['timeout_s']:g} s "
                              f"(stages {b.peer_stage.tolist()}) -> position hold")
            if c.fsm.phase.name in ("ALIGN", "TRACK") and not c.fsm.safety_trip:
                c._trip("swarm gather timeout", st)
        if b.started and not self._was_started:
            self._was_started = True
            how = f"joined at mission t {b.joined:.2f} s (a neighbour had started)" if b.joined is not None else f"all {b.N} vehicles ready"
            self.say("info", f"mission start: {how} (my PX4 time {b.t0_us * 1e-6:.3f} s)")
        if c.fsm.phase.name in ("ALIGN", "TRACK") and not c.fsm.safety_trip:
            why = b.safety()
            if why:
                c._trip(why, st)
        c.on_attitude(st)
        out = c.last_out
        self._last_st = st
        phase_changed = c.fsm.phase.name != self._last_phase
        self._last_phase = c.fsm.phase.name
        if (out is not None and out.pos_step) or phase_changed:     # HOLD / DONE 은 그 tick 에 바로 알린다
            self._send(st)
        if out is not None and out.pos_step and b.started and not b.done():
            self._record(out)

    def _send(self, st):
        b, c = self.board, self.core
        i = b.i
        self.seq += 1
        p = b.P[i] if b.offset is not None else np.full(3, np.nan)
        self.publish(pack(uav=i + 1, seq=self.seq, phase=PHASE_CODE.get(c.fsm.phase.name, 0), ready=b.ready,
                          valid=b.offset is not None, started=b.started, mission_t=b.mission_t() if b.started else -1.0,
                          px=p[0], py=p[1], pz=p[2], vx=b.V[i, 0], vy=b.V[i, 1], vz=b.V[i, 2],
                          ax=b.a_own[0], ay=b.a_own[1], az=b.a_own[2], t_own=(b.t_us or 0) * 1e-6,
                          ref_lat=getattr(st, "ref_lat", float("nan")), ref_lon=getattr(st, "ref_lon", float("nan")),
                          ref_alt=getattr(st, "ref_alt", float("nan")), stage=b.stage(),
                          cn=b.centre()[0] if b.centre() is not None else float("nan"),
                          ce=b.centre()[1] if b.centre() is not None else float("nan"),
                          atk=bool(getattr(c.injector, "active", False)),
                          yaw=float(getattr(st, "heading", float("nan"))),
                          hd=b.heading() if b.heading() is not None else float("nan")))

    def _record(self, out):
        b, r = self.board, self.rec
        t = b.mission_t()
        LP, _, _ = b.leaders(t)
        ref = b.last_ref if b.last_ref is not None else Ref()
        off = b.offset if b.offset is not None else np.zeros(3)
        r["t"].append(t); r["p"].append(b.P[b.i].copy()); r["v"].append(b.V[b.i].copy())
        r["r"].append(np.asarray(ref.p, float) + off); r["rv"].append(np.asarray(ref.v, float))
        r["ra"].append(np.asarray(ref.a, float)); r["lead"].append(LP)
        r["w"].append(np.asarray(out.atk.w, float)); r["on"].append(bool(out.atk.on))
        r["ufb"].append(np.asarray(out.acmd.u_fb, float)); r["acmd"].append(np.asarray(out.acmd.a_cmd, float))
        r["P"].append(b.P.copy()); r["status"].append([STATUS.index(s) for s in b.status]); r["age"].append(b.age.copy())

    # ---- 감시 (node timer)
    def watchdog(self) -> bool:
        """NodeCore 의 벽시계 watchdog + start timeout (SITL: 자기 기체 착륙, field: hold 뒤 조종사가 착륙).
        이 기체가 포기했으면 True (그러면 node 가 끝난다)."""
        self.core.watchdog()
        b = self.board
        if b.started or self.aborted:
            return False
        if self.t_ready0 is not None and self.now_fn() - self.t_ready0 > float(b.sw["start_timeout_s"]):
            self.aborted = True
            self.say("error", f"mission did not start within {b.sw['start_timeout_s']:.0f} s of my vehicle being ready (ready "
                              f"{b.peer_ready.astype(int).tolist()}, neighbours {b.status})")
            if self.core.fsm.phase.name in ("ALIGN", "TRACK"):
                self.core._trip("swarm start timeout")
            if self.mode == "sitl" and hasattr(self.link, "cmd_land"):
                try:
                    self.link.cmd_land()
                except Exception:  # noqa: BLE001
                    pass
            return True
        return False

    def status_line(self) -> str:
        b, c = self.board, self.core
        nb = " ".join(f"{j + 1}:{b.status[j]}" + (f"/{b.age[j]:.2f}s" if np.isfinite(b.age[j]) else "")
                      for j in range(b.N) if j != b.i)
        return (f"UAV {b.i + 1} [{c.fsm.phase.name}] mission {b.mission_t():5.1f}/{b.duration:.0f} s started {b.started} "
                f"ready {b.ready} frame {'ok' if b.offset is not None else '-'}  peers {nb}")

    def done(self) -> bool:
        return self.core.fsm.phase.name == "DONE"

    def save(self) -> dict:
        b = self.board
        os.makedirs(self.out_dir, exist_ok=True)
        arr = {k: np.asarray(v, dtype=float) for k, v in self.rec.items()}
        np.savez_compressed(os.path.join(self.out_dir, "swarm.npz"), W=b.cref.W, c=b.cref.c, offsets=b.offsets,
                            start_p=b.start_p, uav=b.i + 1, **arr)
        met = {"uav": b.i + 1, "started": b.started, "aborted": self.aborted, "mission_s": float(arr["t"][-1]) if len(arr["t"]) else 0.0,
               "trip": self.core.fsm.reason if self.core.fsm.safety_trip else "", "failed": self.core.fsm.failed,
               "frame": b.sw["frame"], "offset": None if b.offset is None else [float(x) for x in b.offset],
               "listen": [j + 1 for j in b.listen], "peer_msgs": {str(k): v for k, v in self.peers.count.items()},
               "peer_bad": self.peers.bad, "attacked": self.attacked, "start_mode": b.sw["start"],
               "ground_cmds": [{"t": round(t - self.t_wall0, 3), "cmd": k, "seq": q, "result": r} for t, k, q, r in self.cmd_log],
               "summary": self.core.summary(),
               # position 제어기 자체 counter 가 있으면 기록한다 (game MPC: step, QP, 풀지 못한 QP 수)
               "path_centre": self.board.centre(),
               "pos_ctrl_counts": {k: int(getattr(self.core.pos_ctrl, k)) for k in ("n_call", "n_qp", "n_fail")
                                   if isinstance(getattr(self.core.pos_ctrl, k, None), (int, np.integer))}}
        with open(os.path.join(self.out_dir, "swarm.json"), "w", encoding="utf-8") as f:
            json.dump(met, f, indent=2, default=lambda x: float(x) if np.isscalar(x) else str(x))
        return met

    def finish(self) -> dict:
        if self.finished:
            return {}
        self.finished = True
        if self._last_st is not None:             # 끝나기 전에 이웃에게 마지막 phase (DONE / HOLD) 를 알린다
            try:
                self._send(self._last_st)
            except Exception:  # noqa: BLE001
                pass
        met = self.save()
        self.core.close()
        return met


def merge_runs(dirs: list, cfg: dict) -> tuple[dict, dict]:
    """한 비행의 기체별 swarm.npz (uav1..uavN 폴더) 를 numpy runner / multi_node 의 multi.npz 구조로 합친다
    (sim/multi_runner.containment_metrics 가 읽는다). mission 시계는 기체마다 따로이므로 각 행을 선형 보간으로 UAV 1 의
    mission 시각에 맞춘다 (기체 간 시작 차이 = network 지연, ~cm)."""
    from sim.multi_runner import containment_metrics
    missing = [k + 1 for k, d in enumerate(dirs) if not os.path.exists(os.path.join(d, "swarm.npz"))]
    if missing:
        return {}, {"diverged": True, "diverge_reason": f"no log from UAV {missing}", "n_uav": len(dirs)}
    runs = [dict(np.load(os.path.join(d, "swarm.npz"))) for d in dirs]
    infos = []
    for d in dirs:
        try:
            infos.append(json.load(open(os.path.join(d, "swarm.json"), encoding="utf-8")))
        except (OSError, ValueError):
            infos.append({})
    trips = [f"UAV {k + 1}: {x.get('trip') or ('failed' if x.get('failed') else 'aborted')}"
             for k, x in enumerate(infos) if x.get("trip") or x.get("failed") or x.get("aborted")]
    ok = all(len(r["t"]) > 10 for r in runs)
    if not ok:
        return {}, {"diverged": True, "diverge_reason": "a vehicle recorded no mission", "n_uav": len(runs)}
    t_end = min(float(r["t"][-1]) for r in runs)            # 모든 기체에 data 가 있는 구간만 쓴다 (멈춘 기체의
    keep0 = runs[0]["t"] <= t_end                          # 마지막 행을 끌고 가면 간격이 가짜로 나온다)
    t = runs[0]["t"][keep0]
    ended = [k + 1 for k, r in enumerate(runs) if float(r["t"][-1]) < float(runs[0]["t"][-1]) - 0.5]
    ok = len(t) > 10
    if not ok:
        return {}, {"diverged": True, "diverge_reason": "a vehicle recorded no mission", "n_uav": len(runs)}

    def interp(r, key):
        x = r[key]
        flat = x.reshape(len(r["t"]), -1)
        out = np.stack([np.interp(t, r["t"], flat[:, k]) for k in range(flat.shape[1])], axis=1)
        return out.reshape((len(t),) + x.shape[1:])
    arr = {"t": t}
    for k in ("p", "v", "r", "rv", "ra", "w", "ufb", "acmd"):
        arr[k] = np.stack([interp(r, k) for r in runs], axis=1)
    arr["on"] = np.stack([interp(r, "on") > 0.5 for r in runs], axis=1).astype(float)
    arr["lead"] = runs[0]["lead"][keep0]                   # t 와 같은 행 (길이가 다르면 merge 가 실패한다)
    for k in ("dhat", "cw"):
        arr[k] = np.zeros_like(arr["p"])
    settle = float((cfg.get("sim") or {}).get("settle_s", 0.0))
    met = containment_metrics(arr, runs[0]["W"], settle)
    met.update({"diverged": bool(trips), "diverge_reason": "; ".join(trips),
                "n_uav": len(runs), "mode": "swarm", "overlap_s": float(t[-1]), "ended_early": ended, "position_source": "PX4 EKF2 local position + frame offset, per vehicle",
                "start_spread_note": "each vehicle's mission clock is its own (start offsets = network delay)"})
    return arr, met
