"""containment 기체 N 대용 ROS 2 node (SITL 전용). 한 프로세스에 NodeCore N 개, PX4 instance 마다 PX4Link 하나를 두고,
각 기체의 reference 는 다른 기체의 측정 상태로 만든다 (sim/multi_runner.py 와 같은 규칙).

    python3 scripts/run_isaac_containment.py ...        (simulator 를 띄운 뒤 이 node 를 띄운다)

PX4 instance k: topic 은 /fmu/... (k = 0) 또는 /px4_k/fmu/... (k > 0), MAV_SYS_ID k + 1. PX4 마다 local NED 원점이
따로 있으므로(켜진 위치) world = local + spawn 이다. spawn 은 config/multi.yaml start_p (north, east) 이며 simulator 가
기체를 그 위치 지면에 놓는다.

순서: 각 기체의 pilot surrogate 가 arm, 출발 높이(-start_p z)까지 이륙, OFFBOARD 전환을 한다. 그다음 기체마다 자체 position
제어기(TRACK)로 출발점을 유지하며 모든 기체가 TRACK 에 들어올 때까지 기다린다. 그 순간부터 (mission t = 0, 시계는
기체 1 의 PX4 시각) leader 들이 공통 궤적을 날고 각 기체는  r_i = (1/c_i)(sum_j a_ij x_j + sum_f g_if x0_f) 를 따라간다.
끝나면 모든 기체가 PX4 로 hold 한 뒤 착륙한다.

out_dir 출력: uav<i>/flight.csv (단일 기체 기록), numpy runner 와 같은 구조의 multi.npz + metrics.json
(위치는 PX4 추정값을 공통 좌표로 옮긴 것). 그래서 scripts/portfolio_containment.py 가 두 결과를 같은 방식으로 읽는다.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import sys
import time

import numpy as np

from common.types import Ref

from .node_core import NodeCore
from .px4_io import FORBIDDEN_TOPICS, PX4Link, TOPICS_IN, TOPICS_OUT, fill_cmd, resolve_names


class Board:
    """기체들이 공유하는 것: 최신 world 상태, leader 궤적, mission 시계."""

    def __init__(self, cfg: dict):
        from controllers.containment import ContainmentReference
        from reference import make_trajectory
        from sim.multi_runner import multi_config, trusted_graph
        _, _, self.offsets, self.start_p, home, self.yaw0 = multi_config(cfg)
        A, G, self.beta = trusted_graph(cfg)
        self.cref = ContainmentReference(A, G)
        self.N, self.F = G.shape
        self.traj = make_trajectory(cfg["trajectory"])
        self.traj.start(home, self.yaw0)
        td = float(self.traj.duration())
        dur = (cfg.get("sim") or {}).get("duration")
        self.duration = float(min(td, dur) if (dur is not None and np.isfinite(td)) else (dur if dur is not None else td))
        self.spawn = np.array([[p[0], p[1], 0.0] for p in self.start_p], dtype=float)     # PX4 i 의 local 원점 (NED)
        self.P = self.spawn.copy() + np.array([[0.0, 0.0, 0.0]])
        self.V = np.zeros((self.N, 3))
        self.a_bc = np.zeros((self.N, 3))
        self.tracking = np.zeros(self.N, bool)
        self.t0_us = None                       # mission 시작 때의 mission 시계
        self.t_us = None                        # mission 시계 [us]: 기체 1 의 PX4 시각을 연속으로 이은 것 (update())
        self._raw_us = None                     # 받은 그대로의 기체 1 최신 PX4 stamp
        self._step_us = 10000.0                 # 정상 sample 간격의 이동 평균
        self.clock_jumps = 0                    # stamp 가 튄 횟수 (PX4 time synchroniser reset)
        self.wall = None                        # 실제 node 는 time.monotonic 을 넣는다: stamp 튐과 실제 공백을 구분
        self._wall_last = None
        self.aborted = False
        nff = (cfg["multi"].get("neighbor_ff", "reference"))
        self.neighbor_ff = {True: "reference", False: "none"}.get(nff, nff)
        self.rec = {k: [] for k in ("t", "p", "v", "r", "rv", "ra", "lead", "w", "on", "ufb", "dhat", "cw", "acmd")}
        self.last_ref = [None] * self.N

    # ---- clock
    @property
    def started(self) -> bool:
        return self.t0_us is not None

    def mission_t(self) -> float:
        if self.t0_us is None or self.t_us is None:
            return 0.0
        return max((self.t_us - self.t0_us) * 1e-6, 0.0)

    def done(self) -> bool:
        return self.aborted or (self.started and self.mission_t() >= self.duration)

    def update(self, i: int, st, tracking: bool):
        self.P[i] = np.asarray(st.p, float) + self.spawn[i]
        self.V[i] = np.asarray(st.v, float)
        self.tracking[i] = tracking
        if i == 0 and st.t_att_us is not None:
            # PX4 의 uXRCE time synchroniser 는 비행 중 가끔 reset 된다 (sim 시간이 벽시계보다 몇 % 느릴 때).
            # 그러면 stamp 가 튄다 (오래된 sample 하나, 이어서 ~0.2 s 뒤로). stamp 를 그대로 시계로 쓰면
            # reference 가 한 tick 동안 mission 시작점으로 돌아간다.
            raw = int(st.t_att_us)
            now = self.wall() if self.wall is not None else None
            if self._raw_us is None:
                self.t_us = raw
            else:
                d = raw - self._raw_us
                ok = 0 < d <= 2000000                # stale-stream 한계까지의 공백은 실제로 흐른 시간으로 본다 ...
                if ok and now is not None and self._wall_last is not None and d > 100000:
                    ok = d <= 1.5e6 * (now - self._wall_last) + 50000      # ... 단 벽시계가 같이 움직이지 않았으면 튐이다
                if ok:
                    if d < 100000:
                        self._step_us += 0.05 * (d - self._step_us)
                    self.t_us += d
                elif d != 0:
                    self.t_us += int(round(self._step_us))
                    self.clock_jumps += 1
            self._raw_us, self._wall_last = raw, now
        if not self.started and self.tracking.all() and self.t_us is not None:
            self.t0_us = self.t_us

    # ---- references (world NED)
    def leaders(self, t: float):
        lr = self.traj.ref(t)
        return lr.p + self.offsets, np.tile(lr.v, (self.F, 1)), np.tile(lr.a, (self.F, 1))

    def ref_world(self, i: int) -> Ref:
        t = self.mission_t()
        LP, LV, LA = self.leaders(t)
        ref = self.cref.ref(i, t, self.P, self.V, self.a_bc, LP, LV, LA, self.yaw0)
        if self.neighbor_ff == "reference":
            self.a_bc[i] = np.asarray(ref.a, float)
        elif self.neighbor_ff == "none":
            self.a_bc[i] = 0.0
        return ref

    def spot_world(self, i: int) -> np.ndarray:
        LP, _, _ = self.leaders(self.mission_t())
        return (self.cref.W @ LP)[i]


class ContainmentTraj:
    """NodeCore / FlightProcedure 가 기체 i 의 'trajectory' 로 보는 객체 (그 PX4 의 local NED)."""

    def __init__(self, i: int, board: Board):
        self.i, self.b = i, board
        self.home = np.zeros(3)
        self.yaw = 0.0

    def start(self, home, yaw):
        self.home, self.yaw = np.asarray(home, float).copy(), float(yaw)

    def describe(self):
        return f"containment, vehicle {self.i + 1} of {self.b.N}, {self.b.duration:.0f} s"

    def duration(self):
        return self.b.duration

    def done(self, t):
        return self.b.done()

    def end_point(self):
        return self.b.spot_world(self.i) - self.b.spawn[self.i]

    def ref(self, t):
        b = self.b
        if not b.started:                       # 다른 기체를 기다리는 동안 자체 제어기로 출발점을 유지한다
            r = Ref(t=0.0, p=self.home.copy(), v=np.zeros(3), a=np.zeros(3), yaw=self.yaw)
        else:
            w = b.ref_world(self.i)
            r = Ref(t=b.mission_t(), p=np.asarray(w.p, float) - b.spawn[self.i], v=np.asarray(w.v, float),
                    a=np.asarray(w.a, float), yaw=self.yaw)
        b.last_ref[self.i] = r
        return r


def vehicle_cfg(cfg: dict, i: int, attacked: list, phases, pilot: bool = True) -> dict:
    """기체 i 의 profile: 기체별 attack on/off, 위상, 이륙 높이."""
    c = copy.deepcopy(cfg)
    c["attack"]["enabled"] = bool(cfg["attack"].get("enabled")) and i in attacked
    if phases is not None:
        c["attack"]["sine"] = dict(c["attack"].get("sine") or {}, phase0=float(np.radians(float(phases[i]))))
    ps = c["node"]["pilot_surrogate"]
    ps["enable"] = bool(pilot)
    ps["takeoff_alt"] = float(-np.asarray(cfg["multi"]["start_p"], float)[i, 2])
    return c


class MultiCore:
    """ROS 없이 Board 하나를 둘러싼 NodeCore N 개. links[i] 는 기체 i 의 PX4Link (시험에서는 대역 객체)."""

    def __init__(self, cfg: dict, links: list, out_dir: str, say=None, now_fn=time.monotonic, pilot: bool = True):
        from sim.multi_runner import attacked_set
        self.cfg, self.out_dir, self.links, self.now_fn = cfg, out_dir, links, now_fn
        self.say = say or (lambda level, msg: print(f"[{level}] {msg}"))
        self.board = Board(cfg)
        b = self.board
        if len(links) != b.N:
            raise ValueError(f"need one link per vehicle ({b.N}), got {len(links)}")
        m = cfg["multi"]
        self.attacked = attacked_set(m.get("attack_uavs", "all"), b.N) if cfg["attack"].get("enabled") else []
        phases = m.get("attack_phase_deg")
        if phases is not None and len(phases) != b.N:
            raise ValueError(f"multi.attack_phase_deg must list one angle per UAV ({b.N}), got {phases!r}")
        self.cores = []
        for i in range(b.N):
            ci = vehicle_cfg(cfg, i, self.attacked, phases, pilot)
            core = NodeCore(ci, "sitl", links[i], os.path.join(out_dir, f"uav{i + 1}"), say=self._sayer(i), now_fn=now_fn)
            tr = ContainmentTraj(i, b)
            core.traj = tr
            core.t_attack = (lambda b=b: b.mission_t() if b.started else -1.0)     # attack 창은 mission 시계 기준
            core.fsm.traj = tr
            self.cores.append(core)
        self.t_wall0 = now_fn()
        self.start_timeout = float((cfg.get("sim") or {}).get("multi_start_timeout_s", 240.0))
        self.finished = False

    def _sayer(self, i):
        return lambda level, msg: self.say(level, f"[UAV {i + 1}] {msg}")

    def on_attitude(self, i: int, st):
        b, core = self.board, self.cores[i]
        # wiring C / D: 자체 attitude 제어기가 넘겨받은 뒤(TRACK 시작 5 s 뒤)부터 준비된 기체로 친다
        b.update(i, st, core.fsm.tracking and (core.fsm.target not in ("C", "D") or core.fsm.tq_reached))
        core.on_attitude(st)
        if i == 0 and b.started and not b.done():
            self._record()

    def all_done(self) -> bool:
        return all(c.fsm.phase.name == "DONE" for c in self.cores)

    def _record(self):
        b, r = self.board, self.board.rec
        LP, _, _ = b.leaders(b.mission_t())
        refs = [x if x is not None else Ref() for x in b.last_ref]
        outs = [c.last_out for c in self.cores]
        z3 = np.zeros(3)
        r["t"].append(b.mission_t()); r["p"].append(b.P.copy()); r["v"].append(b.V.copy()); r["lead"].append(LP)
        r["r"].append(np.array([np.asarray(x.p, float) + b.spawn[i] for i, x in enumerate(refs)]))
        r["rv"].append(np.array([x.v for x in refs])); r["ra"].append(np.array([x.a for x in refs]))
        r["w"].append(np.array([o.atk.w if o is not None else z3 for o in outs]))
        r["on"].append(np.array([bool(o.atk.on) if o is not None else False for o in outs]))
        r["ufb"].append(np.array([o.acmd.u_fb if o is not None else z3 for o in outs]))
        r["dhat"].append(np.array([o.acmd.info.get("d_hat", z3) if o is not None else z3 for o in outs]))
        r["cw"].append(np.array([o.acmd.info.get("W", z3) if o is not None else z3 for o in outs]))
        r["acmd"].append(np.array([o.acmd.a_cmd if o is not None else z3 for o in outs]))

    def land_all(self):
        for link in self.links:
            try:
                link.cmd_land()
            except Exception:  # noqa: BLE001
                pass

    def watchdog(self) -> bool:
        """기체별 watchdog 과 출발 감시. 여기서 mission 을 중단했으면 True (호출한 쪽이 마무리한다)."""
        for c in self.cores:
            c.watchdog()
        b = self.board
        if b.started or b.aborted:
            return False
        bad = [i + 1 for i, c in enumerate(self.cores) if c.fsm.failed]
        if bad:
            self.say("error", f"vehicle(s) {bad} failed before the mission started ({self.cores[bad[0] - 1].fsm.reason}): landing all")
        elif self.now_fn() - self.t_wall0 > self.start_timeout:
            self.say("error", f"mission did not start within {self.start_timeout:.0f} s (tracking {b.tracking.tolist()}): landing all")
        else:
            return False
        b.aborted = True
        self.land_all()
        return True

    def status_line(self) -> str:
        b = self.board
        s = "  ".join(f"{i + 1}:{c.fsm.phase.name}/{c.pilot.stage if c.pilot else '-'} alt {-float(b.P[i, 2]):.1f}"
                      for i, c in enumerate(self.cores))
        return f"mission t {b.mission_t():5.1f}/{b.duration:.0f} s started {b.started}  {s}"

    def save(self) -> dict:
        from sim.multi_runner import containment_metrics
        b, cfg = self.board, self.cfg
        os.makedirs(self.out_dir, exist_ok=True)
        arr = {k: np.asarray(v, dtype=float) for k, v in b.rec.items()}
        ok = len(arr["t"]) > 10
        settle = float((cfg.get("sim") or {}).get("settle_s", 0.0))
        met = containment_metrics(arr, b.cref.W, settle) if ok else {}
        fails = [c.fsm.reason for c in self.cores if c.fsm.failed or c.fsm.safety_trip]
        met.update({"diverged": bool(fails) or not ok or b.aborted, "diverge_reason": "; ".join(fails) or ("aborted" if b.aborted else ""),
                    "n_uav": b.N, "n_leader": b.F, "controller": cfg["controller"], "wiring": cfg["wiring"], "mode": "sitl",
                    "attacked_uavs": [i + 1 for i in self.attacked], "settle_s": settle, "duration": b.duration,
                    "neighbor_ff": b.neighbor_ff, "neighbor_trust": b.beta, "rms_att_deg": [],
                    "mission_s": float(arr["t"][-1]) if ok else 0.0, "position_source": "PX4 EKF2 local position + spawn",
                    "clock_jumps": int(b.clock_jumps)})
        if ok:
            np.savez_compressed(os.path.join(self.out_dir, "multi.npz"), W=b.cref.W, c=b.cref.c, offsets=b.offsets,
                                start_p=b.start_p, **arr)
        with open(os.path.join(self.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(met, f, indent=2, default=float)
        return met

    def finish(self) -> dict:
        if self.finished:
            return {}
        self.finished = True
        met = self.save()
        for c in self.cores:
            c.close()
        return met


class PX4LinkNS(PX4Link):
    """PX4 instance 하나의 PX4Link: topic 은 namespace 아래 (instance 0 은 '', k > 0 은 '/px4_k'),
    vehicle command 는 그 MAV_SYS_ID (k + 1) 로 보낸다."""

    def __init__(self, node, node_cfg, ns: str, sys_id: int, field_mode: bool = False, **kw):
        self.ns, self.sys_id = ns, int(sys_id)
        super().__init__(node, node_cfg, field_mode=field_mode, **kw)    # field: vehicle_command 없음 (swarm_node.py)

    def _resolve_all(self):
        wanted = {k: (self.ns + base, typ) for k, (base, typ) in {**TOPICS_OUT, **TOPICS_IN}.items()}
        probe = self.ns + "/fmu/out/vehicle_status"
        timeout = float(self.cfg.get("topics", {}).get("resolve_timeout_s", 5.0))
        t0 = time.monotonic()
        while True:
            snap = list(self.node.get_topic_names_and_types())
            if any(n.startswith(probe) for n, _ in snap) or time.monotonic() - t0 >= timeout:
                break
            time.sleep(0.25)
        if not any(n.startswith(probe) for n, _ in snap):
            self.log.warning(f"PX4 topics under '{self.ns or '/'}' not found within {timeout:.0f} s; using base names")
        names = resolve_names(snap, wanted)
        for n in names.values():
            if any(n.endswith(f) for f in FORBIDDEN_TOPICS):
                raise RuntimeError(f"refusing to use forbidden topic {n}")
        return names

    def send_cmd(self, command, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=float("nan"), p6=float("nan"), p7=float("nan")):
        if self.field or "cmd" not in self.pub:
            raise PermissionError("vehicle_command is forbidden in field mode (the human pilot arms/takes off)")
        m = fill_cmd(self.msgs.VehicleCommand(), command, p1, p2, p3, p4, p5, p6, p7, self._now_us())
        m.target_system = self.sys_id
        self.pub["cmd"].publish(m)


def make_node(cfg: dict, out_dir: str):
    import rclpy
    from rclpy.node import Node

    class MultiNode(Node):
        def __init__(self):
            super().__init__("uav_lqr_hinf_containment")
            n = len(cfg["multi"]["start_p"])
            self.links = [PX4LinkNS(self, cfg["node"], "" if i == 0 else f"/px4_{i}", i + 1) for i in range(n)]
            self.mc = MultiCore(cfg, self.links, out_dir, say=self._say)
            self.mc.board.wall = time.monotonic
            for i, link in enumerate(self.links):
                link.on_attitude = self._cb(i)
                link.check_foreign_publishers()
            self.create_timer(1.0 / float(cfg["node"]["safety"]["watchdog_hz"]), self._watchdog)
            self.create_timer(2.0, lambda: self.get_logger().info(self.mc.status_line()))
            b = self.mc.board
            self.get_logger().info(f"containment node: {b.N} vehicles, controller {cfg['controller']}, wiring {cfg['wiring']}, "
                                   f"attack on {[x + 1 for x in self.mc.attacked]}, mission {b.duration:.0f} s, log {out_dir}")

        def _say(self, level, msg):
            lg = self.get_logger()
            if level == "error":                    # severity 마다 호출 위치를 따로 둔다 (rclpy 는 한 위치에서 severity 가 바뀌면 거부)
                lg.error(msg)
            elif level == "warn":
                lg.warning(msg)
            else:
                lg.info(msg)

        def _cb(self, i):
            def on_att(st):
                self.mc.on_attitude(i, st)
                if self.mc.all_done() and not self.mc.finished:
                    self.finish()
            return on_att

        def _watchdog(self):
            if self.mc.watchdog():
                self.finish()

        def finish(self):
            if self.mc.finished:
                return
            met = self.mc.finish()
            self.get_logger().info(f"finished: mission {met.get('mission_s', 0.0):.1f} s, diverged {met.get('diverged')} "
                                   f"{met.get('diverge_reason', '')}")
            # callback 안에서 부른 rclpy.shutdown() 은 돌아오지 않는다 (프로세스가 남아 일괄 실행이 timeout 까지 기다렸다).
            # 이 시점에는 모두 저장했으므로 강제 종료 timer 를 먼저 걸고 정상 shutdown 을 시도한다.
            mc = self.mc
            code = 3 if (mc.board.aborted or any(c.fsm.failed for c in mc.cores) or not mc.board.started) else 0
            import threading
            t = threading.Timer(2.0, lambda: os._exit(code))
            t.daemon = True
            t.start()
            if rclpy.ok():
                rclpy.shutdown()

    return MultiNode()


def main(cfg: dict, out_dir: str) -> int:
    import rclpy
    rclpy.init()
    try:
        node = make_node(cfg, out_dir)
    except (RuntimeError, PermissionError, ValueError, NotImplementedError) as e:
        print(f"[multi_node] REFUSED at node start: {type(e).__name__}: {e}", file=sys.stderr)
        if rclpy.ok():
            rclpy.shutdown()
        return 2

    def _sig(signum, frame):
        node.get_logger().warning(f"signal {signum}: landing every vehicle and closing")
        node.mc.land_all()
        node.finish()

    signal.signal(signal.SIGTERM, _sig)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        _sig(2, None)
    finally:
        if not node.mc.finished:
            node.finish()
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()
    mc = node.mc
    bad = mc.board.aborted or any(c.fsm.failed for c in mc.cores) or not mc.board.started
    return 3 if bad else 0
