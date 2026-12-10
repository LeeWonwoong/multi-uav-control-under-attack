"""기체별 containment 의 지상국 (Isaac SITL 과 실기 공통).

    python3 -m ros2_pegasus_isaac.swarm_ground [--profile P] [--set ...] [--out DIR] [--auto-go S] [--duration S]

공용 domain (multi.swarm.domain_id, 20) 에만 들어간다. PX4 topic 도 px4_msgs 도 필요 없으므로 기체 network 에 붙은
ROS 2 노트북이면 어디서나 돈다. 하는 일:
  * 기체별 마지막 상태 메시지(/swarm/uav<n>/state)를 보여 준다: age, phase, ready, started, mission 시각, world position,
    속도, 가장 가까운 다른 기체까지 거리, 기체별 frame 유효 여부.
  * multi.swarm.cmd_topic 으로 지상 명령을 보낸다 (std_msgs/String "go <seq>" / "hold <seq>", RELIABLE, 2 s 동안 10 번 반복.
    기체는 sequence 번호마다 한 번만 실행한다):
        g  GO          mission 을 지금 시작한다 (multi.swarm.start: go 인 기체 node 가 이 명령을 기다린다. 자기가 보기에
                       모든 기체가 ready 가 아니면 기체가 거부한다)
        h  ALL HOLD    ALIGN / TRACK 인 모든 기체가 PX4 position hold 로 trip 한다 (그다음 조종사가 착륙)
        a  ATTACK ON   여기서 고른 신호와 기체 (--attack-kind sine | gamma2 | gamma16, --attack-uavs 1 | all | 2,3).
                       TRACK 중에만 걸리고, 한 번 켤 때마다 최대 attack.rc.max_s
        s  ATTACK OFF  모든 기체의 attack 을 한 번에 끈다 (표의 ATK 열은 기체 각자가 보고한 상태)
        q  quit        (기체에는 영향 없음)
    --auto-go S: 모든 기체가 S 초 동안 ready 이면 스스로 GO 를 보낸다 (운용자 없는 SITL 실행).
  * DIR/ground.csv (갱신마다 기체별 한 줄), DIR/ground_states.csv (들은 상태 메시지 전부, 기체당 50 Hz:
    scripts/field/plot_ground.py), DIR/ground_cmds.json 을 쓴다.
핵심 로직 (GroundCore) 은 ROS 를 쓰지 않는다 (tests/test_swarm.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from ros2_pegasus_isaac.swarm_core import PHASE_CODE, Peers, pack_cmd, swarm_cfg  # noqa: E402

PHASE_NAME = {v: k for k, v in PHASE_CODE.items()}


class GroundCore:
    def __init__(self, cfg: dict, now_fn=time.monotonic):
        self.sw = swarm_cfg(cfg)
        self.n = len(cfg["multi"]["start_p"])
        self.now_fn = now_fn
        self.peers = Peers(self.n, now_fn)
        self.seq = 0
        self.sent = []                     # (wall, kind, seq)
        self.ready_since = None
        self.auto_go_sent = False
        self.attack_on = False
        self.attack_kind = "sine"                # attack 신호는 지상에서 고른다 (--attack-kind)
        self.attack_uavs = [1]                   # attack 대상 기체 (--attack-uavs)

    def on_state(self, data, rx=None):
        self.peers.put(data, rx)

    def rows(self, now=None):
        """기체별로 표에 보일 값의 dict (아무것도 듣지 못한 기체는 heard False 만)."""
        now = self.now_fn() if now is None else now
        snap = self.peers.snapshot()
        P = {k: m["p"] for k, (m, _) in snap.items() if m["valid"] and np.all(np.isfinite(m["p"]))}
        out = []
        for k in range(1, self.n + 1):
            got = snap.get(k)
            if got is None:
                out.append({"uav": k, "heard": False})
                continue
            m, rx = got
            others = [float(np.linalg.norm(P[k] - P[j])) for j in P if j != k] if k in P else []
            out.append({"uav": k, "heard": True, "age": now - rx, "phase": PHASE_NAME.get(m["phase"], "?"),
                        "ready": m["ready"], "started": m["started"], "valid": m["valid"],
                        "mission_t": m["mission_t"], "p": m["p"], "speed": float(np.linalg.norm(m["v"])),
                        "nearest": min(others) if others else float("nan"), "msgs": self.peers.count.get(k, 0),
                        "stage": int(m.get("stage", 0)), "atk": bool(m.get("atk", False))})
        return out

    def all_ready(self, now=None) -> bool:
        rs = self.rows(now)
        return all(r["heard"] and r["ready"] and r["age"] <= float(self.sw["stale_s"]) for r in rs)

    def any_started(self, now=None) -> bool:
        return any(r["heard"] and r["started"] for r in self.rows(now))

    def all_done(self, now=None) -> bool:
        rs = self.rows(now)
        return all(r["heard"] and r["phase"] == "DONE" for r in rs) or (
            self.any_started(now) and all((not r["heard"]) or r["age"] > 5.0 for r in rs))

    def toggle_attack(self) -> str:
        return self.attack(not self.attack_on)

    def mission_time(self, now=None) -> float:
        """가장 앞선 기체의 mission 시각에 그 마지막 상태 메시지의 age 를 더한 값 (메시지가 오는 동안과 메시지 사이에도
        기체 시계는 흐른다). 아무도 시작하지 않았으면 -1."""
        stale = float(self.sw["stale_s"])
        return max((r["mission_t"] + min(max(r["age"], 0.0), stale) for r in self.rows(now)
                    if r["heard"] and r["started"] and r["mission_t"] >= 0.0), default=-1.0)

    def auto_attack(self, window, now=None):
        """mission 시각 window = (T_ON, T_OFF) 에 attack 키를 스스로 누른다. switch 를 바꿔야 하면 명령 문자열, 아니면 None.
        빠른 timer 에서 부른다. 표 갱신(terminal 이 없으면 2 s 마다)에서 부르면 switch 가 0.5-1.5 s 늦고 실행마다 달라진다."""
        if not window or len(window) != 2:
            return None
        mt = self.mission_time(now)
        if mt < 0.0:
            return None
        if (not self.attack_on and window[0] <= mt < window[1]) or (self.attack_on and mt >= window[1]):
            return self.attack(not self.attack_on)
        return None

    def attack(self, on: bool) -> str:
        """'atk_on <seq> <signal> <vehicles>' (이 지상 도구에서 고른 값) / 'atk_off <seq>' (모든 기체)."""
        self.attack_on = bool(on)
        if on:
            return self.command("atk_on", attack=(self.attack_kind, self.attack_uavs))
        return self.command("atk_off")

    def command(self, kind: str, attack=None) -> str:
        # 벽시계 ms: 이 도구를 다시 켜도 값이 커지므로 기체가 새 명령을 옛 명령의 반복으로 보지 않는다.
        # 한 실행 안에서는 엄격히 증가한다
        self.seq = max(self.seq + 1, int(time.time() * 1000))
        self.sent.append((self.now_fn(), kind, self.seq))
        centre = self.hover_centre() if (kind == "go" and self.sw["centre"] == "hover") else None
        heading = self.hover_heading() if (centre is not None and self.sw.get("heading") == "hover") else None
        if centre is not None:
            hd = f", heading {np.degrees(heading):.0f} deg" if heading is not None else ""
            self.sent[-1] = (self.sent[-1][0], f"go centre N {centre[0]:.2f} E {centre[1]:.2f}{hd}", self.seq)
        if attack is not None:
            who = "all" if attack[1] == "all" else ",".join(str(x) for x in attack[1])
            self.sent[-1] = (self.sent[-1][0], f"atk_on {attack[0]} -> {who}", self.seq)
        return pack_cmd(kind, self.seq, centre, attack, heading)

    def hover_centre(self, now=None):
        """기체들의 최신 유효 위치(1 s 안에 들은 것)의 (north, east) 평균. 없으면 None."""
        now = self.now_fn() if now is None else now
        P = [m["p"][:2] for (m, rx) in self.peers.snapshot().values()
             if m["valid"] and np.all(np.isfinite(m["p"][:2])) and now - rx <= 1.0]
        return tuple(float(x) for x in np.mean(P, axis=0)) if P else None

    def hover_heading(self, now=None):
        """기체들의 평균 기수 방향 [rad] (1 s 안에 들은 최신 heading 의 원형 평균). 없으면 None.
        multi.swarm.heading hover 로 돌리는 경로(직선 비행 VL)의 '앞' 방향이 된다."""
        now = self.now_fn() if now is None else now
        y = [m["yaw"] for (m, rx) in self.peers.snapshot().values()
             if m["valid"] and np.isfinite(m.get("yaw", np.nan)) and now - rx <= 1.0]
        if not y:
            return None
        return float(np.arctan2(np.mean(np.sin(y)), np.mean(np.cos(y))))

    def auto_go(self, hold_s: float, now=None):
        """모든 기체가 hold_s 초 동안 ready 였고 아직 아무도 시작하지 않았으면 GO 명령 문자열, 아니면 None."""
        now = self.now_fn() if now is None else now
        if self.auto_go_sent or self.any_started(now):
            return None
        if not self.all_ready(now):
            self.ready_since = None
            return None
        if self.ready_since is None:
            self.ready_since = now
        if now - self.ready_since >= hold_s:
            self.auto_go_sent = True
            return self.command("go")
        return None

    def table(self, now=None) -> str:
        rs = self.rows(now)
        lines = [f"swarm ground  domain {self.sw['domain_id']}  {time.strftime('%H:%M:%S')}  all ready: "
                 f"{'YES' if self.all_ready(now) else 'no'}   attack: {self.attack_kind} -> "
                 f"{'all' if self.attack_uavs == 'all' else ','.join(map(str, self.attack_uavs))}"
                 f"   [g] GO  [a] ATTACK ON  [s] ATTACK OFF  [h] ALL HOLD  [q] quit",
                 " UAV  msgs  age[s]  phase  ready stage  mission[s]   N[m]    E[m]    D[m]   |v|  nearest[m]  ATK"]
        for r in rs:
            if not r["heard"]:
                lines.append(f"  {r['uav']}      -       -  (no message)")
                continue
            p = r["p"] if r["valid"] else [float("nan")] * 3
            lines.append(f"  {r['uav']}  {r['msgs']:5d}  {r['age']:6.2f}  {r['phase']:5s}  {'Y' if r['ready'] else '-':^5s} "
                         f"{('-', 'gath', 'spot', 'run')[min(max(r['stage'], 0), 3)] if r['stage'] or not r['started'] else 'run':^5s} {r['mission_t']:9.1f}  {p[0]:6.2f}  {p[1]:6.2f}  {p[2]:6.2f}"
                         f"  {r['speed']:4.2f}  {r['nearest']:7.2f}  {'ON' if r.get('atk') else ' -'}"
                         + ("  STALE" if r["age"] > float(self.sw["stale_s"]) else ""))
        if self.sent:
            t, k, q = self.sent[-1]
            lines.append(f"last command: {k.upper()} #{q}")
        return "\n".join(lines)

    def csv_rows(self, now=None):
        t = time.time()
        for r in self.rows(now):
            if r["heard"]:
                p = r["p"]
                yield (f"{t:.3f},{r['uav']},{r['age']:.3f},{r['phase']},{int(r['ready'])},{int(r['started'])},"
                       f"{r['mission_t']:.3f},{p[0]:.3f},{p[1]:.3f},{p[2]:.3f},{r['speed']:.3f},{r['nearest']:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "sitl_swarm_local45.yaml"))
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "swarm_ground", time.strftime("%m%d_%H%M%S")))
    ap.add_argument("--auto-go", type=float, default=-1.0, help="모든 기체가 이 시간 [s] 동안 ready 이면 GO 를 보낸다 (<0: 끔)")
    ap.add_argument("--duration", type=float, default=0.0, help="이 시간 [s] 이 지나면 종료 (0: 계속)")
    ap.add_argument("--auto-attack", default="", help="'T_ON,T_OFF': 이 mission 시각 [s] 에 'a' 를 스스로 누른다 "
                                                         "(운용자 없는 SITL 실행)")
    ap.add_argument("--refresh", type=float, default=0.5)
    ap.add_argument("--attack-kind", default="sine", help="attack 키의 신호: sine | gamma2 | gamma16")
    ap.add_argument("--attack-uavs", default="1", help="attack 키의 대상 기체: 1 | all | 2,3")
    a = ap.parse_args(argv)
    from common.params import load_profile
    cfg = load_profile(a.profile, a.set)
    core = GroundCore(cfg)
    from attack.presets import preset_name
    if preset_name(a.attack_kind) is None:
        ap.error(f"--attack-kind {a.attack_kind!r}: sine | gamma2 | gamma16")
    core.attack_kind = preset_name(a.attack_kind)
    core.attack_uavs = "all" if a.attack_uavs == "all" else [int(x) for x in a.attack_uavs.split(",")]
    state = {"quit": False, "t0": time.monotonic()}
    sw = core.sw
    os.makedirs(a.out, exist_ok=True)
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Float64MultiArray, String
    try:                                               # signal 은 직접 처리한다. launcher 의 SIGTERM 이 spin_once 도중
        from rclpy.signals import SignalHandlerOptions  # context 를 닫으면 종료 때 RCLError 가 난다
        rclpy.init(domain_id=int(sw["domain_id"]), signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init(domain_id=int(sw["domain_id"]))
    import signal as _signal
    _signal.signal(_signal.SIGTERM, lambda *_a: state.update(quit=True))
    _signal.signal(_signal.SIGINT, lambda *_a: state.update(quit=True))
    node = Node("swarm_ground")
    qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE,
                     history=QoSHistoryPolicy.KEEP_LAST, depth=5)
    cqos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE,
                      history=QoSHistoryPolicy.KEEP_LAST, depth=10)
    # 들은 상태 메시지 전부(기체당 50 Hz)를 ground_states.csv 에 쓴다. 지상 노트북 자체의 비행 기록이므로
    # Jetson 에서 복사하지 않고 비행 직후 scripts/field/plot_ground.py 로 그릴 수 있다
    from ros2_pegasus_isaac.swarm_core import FIELDS
    fst = open(os.path.join(a.out, "ground_states.csv"), "w", buffering=1 << 16, encoding="utf-8")
    fst.write("wall," + ",".join(FIELDS) + "\n")

    def on_state(m):
        core.on_state(m.data)
        fst.write(f"{time.time():.3f}," + ",".join(f"{float(x):.4f}" for x in m.data) + "\n")

    for k in range(1, core.n + 1):
        node.create_subscription(Float64MultiArray, str(sw["topic"]).format(n=k), on_state, qos)
    pub = node.create_publisher(String, str(sw["cmd_topic"]), cqos)
    tty = sys.stdin.isatty()
    lock = threading.Lock()
    pending = []                                       # [명령 문자열, 남은 반복 횟수]
    fcsv = open(os.path.join(a.out, "ground.csv"), "w", buffering=1, encoding="utf-8")
    fcsv.write("wall,uav,age,phase,ready,started,mission_t,n,e,d,speed,nearest\n")

    def send(kind):
        text = core.attack(kind == "attack_on") if kind in ("attack_on", "attack_off") else core.command(kind)
        with lock:
            pending.append([text, 10])
        print(f"\n>>> {kind.upper()} sent ({text})", flush=True)

    def tick_send():
        with lock:
            for item in pending:
                m = String()
                m.data = item[0]
                pub.publish(m)
                item[1] -= 1
            pending[:] = [x for x in pending if x[1] > 0]

    auto_atk = [float(x) for x in a.auto_attack.split(",")] if a.auto_attack else []

    def auto_attack_tick():
        text = core.auto_attack(auto_atk)
        if text is None:
            return
        m = String()
        m.data = text
        pub.publish(m)                          # 바로 보낸다. 아래 반복은 메시지 유실 대비
        with lock:
            pending.append([text, 10])
        print(f">>> auto ATTACK {'ON' if core.attack_on else 'off'} at mission {core.mission_time():.2f} s ({text})",
              flush=True)

    def refresh():
        if a.auto_go >= 0.0:
            text = core.auto_go(a.auto_go)
            if text is not None:
                with lock:
                    pending.append([text, 10])
                print(f">>> auto GO ({text})", flush=True)
        for line in core.csv_rows():
            fcsv.write(line + "\n")
        print(("\033[H\033[J" if tty else "") + core.table(), flush=True)
        if a.duration > 0 and time.monotonic() - state["t0"] > a.duration:
            state["quit"] = True
        if core.any_started() and core.all_done():
            print("all vehicles done", flush=True)
            state["quit"] = True

    node.create_timer(0.2, tick_send)
    if auto_atk:
        node.create_timer(0.02, auto_attack_tick)
    node.create_timer(a.refresh if tty else max(a.refresh, 2.0), refresh)

    def keys():
        import termios
        import tty as ttym
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            ttym.setcbreak(fd)
            while not state["quit"]:
                ch = sys.stdin.read(1)
                if ch == "g":
                    send("go")
                elif ch == "h":
                    send("hold")
                elif ch == "a":
                    send("attack_on")
                elif ch == "s":
                    send("attack_off")
                elif ch == "q":
                    state["quit"] = True
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if tty:
        threading.Thread(target=keys, daemon=True).start()
    try:
        while rclpy.ok() and not state["quit"]:
            rclpy.spin_once(node, timeout_sec=0.1)
        for _ in range(15):                            # 마지막 명령의 남은 반복을 내보낸다
            if not rclpy.ok():
                break
            rclpy.spin_once(node, timeout_sec=0.1)
    except Exception as e:  # noqa: BLE001  (밖에서 context 를 닫아도 기록은 마무리한다)
        print(f"ground: spin stopped ({type(e).__name__})", flush=True)
    finally:
        fcsv.close()
        fst.close()
        with open(os.path.join(a.out, "ground_cmds.json"), "w", encoding="utf-8") as f:
            json.dump([{"t": round(t - state["t0"], 3), "cmd": k, "seq": q} for t, k, q in core.sent], f, indent=1)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
