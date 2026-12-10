"""containment 기체 한 대(swarm_core.SwarmCore)의 rclpy 배선. ROS domain 두 개를 동시에 쓴다:

  PX4 쪽     기본 context. 이 프로세스의 ROS_DOMAIN_ID = 이 기체 PX4 의 UXRCE_DDS_DOM_ID
             (multi.swarm.px4_domain_base + uav). /fmu topic 이 이 domain 밖으로 나가지 않으므로, namespace 없는 FC 여러 대
             (PX4 v1.16.2 실기에는 namespace parameter 가 없다)가 서로의 topic 을 보지 않는다.
  swarm 쪽   공용 domain multi.swarm.domain_id 의 두 번째 context: /swarm/uav<n>/state
             (std_msgs/Float64MultiArray, swarm_core.FIELDS) 를 자기 것은 publish 하고 다른 기체 것은 모두 subscribe 한다.
             별도 executor thread 가 돌리며, thread-safe 한 peer table 만 채운다.
진입점: python3 -m ros2_pegasus_isaac.swarm_main (SITL 에서는 scripts/run_isaac_swarm.py 가 PX4 instance 마다 하나씩 띄운다).
"""
from __future__ import annotations

import os
import signal
import sys
import threading
import time


def run(cfg: dict, i: int, mode: str, out_dir: str, pilot: bool = True) -> int:
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    from std_msgs.msg import Float64MultiArray, String

    from .multi_node import PX4LinkNS
    from .swarm_core import SwarmCore, swarm_cfg

    sw = swarm_cfg(cfg)
    n = len(cfg["multi"]["start_p"])
    rclpy.init()                                                     # PX4 쪽: 이 프로세스의 ROS_DOMAIN_ID
    sctx = Context()
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(context=sctx, domain_id=int(sw["domain_id"]), signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init(context=sctx, domain_id=int(sw["domain_id"]))
    pnode = Node(f"uav{i + 1}_lqr_hinf")
    snode = Node(f"uav{i + 1}_swarm", context=sctx)
    lg = pnode.get_logger()

    def say(level, msg):
        if level == "error":                      # severity 마다 호출 위치를 따로 둔다 (rclpy 는 한 위치에서 severity 가 바뀌면 거부)
            lg.error(msg)
        elif level == "warn":
            lg.warning(msg)
        else:
            lg.info(msg)

    ns = sw["px4_ns"]
    if ns == "auto":                              # SITL instance k > 0 은 /px4_k 아래, 실기 FC 는 namespace 없음
        ns = "" if (mode == "field" or i == 0) else f"/px4_{i}"
    else:
        ns = str(ns).format(n=i + 1)
    try:
        link = PX4LinkNS(pnode, cfg["node"], ns, sys_id=i + 1, field_mode=(mode == "field"))
        qos = QoSProfile(reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE,
                         history=QoSHistoryPolicy.KEEP_LAST, depth=5)
        topic = lambda k: str(sw["topic"]).format(n=k)                       # noqa: E731
        pub = snode.create_publisher(Float64MultiArray, topic(i + 1), qos)

        def publish(data):
            m = Float64MultiArray()
            m.data = [float(x) for x in data]
            pub.publish(m)

        core = SwarmCore(cfg, i, link, out_dir, mode=mode, publish=publish, say=say, pilot=pilot)
        atk = core.core.cfg["attack"]                 # 이 기체의 attack 설정 (multi.attack_uavs 적용 뒤)
        if atk.get("enabled") and atk.get("trigger") == "rc" and (atk.get("rc") or {}).get("source", "rc") == "rc":
            rc = atk.get("rc") or {}
            name = link.subscribe_rc_switch(rc, on_change=lambda st_: say("info", f"attack switch {rc.get('channel', 'aux1')}: "
                                            + {True: "ON", False: "off"}.get(st_, "unknown (RC lost or stale)")))
            say("info", f"attack armed on the pilot's switch: {name}")
        for j in range(n):
            if j != i:
                snode.create_subscription(Float64MultiArray, topic(j + 1), lambda m: core.on_peer(m.data), qos)
        # 지상국 명령 (swarm_ground.py): RELIABLE QoS, 지상에서도 명령마다 2 s 동안 반복해 보낸다
        cqos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE,
                          history=QoSHistoryPolicy.KEEP_LAST, depth=10)
        snode.create_subscription(String, str(sw["cmd_topic"]), lambda m: core.on_cmd(m.data), cqos)
        link.check_foreign_publishers()
    except (RuntimeError, PermissionError, ValueError, NotImplementedError) as e:
        print(f"[swarm_node uav{i + 1}] REFUSED at start: {type(e).__name__}: {e}", file=sys.stderr)
        for c in (None, sctx):
            try:
                rclpy.shutdown(context=c)
            except Exception:  # noqa: BLE001
                pass
        return 2

    state = {"done": False, "code": None}

    def finish(code=None):
        if state["done"]:
            return
        state["done"] = True
        met = core.finish()
        say("info", f"finished: started {met.get('started')} mission {met.get('mission_s', 0.0):.1f} s trip "
                    f"'{met.get('trip', '')}' peers {met.get('peer_msgs')}")
        code = (3 if (core.aborted or core.core.fsm.failed or not core.board.started) else 0) if code is None else code
        state["code"] = code
        t = threading.Timer(2.0, lambda: os._exit(code))       # callback 안에서 부른 rclpy.shutdown 은 돌아오지 않을 수 있다
        t.daemon = True
        t.start()
        for c in (sctx, None):
            try:
                rclpy.shutdown(context=c)
            except Exception:  # noqa: BLE001
                pass

    def on_att(st):
        core.on_attitude(st)
        if core.done():
            finish()

    link.on_attitude = on_att
    pnode.create_timer(1.0 / float(cfg["node"]["safety"]["watchdog_hz"]),
                       lambda: finish() if core.watchdog() else None)
    pnode.create_timer(2.0, lambda: say("info", core.status_line()))
    say("info", f"swarm node UAV {i + 1}/{n}: PX4 '{ns or '/'}' in ROS_DOMAIN_ID {os.environ.get('ROS_DOMAIN_ID', '0')}, "
                f"states in domain {sw['domain_id']} ({topic(i + 1)}), frame {sw['frame']}, listens to "
                f"{[j + 1 for j in core.board.listen]}, start {sw['start']} (ground {sw['cmd_topic']}), controller "
                f"{cfg['controller']}, wiring {cfg['wiring']}, log {out_dir}")

    def _sig(signum, frame):
        say("warn", f"signal {signum}: PX4 position hold once, closing")
        core.core.shutdown_hold()
        finish(code=3)

    signal.signal(signal.SIGTERM, _sig)
    sex = SingleThreadedExecutor(context=sctx)
    sex.add_node(snode)
    th = threading.Thread(target=sex.spin, daemon=True)
    th.start()
    try:
        rclpy.spin(pnode)
    except KeyboardInterrupt:
        _sig(2, None)
    except Exception as e:  # noqa: BLE001  (finish() 가 context 를 닫으면 spin 은 예외로 끝난다)
        if not state["done"]:
            say("error", f"spin stopped: {type(e).__name__}: {e}")
    finally:
        if not state["done"]:
            finish()
        time.sleep(0.2)
    if state["code"] is not None:                                     # 강제 종료 timer 와 같은 exit code
        return state["code"]
    return 3 if (core.aborted or core.core.fsm.failed or not core.board.started) else 0
