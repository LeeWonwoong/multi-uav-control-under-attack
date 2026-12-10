"""ROS 2 제어기 node (NodeCore 를 감싸는 rclpy 껍데기).

    python3 main.py --mode sitl  --profile config/profiles/sitl_C.yaml
    python3 main.py --mode field --profile config/profiles/field_A.yaml

rclpy / px4_msgs / geometry_msgs 는 make_node()/main() 안에서만 import 한다. main.py 는 이 모듈을 import 하기 전에
ROS 이전 단계의 거부 검사(ROS_DOMAIN_ID, RL 작업 큐 guard, field caps)를 먼저 한다.
Attitude tick: vehicle_attitude 의 새 timestamp_sample 마다 (node.yaml att_trigger vehicle_attitude), 또는 attitude.rate_hz
벽시계 timer 마다 (att_trigger timer: node clock 을 tick 시각으로 넘기고 link state 는 고치지 않는다).
Position step: attitude tick 안에서 attitude_rate/pos_rate tick 마다 (flight/scheduler.py).
PX4 command topic 에 다른 publisher 가 있으면 시작 시점과 IDLE 동안에는 치명 오류다 (PX4Link.check_foreign_publishers).
Watchdog: safety.watchdog_hz 벽시계 timer. SIGINT/SIGTERM: 이 node 가 비행 중이었을 때만 OCM position + hold 를 한 번 보낸다.
비행 절차가 실패하면(pilot surrogate timeout, 거부) exit code 3.
"""
from __future__ import annotations

import json
import os
import signal
import sys
import time

from .node_core import NodeCore


def _debug_publishers(node, enable: bool):
    """선택 사항인 /uavctl/* topic (docs/TOPICS.md §3). 제어 경로에는 쓰지 않는다."""
    if not enable:
        return None
    from geometry_msgs.msg import Vector3Stamped, WrenchStamped
    from rclpy.qos import QoSProfile, QoSReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    q = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT)
    names = ["ref/pos", "ref/vel", "ref/acc", "accel_cmd", "attack_w", "accel_bar", "att_ref/raw", "att_ref/z1",
             "att_ref/z2", "att_ref/z2dot", "att_state", "att_rate", "torque_norm", "thrust_norm"]
    pubs = {n: node.create_publisher(Vector3Stamped, f"/uavctl/{n}", q) for n in names}
    pubs["wrench_cmd"] = node.create_publisher(WrenchStamped, "/uavctl/wrench_cmd", q)
    pubs["rotor_pred"] = node.create_publisher(JointState, "/uavctl/rotor_pred", q)
    pubs["status"] = node.create_publisher(String, "/uavctl/status", q)
    return {"pubs": pubs, "V": Vector3Stamped, "W": WrenchStamped, "J": JointState, "S": String}


def _publish_debug(dbg, out, ref, st, stamp_us: int, decimate: int, k: int):
    if dbg is None or out is None or (k % max(1, decimate)) != 0:
        return
    from builtin_interfaces.msg import Time
    P, V = dbg["pubs"], dbg["V"]
    stamp = Time(sec=int(stamp_us // 1_000_000), nanosec=int((stamp_us % 1_000_000) * 1000))

    def v3(name, a, frame):
        m = V()
        m.header.stamp = stamp
        m.header.frame_id = frame
        m.vector.x, m.vector.y, m.vector.z = float(a[0]), float(a[1]), float(a[2])
        P[name].publish(m)

    if out.pos_step:
        v3("ref/pos", ref.p, "ned"); v3("ref/vel", ref.v, "ned"); v3("ref/acc", ref.a, "ned")
        v3("accel_cmd", out.acmd.a_cmd, "ned"); v3("attack_w", out.atk.w, "ned"); v3("accel_bar", out.go.a_lim, "ned")
        v3("att_ref/raw", out.attref.theta_d_raw, "euler_zyx")
    v3("att_ref/z1", out.attref.z1, "euler_zyx"); v3("att_ref/z2", out.attref.dtheta_d, "euler_zyx")
    v3("att_ref/z2dot", out.attref.ddtheta_d, "euler_zyx"); v3("att_state", st.Th, "euler_zyx")
    v3("att_rate", out.att.euler_dot, "euler_zyx"); v3("torque_norm", out.tq.tau_norm, "frd")
    v3("thrust_norm", [out.tq.thr_norm, 0.0, 0.0], "frd")
    w = dbg["W"]()
    w.header.stamp = stamp
    w.header.frame_id = "frd"
    w.wrench.force.z = -float(out.go.F)
    w.wrench.torque.x, w.wrench.torque.y, w.wrench.torque.z = (float(x) for x in out.tq.tau_body)
    P["wrench_cmd"].publish(w)
    j = dbg["J"]()
    j.header.stamp = stamp
    j.name = ["f1", "f2", "f3", "f4"]
    j.position = [float(x) for x in out.tq.u_motor_pred]
    j.velocity = [float(x) for x in out.tq.w_pred]
    j.effort = [float(x) for x in out.tq.f_pred]
    P["rotor_pred"].publish(j)


def _publish_status(dbg, events: list):
    """procedure event(phase 변경, trip, handover, 거부)마다 /uavctl/status (std_msgs/String, JSON) 를 한 번 낸다."""
    if dbg is None:
        events.clear()
        return
    S = dbg["S"]
    for level, msg, phase, ctrl_mode in events:
        m = S()
        m.data = json.dumps({"level": level, "phase": phase, "ctrl_mode": ctrl_mode, "msg": msg})
        dbg["pubs"]["status"].publish(m)
    events.clear()


def make_node(cfg: dict, mode: str, out_dir: str):
    import rclpy
    from rclpy.node import Node

    from .px4_io import PX4Link

    class ControllerNode(Node):
        def __init__(self):
            super().__init__("uav_lqr_hinf_controller")
            node_cfg = cfg["node"]
            self.link = PX4Link(self, node_cfg, field_mode=(mode == "field"))
            say = self._say
            self.core = NodeCore(cfg, mode, self.link, out_dir, say=say)
            atk = cfg["attack"]
            self._t0_node = time.monotonic()
            if atk.get("enabled") and atk.get("trigger", "window") == "rc":
                rc = atk.get("rc") or {}
                ch = rc.get("channel", "aux1")
                topic = self.link.subscribe_rc_switch(rc, on_change=lambda s: self._say(
                    "info", f"attack switch {ch}: " + {True: "ON", False: "off"}.get(s, "unknown (RC lost or stale)")))
                say("info", f"attack {atk.get('profile')} armed on the pilot's switch: {topic} {ch} > "
                            f"{rc.get('threshold', 0.9)}, off -> on while tracking, at most {rc.get('max_s', 20.0)} s each")
            self.dbg = _debug_publishers(self, bool(node_cfg.get("debug", {}).get("enable", False)))
            self.decimate = int(node_cfg.get("debug", {}).get("decimate", 1))
            if node_cfg.get("att_trigger", "vehicle_attitude") == "vehicle_attitude":
                self.link.on_attitude = self._on_att
            else:
                say("warn", "att_trigger: timer -- the tick, the trajectory and dt follow THIS computer's wall clock, not "
                            "PX4 time (diagnostics only; in SITL the trajectory runs 1/RTF too fast)")
                self.create_timer(1.0 / cfg["attitude"]["rate_hz"], self._on_timer)
            self.create_timer(1.0 / float(node_cfg["safety"]["watchdog_hz"]), self._watchdog)
            self.status_period = float(node_cfg["log"]["status_period"])
            self._t_status = time.monotonic()
            r = self.core.rates
            self._say("info", f"uav_lqr_hinf node: mode={mode} profile={cfg.get('name')} target={cfg.get('target')} "
                              f"wiring={cfg['wiring']} controller={cfg['controller']} "
                              f"att_controller={self.core.att_ctrl.name} pos_hz={r['pos_hz']} "
                              f"att_hz={r['att_hz']} generator={self.core.pipe.cf['generator']} "
                              f"frame={self.core.att_ctrl.output_frame} log={self.core.csv_path} "
                              f"ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', 'unset')}")
            self.link.check_foreign_publishers()     # RuntimeError 면 main() 이 spin 전에 거부한다

        def _say(self, level, msg):
            lg = self.get_logger()
            if level == "error":
                lg.error(msg)
            elif level == "warn":
                lg.warning(msg)
            else:
                lg.info(msg)

        def _on_att(self, st, t_tick_us=None):
            self.core.on_attitude(st, t_tick_us)
            _publish_debug(self.dbg, self.core.last_out, self.core.traj.ref(self.core.fsm.t_traj)
                           if self.core.fsm.tracking else self.core._hold_ref(st), st,
                           int(st.t_att_us or 0), self.decimate, self.core.tick_n)
            _publish_status(self.dbg, self.core.status_events)
            self._status()
            if self.core.fsm.phase.name == "DONE" and not self.core.finished:
                self._finish()

        def _on_timer(self):
            st = self.link.read()
            if st.t_att_us is None:
                return
            # timer 모드: tick 시각은 node clock 이다. st 의 PX4 timestamp 는 그대로 두므로, publish 하는 thrust/torque 의
            # timestamp_sample 과 handover trim 창은 계속 st.t_att_us 를 쓴다
            self._on_att(st, int(self.get_clock().now().nanoseconds // 1000))

        def _watchdog(self):
            self.core.watchdog()

        def _status(self):
            now = time.monotonic()
            if now - self._t_status < self.status_period:
                return
            self._t_status = now
            c, st = self.core, self.link.read()
            bad = self.link.foreign_publishers()
            if bad:
                msg = "another node publishes PX4 commands: " + ", ".join(f"{t} ({n})" for t, n in bad)
                if c.fsm.phase.name == "IDLE":
                    c.fsm.fail(msg + " -- refusing to start")
                    c._flush()
                else:
                    self._say("error", msg + " -- commands are fighting")
            extra = c.pilot.status_extra() if c.pilot else ""
            sw = getattr(self.link, "rc_switch", None)
            if sw is not None:
                extra += f"switch {sw.channel} {sw.value if sw.value is not None else '-'} ({sw.n} msgs) "
                if sw.n == 0 and now - self._t0_node > 5.0 and not getattr(self, "_warned_no_rc", False):
                    self._warned_no_rc = True
                    self._say("warn", "no /fmu/out/manual_control_setpoint for 5 s: the attack switch is closed "
                                      "(firmware topic list, RC link, RC_MAP_AUX*)")
            blk = f" start blocked: {c.rate_block}" if (c.rate_block and c.fsm.phase.name == "IDLE") else ""
            lv = c.rates_live
            rates = (f"att {lv['att_hz']:.1f} Hz pos {lv['pos_hz']:.1f} Hz dt p95 {lv['dt_p95_ms']:.1f} ms "
                     f"rtf {lv['rtf']:.2f} jumps {lv['jumps']}  " if lv else "")
            self._say("info", f"[{c.fsm.phase.name}/{c.fsm.ctrl_mode}] alt {-st.p[2]:.2f} m  "
                              f"tick max {c.tick_ms_max:.2f} ms (over {c.tick_over})  pos/att {c.pipe.sched.n_pos}/"
                              f"{c.pipe.sched.n_att}  {rates}{extra}{blk}")

        def _finish(self):
            s = self.core.summary()
            self._say("info", f"finished: {s}")
            self.core.close()
            # callback 안에서 부른 rclpy.shutdown() 은 돌아오지 않을 수 있다(Isaac 비행에서 확인, multi_node.py).
            # 기록은 이미 닫았으므로 강제 종료 timer 를 먼저 걸고 정상 shutdown 을 시도한다.
            import threading
            code = 3 if self.core.fsm.failed else 0
            t = threading.Timer(2.0, lambda: os._exit(code))
            t.daemon = True
            t.start()
            if rclpy.ok():
                rclpy.shutdown()

    return ControllerNode()


def main(cfg: dict, mode: str = "sitl", out_dir: str | None = None) -> int:
    """main.py --mode sitl|field 가 부르는 진입점. process exit code 를 돌려준다."""
    import rclpy
    out_dir = out_dir or os.path.join(cfg["node"]["log"]["dir"], f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}")
    rclpy.init()
    try:
        node = make_node(cfg, mode, out_dir)
    except (RuntimeError, PermissionError, ValueError) as e:    # 다른 command publisher, field 거부, 설정 오류
        print(f"[uav_lqr_hinf] REFUSED at node start: {e}", file=sys.stderr)
        if rclpy.ok():
            rclpy.shutdown()
        return 2

    def _sig(signum, frame):
        node.get_logger().warning(f"signal {signum}: sending PX4 position hold once and closing the log")
        node.core.shutdown_hold()
        if rclpy.ok():
            rclpy.shutdown()

    signal.signal(signal.SIGTERM, _sig)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.core.shutdown_hold()
    finally:
        node.core.close()
        try:
            node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()
    return 3 if node.core.fsm.failed else 0


if __name__ == "__main__":
    sys.exit("use: python3 main.py --mode sitl|field --profile config/profiles/<name>.yaml")
