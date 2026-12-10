"""PX4 uXRCE-DDS 입출력. 참고 node (docs/reference/singleUAV_offboard_adp.py) 의 PX4Link 를 옮겨 고친 것이다.
rclpy / px4_msgs 는 함수 안에서 늦게 import 하므로 `import ros2_pegasus_isaac.px4_io` 는 ROS 없이도 된다.
fill_* helper 는 순수 함수라 types.SimpleNamespace 로 시험할 수 있다. Topic 이름, type, 주기, 좌표계: docs/TOPICS.md §1.

참고 node 와 다른 점: thrust 를 torque 보다 먼저 publish 한다 (PX4 allocator 는 torque 가 갱신될 때 돈다, ControlAllocator.cpp);
send_motors (wiring D); vehicle_odometry 상태 입력; thrust/torque 의 timestamp_sample = 계산에 쓴 attitude sample;
topic 이름 결정은 graph scan 한 번; field 모드는 vehicle_command 를 거부; /fmu/in/actuator_attack 은 만들지 않는다;
자체 command topic 에 다른 publisher 가 있으면 log 한 줄로 끝내지 않고 치명 오류로 멈춘다 (check_foreign_publishers).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from common.frames import euler_to_quat, quat_to_euler, quat_to_R
from common.stamp_clock import StampClock
from common.types import ARMING_ARMED, VehicleState

NAN = float("nan")
OCM_FLAGS = ("position", "velocity", "acceleration", "attitude", "body_rate", "thrust_and_torque", "direct_actuator")
KIND_TO_FLAG = {"pos": "position", "acc": "acceleration", "att": "attitude", "tq": "thrust_and_torque",
                "mot": "direct_actuator"}
FORBIDDEN_TOPICS = ("/fmu/in/actuator_attack",)

# 기본 topic 이름 -> px4_msgs type (이름을 정할 때 _v<N> 판이 있으면 그것을 쓴다)
TOPICS_OUT = {"status": ("/fmu/out/vehicle_status", "VehicleStatus"),
              "local_position": ("/fmu/out/vehicle_local_position", "VehicleLocalPosition"),
              "attitude": ("/fmu/out/vehicle_attitude", "VehicleAttitude"),
              "angular_velocity": ("/fmu/out/vehicle_angular_velocity", "VehicleAngularVelocity"),
              "odometry": ("/fmu/out/vehicle_odometry", "VehicleOdometry"),
              "torque_sp_out": ("/fmu/out/vehicle_torque_setpoint", "VehicleTorqueSetpoint")}
TOPICS_IN = {"ocm": ("/fmu/in/offboard_control_mode", "OffboardControlMode"),
             "traj": ("/fmu/in/trajectory_setpoint", "TrajectorySetpoint"),
             "cmd": ("/fmu/in/vehicle_command", "VehicleCommand"),
             "att_sp": ("/fmu/in/vehicle_attitude_setpoint", "VehicleAttitudeSetpoint"),
             "thrust": ("/fmu/in/vehicle_thrust_setpoint", "VehicleThrustSetpoint"),
             "torque": ("/fmu/in/vehicle_torque_setpoint", "VehicleTorqueSetpoint"),
             "motors": ("/fmu/in/actuator_motors", "ActuatorMotors")}
TOPIC_MANUAL = ("/fmu/out/manual_control_setpoint", "ManualControlSetpoint")     # attack 스위치 전용 (attack.trigger rc)
VEHICLE_CMD_NAV_LAND, VEHICLE_CMD_NAV_TAKEOFF = 21, 22                    # PX4 msg/VehicleCommand.msg
VEHICLE_CMD_DO_SET_MODE, VEHICLE_CMD_COMPONENT_ARM_DISARM = 176, 400     # PX4 msg/VehicleCommand.msg


def load_px4_msgs():
    """px4_msgs.msg 를 늦게 import 한다 (ROS 를 source 하지 않았으면 안내를 붙인 ImportError)."""
    try:
        from px4_msgs import msg as m  # noqa: WPS433 (일부러 늦게 import)
    except ImportError as e:
        raise ImportError("px4_msgs not importable: source /opt/ros/<distro>/setup.bash and the px4_msgs workspace "
                          "(this machine: ~/colcon_ws/install/setup.bash)") from e
    return m


def make_qos(node_cfg: dict):
    from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
    q = node_cfg["qos"]
    rel = QoSReliabilityPolicy.BEST_EFFORT if q["reliability"] == "best_effort" else QoSReliabilityPolicy.RELIABLE
    dur = (QoSDurabilityPolicy.TRANSIENT_LOCAL if q["durability"] == "transient_local"
           else QoSDurabilityPolicy.VOLATILE)
    return QoSProfile(reliability=rel, durability=dur, history=QoSHistoryPolicy.KEEP_LAST, depth=int(q["depth"]))


# ------------------------------------------------------------------ 순수 fill helper
def _f3(a):
    return [float(a[0]), float(a[1]), float(a[2])]


def fill_ocm(m, kind: str, now_us: int):
    """flag 하나만 True (direct_actuator 포함)."""
    if kind not in KIND_TO_FLAG:
        raise ValueError(f"unknown OCM kind {kind!r}")
    m.timestamp = int(now_us)
    for f in OCM_FLAGS:
        setattr(m, f, f == KIND_TO_FLAG[kind])
    return m


def fill_traj_pos(m, p, v=None, a=None, yaw=0.0, now_us: int = 0):
    """position 은 항상, velocity/acceleration 은 주어질 때만 채우고 아니면 NaN. jerk, yawspeed 는 NaN."""
    m.timestamp = int(now_us)
    m.position = _f3(p)
    m.velocity = _f3(v) if v is not None else [NAN, NAN, NAN]
    m.acceleration = _f3(a) if a is not None else [NAN, NAN, NAN]
    m.jerk = [NAN, NAN, NAN]
    m.yaw = float(yaw)
    m.yawspeed = NAN
    return m


def fill_traj_acc(m, a, yaw=0.0, now_us: int = 0):
    """acceleration 만 담은 setpoint [m/s^2 NED, 중력 제외]. position/velocity 는 NaN."""
    m.timestamp = int(now_us)
    m.position = [NAN, NAN, NAN]
    m.velocity = [NAN, NAN, NAN]
    m.acceleration = _f3(a)
    m.jerk = [NAN, NAN, NAN]
    m.yaw = float(yaw)
    m.yawspeed = NAN
    return m


def fill_att_sp(m, theta_d, thr, now_us: int = 0):
    """q_d = euler_to_quat(Theta_d), thrust_body = [0, 0, -thr]."""
    m.timestamp = int(now_us)
    m.q_d = [float(x) for x in euler_to_quat(theta_d)]
    m.thrust_body = [0.0, 0.0, -float(thr)]
    if hasattr(m, "yaw_sp_move_rate"):
        m.yaw_sp_move_rate = 0.0
    if hasattr(m, "reset_integral"):
        m.reset_integral = False
    return m


def fill_thrust(m, thr_n, ts_sample_us: int, now_us: int):
    m.timestamp = int(now_us)
    m.timestamp_sample = int(ts_sample_us)
    m.xyz = [0.0, 0.0, -float(thr_n)]          # FRD z: 위쪽 thrust 는 음수
    return m


def fill_torque(m, tau_n, ts_sample_us: int, now_us: int):
    m.timestamp = int(now_us)
    m.timestamp_sample = int(ts_sample_us)
    m.xyz = _f3(tau_n)
    return m


def fill_motors(m, u4, ts_sample_us: int, now_us: int):
    """ActuatorMotors: control[0:4] = u_i (motor i = CA_ROTORi), control[4:12] = NaN (disarmed), reversible 아님."""
    m.timestamp = int(now_us)
    m.timestamp_sample = int(ts_sample_us)
    m.reversible_flags = 0
    m.control = [float(np.clip(u, 0.0, 1.0)) for u in np.asarray(u4, float)[:4]] + [NAN] * 8
    return m


def fill_cmd(m, command: int, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=NAN, p6=NAN, p7=NAN, now_us: int = 0):
    """p5/p6 (lat/lon), p7 (alt) 가 NaN 이면 PX4 가 현재 값을 쓴다. 이 자리에 0 을 보내지 않는다."""
    m.timestamp = int(now_us)
    m.param1, m.param2, m.param3, m.param4 = float(p1), float(p2), float(p3), float(p4)
    m.param5, m.param6, m.param7 = float(p5), float(p6), float(p7)
    m.command = int(command)
    m.target_system = 1
    m.target_component = 1
    m.source_system = 1
    m.source_component = 1
    m.from_external = True
    return m


def resolve_names(available: list[tuple[str, list[str]]], wanted: dict) -> dict:
    """graph snapshot [(name, [types])] 에서 `base` 또는 `base_v<N>` (가장 큰 N) 을 고른다. 없으면 base."""
    names = {n for n, _ in available}
    out = {}
    for key, (base, _typ) in wanted.items():
        cands = [n for n in names if n == base or (n.startswith(base + "_v") and n[len(base) + 2:].isdigit())]
        if not cands:
            out[key] = base
        else:
            out[key] = max(cands, key=lambda n: -1 if n == base else int(n[len(base) + 2:]))
    return out


# ------------------------------------------------------------------ link
class PX4Link:
    """topic, 수신 -> VehicleState, 송신 helper. node 는 rclpy Node (또는 같은 method 를 가진 가짜)."""

    def __init__(self, node, node_cfg: dict, msgs=None, qos=None, field_mode: bool = False, now_us=None, wall_fn=None):
        self.node = node
        self.wall = wall_fn or time.monotonic          # 수신 시각 [s] (stale 판정, stamp 튐 규칙)
        # PX4 stamp 를 연속 시계로 잇는다 (common/stamp_clock.py). node tick 은 이 시계를 쓰고 PX4 로 보내는 stamp 는 원래 값을 쓴다
        self.clocks = {k: StampClock(0.01) for k in ("pos", "att", "rate")}
        self.cfg = node_cfg
        self.log = node.get_logger()
        self.msgs = msgs if msgs is not None else load_px4_msgs()
        self.qos = qos if qos is not None else make_qos(node_cfg)
        self.field = bool(field_mode)
        self._now_us = now_us or (lambda: int(node.get_clock().now().nanoseconds // 1000))
        self.state_source = node_cfg.get("state_source", "split")
        self.st = VehicleState()
        self._have = {"status": False, "pos": False, "att": False}
        self.on_attitude = None              # 새 attitude timestamp_sample 마다 부르는 callback(VehicleState)
        self.torque_sp_hist = []             # /fmu/out/vehicle_torque_setpoint 의 (t_us, xyz) (handover trim 용)
        self.names = self._resolve_all()
        M = self.msgs
        mk = node.create_publisher
        self.pub = {
            "ocm": mk(M.OffboardControlMode, self.names["ocm"], self.qos),
            "traj": mk(M.TrajectorySetpoint, self.names["traj"], self.qos),
            "att_sp": mk(M.VehicleAttitudeSetpoint, self.names["att_sp"], self.qos),
            "thrust": mk(M.VehicleThrustSetpoint, self.names["thrust"], self.qos),
            "torque": mk(M.VehicleTorqueSetpoint, self.names["torque"], self.qos),
            "motors": mk(M.ActuatorMotors, self.names["motors"], self.qos),
        }
        if not self.field:
            self.pub["cmd"] = mk(M.VehicleCommand, self.names["cmd"], self.qos)
        sub = node.create_subscription
        sub(M.VehicleStatus, self.names["status"], self._cb_status, self.qos)
        if self.state_source == "odometry":
            sub(M.VehicleOdometry, self.names["odometry"], self._cb_odom, self.qos)
            sub(M.VehicleLocalPosition, self.names["local_position"], self._cb_pos_meta, self.qos)
        else:
            sub(M.VehicleLocalPosition, self.names["local_position"], self._cb_pos, self.qos)
            sub(M.VehicleAttitude, self.names["attitude"], self._cb_att, self.qos)
            sub(M.VehicleAngularVelocity, self.names["angular_velocity"], self._cb_rate, self.qos)
        sub(M.VehicleTorqueSetpoint, self.names["torque_sp_out"], self._cb_torque_out, self.qos)

    # ---- topic 이름
    def _resolve_all(self):
        wanted = {**TOPICS_OUT, **TOPICS_IN}
        timeout = float(self.cfg.get("topics", {}).get("resolve_timeout_s", 5.0))
        t0 = time.monotonic()
        snap = []
        while True:
            snap = list(self.node.get_topic_names_and_types())
            if any(n.startswith("/fmu/out/vehicle_status") for n, _ in snap) or time.monotonic() - t0 >= timeout:
                break
            time.sleep(0.25)
        names = resolve_names(snap, wanted)
        for k, n in names.items():
            if n in FORBIDDEN_TOPICS:
                raise RuntimeError(f"refusing to use forbidden topic {n}")
        if not any(n.startswith("/fmu/out/vehicle_status") for n, _ in snap):
            self.log.warning(f"PX4 topics not found within {timeout:.0f} s; using base names")
        return names

    COMMAND_KEYS = ("ocm", "traj", "att_sp", "thrust", "torque", "motors", "cmd")

    def foreign_publishers(self) -> list:
        """자체 command topic 가운데 다른 publisher 가 있는 것의 [(topic, count)] (count 는 자기 포함)."""
        out = []
        for key in self.COMMAND_KEYS:
            if key not in self.pub:
                continue
            n = int(self.node.count_publishers(self.names[key]))
            if n > 1:
                out.append((self.names[key], n))
        return out

    def check_foreign_publishers(self):
        """다른 node 가 이미 PX4 command topic 에 publish 하고 있으면 치명 오류(RuntimeError). 그 node 가 기체를 쥐고 있거나
        명령이 서로 다툰다 (예: 같은 ROS domain 의 다른 RL 제어기, 실기의 다른 policy node). 참고 node 는 log 만 남기지만
        여기서는 실행을 거부한다."""
        bad = self.foreign_publishers()
        if bad:
            raise RuntimeError("another node publishes PX4 commands: "
                               + ", ".join(f"{t} ({n} publishers)" for t, n in bad)
                               + ". Refusing to run: stop it, or use a different ROS_DOMAIN_ID.")

    # ---- 수신 (odometry, user intention, reset counter 포함)
    def _sample(self, k, m, wall=None):
        ts = int(m.timestamp_sample)
        st = self.st
        wall = self.wall() if wall is None else wall
        new = ts != st.ts[k]
        if new:
            st.cnt[k] += 1
            st.tc[k] = self.clocks[k].update(ts, wall)
            st.jumps[k] = self.clocks[k].jumps
        st.ts[k] = ts
        st.lag[k] = int(m.timestamp) - ts
        st.rx[k] = wall
        return new

    def _ok(self):
        self.st.ok = self._have["status"] and self._have["pos"]

    def _cb_status(self, m):
        self.st.nav_state = int(m.nav_state)
        self.st.nav_state_user_intention = int(getattr(m, "nav_state_user_intention", m.nav_state))
        self.st.armed = int(m.arming_state) == ARMING_ARMED
        self.st.failsafe = bool(getattr(m, "failsafe", False))
        self._have["status"] = True
        self._ok()

    def _pos_common(self, m):
        st = self.st
        st.xy_valid, st.z_valid = bool(m.xy_valid), bool(m.z_valid)
        st.heading = float(getattr(m, "heading", 0.0))
        st.ref_alt = float(getattr(m, "ref_alt", 0.0))
        st.ref_lat = float(getattr(m, "ref_lat", float("nan")))
        st.ref_lon = float(getattr(m, "ref_lon", float("nan")))
        st.xy_global = bool(getattr(m, "xy_global", False))
        st.z_global = bool(getattr(m, "z_global", False))
        st.xy_reset_counter = int(getattr(m, "xy_reset_counter", 0))
        st.z_reset_counter = int(getattr(m, "z_reset_counter", 0))
        st.delta_xy = np.array(getattr(m, "delta_xy", [0.0, 0.0]), dtype=float)
        st.delta_z = float(getattr(m, "delta_z", 0.0))

    def _cb_pos(self, m):
        st = self.st
        st.p = np.array([m.x, m.y, m.z], dtype=float)
        st.v = np.array([m.vx, m.vy, m.vz], dtype=float)
        self._pos_common(m)
        st.t_rx = self.wall()
        st.t_pos_us = int(m.timestamp_sample)
        self._sample("pos", m, st.t_rx)
        st.t_pos_c_us = st.tc["pos"]
        self._have["pos"] = True
        self._ok()

    def _cb_pos_meta(self, m):
        self._pos_common(m)

    def _cb_att(self, m):
        q = np.array([float(c) for c in m.q])
        wall = self.wall()
        new = self._sample("att", m, wall)
        self.st.q = q
        self.st.Th = quat_to_euler(q)
        self.st.t_att_us = int(m.timestamp_sample)
        self.st.t_att_c_us = self.st.tc["att"]
        self.st.t_att_rx = wall
        self._have["att"] = True
        if new and self.on_attitude is not None:
            self.on_attitude(self.st)

    def _cb_rate(self, m):
        self.st.omega = np.array([float(m.xyz[0]), float(m.xyz[1]), float(m.xyz[2])])
        self._sample("rate", m)

    def _cb_odom(self, m):
        """VehicleOdometry (PX4 msg/VehicleOdometry.msg). pose_frame, velocity_frame 은 NED 를 기대한다."""
        st = self.st
        st.p = np.array([float(c) for c in m.position])
        vel = np.array([float(c) for c in m.velocity])
        if int(getattr(m, "velocity_frame", 1)) == 3:          # VELOCITY_FRAME_BODY_FRD -> NED
            vel = quat_to_R(np.array([float(c) for c in m.q])) @ vel
        st.v = vel
        st.q = np.array([float(c) for c in m.q])
        st.Th = quat_to_euler(st.q)
        st.omega = np.array([float(c) for c in m.angular_velocity])
        st.t_rx = self.wall()
        st.t_pos_us = int(m.timestamp_sample)
        st.t_att_us = int(m.timestamp_sample)
        st.t_att_rx = st.t_rx
        new = self._sample("att", m, st.t_rx)
        self._sample("pos", m, st.t_rx)
        st.t_att_c_us, st.t_pos_c_us = st.tc["att"], st.tc["pos"]
        self._have["pos"] = self._have["att"] = True
        self._ok()
        if new and self.on_attitude is not None:
            self.on_attitude(st)

    def _cb_torque_out(self, m):
        self.torque_sp_hist.append((int(m.timestamp_sample), np.array([float(c) for c in m.xyz])))
        if len(self.torque_sp_hist) > 400:
            del self.torque_sp_hist[:100]

    def torque_sp_mean(self, window_s: float, t_now_us: int):
        xs = [x for (t, x) in self.torque_sp_hist if t_now_us - t <= window_s * 1e6]
        return np.mean(xs, axis=0) if xs else None

    def read(self) -> VehicleState:
        return self.st

    # ---- 송신
    def send_mode(self, kind: str):
        self.pub["ocm"].publish(fill_ocm(self.msgs.OffboardControlMode(), kind, self._now_us()))

    def send_pos(self, p, v=None, a=None, yaw=0.0):
        self.pub["traj"].publish(fill_traj_pos(self.msgs.TrajectorySetpoint(), p, v, a, yaw, self._now_us()))

    def send_acc(self, a, yaw=0.0):
        self.pub["traj"].publish(fill_traj_acc(self.msgs.TrajectorySetpoint(), a, yaw, self._now_us()))

    def send_att(self, theta_d, thr):
        self.pub["att_sp"].publish(fill_att_sp(self.msgs.VehicleAttitudeSetpoint(), theta_d, thr, self._now_us()))

    def send_tq(self, tau_n, thr_n, ts_sample_us: int):
        """thrust 를 먼저, 그다음 torque 를 보낸다 (PX4 allocator 는 thrust 를 잡아 두고 torque 가 올 때 돈다, ControlAllocator.cpp)."""
        now = self._now_us()
        self.pub["thrust"].publish(fill_thrust(self.msgs.VehicleThrustSetpoint(), thr_n, ts_sample_us, now))
        self.pub["torque"].publish(fill_torque(self.msgs.VehicleTorqueSetpoint(), tau_n, ts_sample_us, now))

    def send_motors(self, u4, ts_sample_us: int):
        self.pub["motors"].publish(fill_motors(self.msgs.ActuatorMotors(), u4, ts_sample_us, self._now_us()))

    def send_cmd(self, command, p1=0.0, p2=0.0, p3=0.0, p4=0.0, p5=NAN, p6=NAN, p7=NAN):
        if self.field or "cmd" not in self.pub:
            raise PermissionError("vehicle_command is forbidden in field mode (the human pilot arms/takes off)")
        self.pub["cmd"].publish(fill_cmd(self.msgs.VehicleCommand(), command, p1, p2, p3, p4, p5, p6, p7,
                                         self._now_us()))

    def cmd_arm(self):
        self.send_cmd(VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)

    def cmd_offboard(self):
        self.send_cmd(VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)

    def cmd_takeoff(self, alt_amsl):
        self.send_cmd(VEHICLE_CMD_NAV_TAKEOFF, p7=alt_amsl)

    def cmd_land(self):
        self.send_cmd(VEHICLE_CMD_NAV_LAND)

    # ---- 조종기의 attack 스위치 (attack.trigger rc, attack/rc_gate.py)
    def subscribe_rc_switch(self, rc_cfg: dict, on_change=None) -> str:
        """/fmu/out/manual_control_setpoint 를 듣는다. 그 뒤 self.rc_switch.state() 는 True/False/None 이다.
        펌웨어가 그 topic 을 내보내야 한다 (config/px4_firmware/dds_topics_lqr_field.yaml). 쓴 topic 이름을 돌려준다."""
        from attack.rc_gate import RcSwitch
        self.rc_switch = RcSwitch(rc_cfg.get("channel", "aux1"), rc_cfg.get("threshold", 0.9),
                                  rc_cfg.get("timeout_s", 0.5), on_change=on_change)
        snap = list(self.node.get_topic_names_and_types())
        ns = getattr(self, "ns", "")                      # PX4LinkNS 일 때 namespace (SITL instance k > 0 은 /px4_k)
        name = resolve_names(snap, {"manual": (ns + TOPIC_MANUAL[0], TOPIC_MANUAL[1])})["manual"]
        self.node.create_subscription(self.msgs.ManualControlSetpoint, name, self.rc_switch.update, self.qos)
        return name


def fake_msgs():
    """px4_msgs class 를 대신하는 SimpleNamespace (시험 전용)."""
    mk = lambda: type("Msg", (), {})        # noqa: E731
    return SimpleNamespace(**{n: mk() for n in (
        "OffboardControlMode", "TrajectorySetpoint", "VehicleCommand", "VehicleAttitudeSetpoint",
        "VehicleThrustSetpoint", "VehicleTorqueSetpoint", "ActuatorMotors", "VehicleStatus", "VehicleLocalPosition",
        "VehicleAttitude", "VehicleAngularVelocity", "VehicleOdometry", "ManualControlSetpoint")})
