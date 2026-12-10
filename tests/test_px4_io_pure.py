"""px4_io fill helper, 이름 해석, 가짜 rclpy node 위의 PX4Link, numpy plant 로 돌리는 NodeCore 를 확인한다
(이 파일 어디에서도 ROS 를 import 하거나 띄우지 않는다)."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from common.frames import euler_to_quat
from common.params import load_profile, plant_vehicle_params
from common.types import NAV_OFFBOARD
from plant.quad import ActuatorInput, QuadPlant
from ros2_pegasus_isaac import px4_io
from ros2_pegasus_isaac.node_core import NodeCore
from tests.conftest import profile

M = SimpleNamespace


def test_fill_ocm_exclusive():
    for kind, flag in px4_io.KIND_TO_FLAG.items():
        m = px4_io.fill_ocm(M(), kind, 123)
        assert m.timestamp == 123
        assert [getattr(m, f) for f in px4_io.OCM_FLAGS].count(True) == 1 and getattr(m, flag)
    with pytest.raises(ValueError):
        px4_io.fill_ocm(M(), "rates", 0)


def test_fill_traj():
    m = px4_io.fill_traj_acc(M(), [0.1, -0.2, 0.3], 0.5, 7)
    assert all(math.isnan(x) for x in m.position + m.velocity + m.jerk) and math.isnan(m.yawspeed)
    assert m.acceleration == [0.1, -0.2, 0.3] and m.yaw == 0.5
    m = px4_io.fill_traj_pos(M(), [1, 2, -3], None, None, 0.1, 7)
    assert m.position == [1.0, 2.0, -3.0] and all(math.isnan(x) for x in m.velocity + m.acceleration)
    m = px4_io.fill_traj_pos(M(), [1, 2, -3], [0.1, 0, 0], [0, 0.2, 0], 0.1, 7)
    assert m.velocity == [0.1, 0.0, 0.0] and m.acceleration == [0.0, 0.2, 0.0]


def test_fill_att_thrust_torque_motors_cmd():
    m = px4_io.fill_att_sp(M(), [0.1, -0.2, 0.3], 0.4, 1)
    assert np.allclose(m.q_d, euler_to_quat([0.1, -0.2, 0.3])) and m.thrust_body == [0.0, 0.0, -0.4]
    m = px4_io.fill_thrust(M(), 0.35, 1000, 1500)
    assert m.xyz == [0.0, 0.0, -0.35] and m.timestamp_sample == 1000 and m.timestamp == 1500
    m = px4_io.fill_torque(M(), [0.01, -0.02, 0.003], 1000, 1500)
    assert m.xyz == [0.01, -0.02, 0.003] and m.timestamp_sample == 1000
    m = px4_io.fill_motors(M(), [0.3, 0.4, 1.2, -0.1], 1, 2)
    assert len(m.control) == 12 and m.control[:4] == [0.3, 0.4, 1.0, 0.0] and all(math.isnan(x) for x in m.control[4:])
    assert m.reversible_flags == 0
    m = px4_io.fill_cmd(M(), 400, 1.0, now_us=5)
    assert m.command == 400 and m.param1 == 1.0 and math.isnan(m.param7) and m.from_external


def test_resolve_names():
    snap = [("/fmu/out/vehicle_status_v1", ["px4_msgs/msg/VehicleStatus"]),
            ("/fmu/out/vehicle_attitude", ["px4_msgs/msg/VehicleAttitude"]),
            ("/fmu/in/trajectory_setpoint", ["px4_msgs/msg/TrajectorySetpoint"])]
    n = px4_io.resolve_names(snap, {**px4_io.TOPICS_OUT, **px4_io.TOPICS_IN})
    assert n["status"] == "/fmu/out/vehicle_status_v1"
    assert n["attitude"] == "/fmu/out/vehicle_attitude"
    assert n["torque"] == "/fmu/in/vehicle_torque_setpoint"
    assert "/fmu/in/actuator_attack" not in n.values()


class Pub:
    def __init__(self, rec, name):
        self.rec, self.name = rec, name

    def publish(self, m):
        self.rec.append((self.name, m))


class FakeNode:
    def __init__(self, topics=()):
        self.rec, self.subs, self.pubs = [], {}, {}
        self.topics = list(topics)

    def get_logger(self):
        return SimpleNamespace(info=lambda *a: None, warning=lambda *a: None, error=lambda *a: None)

    def create_publisher(self, typ, name, qos):
        self.pubs[name] = Pub(self.rec, name)
        return self.pubs[name]

    def create_subscription(self, typ, name, cb, qos):
        self.subs[name] = cb

    def get_topic_names_and_types(self):
        return self.topics

    def count_publishers(self, name):
        return 1


NODE_CFG = load_profile(profile("sitl_C"))["node"]
NODE_CFG_FAST = copy.deepcopy(NODE_CFG)
NODE_CFG_FAST["topics"]["resolve_timeout_s"] = 0.0


def make_link(field=False, topics=(("/fmu/out/vehicle_status_v1", ["x"]),)):
    node = FakeNode(topics)
    link = px4_io.PX4Link(node, NODE_CFG_FAST, msgs=px4_io.fake_msgs(), qos=object(), field_mode=field,
                          now_us=lambda: 42)
    return node, link


def test_link_send_tq_thrust_first():
    node, link = make_link()
    link.send_tq([0.01, 0.02, 0.0], 0.33, 777)
    names = [n for n, _ in node.rec]
    assert names == ["/fmu/in/vehicle_thrust_setpoint", "/fmu/in/vehicle_torque_setpoint"]
    assert node.rec[0][1].xyz == [0.0, 0.0, -0.33] and node.rec[1][1].timestamp_sample == 777
    assert "/fmu/out/vehicle_status_v1" in node.subs
    assert all("actuator_attack" not in n for n in node.pubs)


def test_link_field_mode_refuses_vehicle_command():
    node, link = make_link(field=True)
    assert "/fmu/in/vehicle_command" not in node.pubs
    with pytest.raises(PermissionError):
        link.cmd_arm()
    node2, link2 = make_link(field=False)
    link2.cmd_arm()
    assert node2.rec[-1][0] == "/fmu/in/vehicle_command" and node2.rec[-1][1].command == 400


def test_foreign_command_publisher_is_fatal():
    """PX4 command topic 에 다른 node (예: 다른 실험의 controller) 가 있으면 log 만 남기지 않고 거부하는지 확인한다."""
    node, link = make_link()
    assert link.foreign_publishers() == []
    link.check_foreign_publishers()
    node.count_publishers = lambda name: 2 if name == "/fmu/in/trajectory_setpoint" else 1
    assert link.foreign_publishers() == [("/fmu/in/trajectory_setpoint", 2)]
    with pytest.raises(RuntimeError, match="trajectory_setpoint"):
        link.check_foreign_publishers()
    node.count_publishers = lambda name: 2 if name == "/fmu/in/vehicle_command" else 1
    with pytest.raises(RuntimeError, match="vehicle_command"):
        link.check_foreign_publishers()
    nodef, linkf = make_link(field=True)                      # field: 자체 vehicle_command publisher 가 없다
    nodef.count_publishers = lambda name: 2 if name == "/fmu/in/vehicle_command" else 1
    assert linkf.foreign_publishers() == []


def test_link_callbacks_build_state_and_trigger_on_new_sample():
    node, link = make_link()
    fired = []
    link.on_attitude = lambda s: fired.append(s.t_att_us)
    node.subs["/fmu/out/vehicle_status_v1"](M(nav_state=14, nav_state_user_intention=14, arming_state=2, failsafe=False))
    node.subs["/fmu/out/vehicle_local_position"](M(x=1.0, y=2.0, z=-3.0, vx=0.1, vy=0, vz=0, xy_valid=True,
                                                   z_valid=True, heading=0.5, ref_alt=10.0, xy_reset_counter=0,
                                                   z_reset_counter=0, delta_xy=[0, 0], delta_z=0.0,
                                                   timestamp=1100, timestamp_sample=1000))
    q = euler_to_quat([0.1, 0.0, 0.5])
    att = M(q=list(q), timestamp=2100, timestamp_sample=2000)
    node.subs["/fmu/out/vehicle_attitude"](att)
    node.subs["/fmu/out/vehicle_attitude"](att)                      # 같은 sample -> 두 번째 tick 없음
    node.subs["/fmu/out/vehicle_angular_velocity"](M(xyz=[0.1, 0.2, 0.3], timestamp=2100, timestamp_sample=2000))
    s = link.read()
    assert s.ok and s.armed and s.nav_state == NAV_OFFBOARD and np.allclose(s.p, [1, 2, -3])
    assert np.allclose(s.Th, [0.1, 0.0, 0.5]) and np.allclose(s.omega, [0.1, 0.2, 0.3])
    assert fired == [2000]


# ------------------------------------------------------------- numpy plant 위의 NodeCore 폐루프
class SimLink:
    """PX4Link 대신 쓴다. node 가 publish 한 것을 기록하고 plant 명령으로 바꾼다."""

    def __init__(self):
        self.cmd = None
        self.kinds = []
        self.st = None
        self.last_mode = None

    def read(self):
        return self.st

    def send_mode(self, kind):
        self.last_mode = kind

    def send_pos(self, p, v=None, a=None, yaw=0.0):
        self.cmd = ActuatorInput(kind="pos", p_sp=np.asarray(p, float), v_sp=None if v is None else np.asarray(v),
                                 a_ff=None if a is None else np.asarray(a), yaw_sp=yaw)
        self.kinds.append("pos")

    def send_acc(self, a, yaw=0.0):
        self.cmd = ActuatorInput(kind="acc", acc_sp=np.asarray(a, float), yaw_sp=yaw)
        self.kinds.append("acc")

    def send_att(self, th, thr):
        self.cmd = ActuatorInput(kind="att", q_d=euler_to_quat(th), thr_att=thr)
        self.kinds.append("att")

    def send_tq(self, tau_n, thr_n, ts):
        self.cmd = ActuatorInput(kind="tq", tau_n=np.asarray(tau_n, float), thr_n=thr_n)
        self.kinds.append("tq")

    def send_motors(self, u, ts):
        self.cmd = ActuatorInput(kind="mot", u_motor=np.asarray(u, float))
        self.kinds.append("mot")

    def torque_sp_mean(self, *a):
        return None


@pytest.mark.parametrize("pos_hz", [50, 100])
def test_node_core_ladder_on_numpy_plant(tmp_path, pos_hz):
    cfg = load_profile(profile("sitl_C"), [f"position.rate_hz={pos_hz}", "node.pilot_surrogate.enable=false",
                                           "trajectory.pattern=hover", "trajectory.hover.duration=6.0"])
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    link = SimLink()
    t_now = [0.0]
    core = NodeCore(cfg, "sitl", link, str(tmp_path), say=lambda *a: None, now_fn=lambda: t_now[0])
    link.cmd = ActuatorInput(kind="pos", p_sp=np.array([0, 0, -5.0]), yaw_sp=0.0)
    pos_steps = {}
    for k in range(int(11.0 * 1000)):
        t = k * 0.001
        t_now[0] = t
        if k % 10 == 0:
            st = plant.measure(t)
            st.t_att_us = k * 1000
            st.nav_state = st.nav_state_user_intention = (2 if t < 0.5 else NAV_OFFBOARD)
            link.st = st
            core.on_attitude(st)
            if core.last_out is not None and core.fsm.tracking and 3.0 <= core.fsm.t_traj < 4.0:
                pos_steps[k] = core.last_out.pos_step
        plant.step(0.001, link.cmd)
    s = core.summary()
    core.close()
    assert not s["safety_trip"] and not s["failed"] and s["handover"], s
    assert core.fsm.phase.name == "HOLD"
    assert "tq" in link.kinds and "att" in link.kinds and "pos" in link.kinds
    n_pos = sum(pos_steps.values())
    assert n_pos == pytest.approx(pos_hz, abs=1)                            # 1 초 동안의 position step 수
    assert np.linalg.norm(plant.p - np.array([0, 0, -5.0])) < 0.05
    # field mode 는 gate flag 없이 surrogate 와 C 를 거부한다
    with pytest.raises(PermissionError):
        NodeCore(load_profile(profile("field_A"), ["node.pilot_surrogate.enable=true"]), "field", link, str(tmp_path))
    with pytest.raises(PermissionError):
        NodeCore(load_profile(profile("field_C")), "field", link, str(tmp_path))


def test_node_core_refuses_handover_without_rate_samples(tmp_path):
    cfg = load_profile(profile("sitl_C"), ["node.pilot_surrogate.enable=false", "node.procedure.align_time=0.05",
                                           "node.procedure.tq_start_time=0.05", "trajectory.pattern=hover",
                                           "node.safety.rate_check.enable=false"])
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    link = SimLink()
    t_now = [0.0]
    core = NodeCore(cfg, "sitl", link, str(tmp_path), say=lambda *a: None, now_fn=lambda: t_now[0])
    for k in range(40):
        t_now[0] = k * 0.01
        st = plant.measure(k * 0.01)
        st.t_att_us = k * 10000
        st.nav_state = st.nav_state_user_intention = (2 if k < 3 else NAV_OFFBOARD)
        st.cnt = {"pos": k, "att": k, "rate": 0}            # source 는 나뉘었지만 vehicle_angular_velocity 가 없다
        link.st = st
        core.on_attitude(st)
    assert core.fsm.safety_trip and "angular_velocity" in core.fsm.reason
    assert "tq" not in link.kinds
    core.close()


def test_node_core_stream_gate(tmp_path):
    cfg = load_profile(profile("sitl_C"), ["node.pilot_surrogate.enable=false", "node.safety.rate_check.enable=false",
                                           "position.rate_hz=100"])            # 모든 tick 이 position step
    plant = QuadPlant(plant_vehicle_params(cfg), cfg["sim"])
    plant.reset([0, 0, -5], 0.0)
    link = SimLink()
    core = NodeCore(cfg, "sitl", link, str(tmp_path), say=lambda *a: None, now_fn=lambda: 0.0)
    st = plant.measure(0.0); st.t_att_us = 0; st.nav_state = st.nav_state_user_intention = 2
    link.st = st
    core.on_attitude(st)
    assert link.last_mode == "pos" and link.kinds == []                  # OCM 은 보내고 setpoint 는 안 보낸다 (gate 닫힘)
    st2 = plant.measure(0.01); st2.t_att_us = 10000; st2.nav_state = 2; st2.nav_state_user_intention = NAV_OFFBOARD
    core.on_attitude(st2)
    assert link.kinds == ["pos"]                                         # user intention OFFBOARD 가 gate 를 연다
    core.close()
