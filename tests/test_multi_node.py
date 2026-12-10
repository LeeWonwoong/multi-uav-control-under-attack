"""SITL containment node (ros2_pegasus_isaac/multi_node.py) 를 ROS 없이 확인한다. Board 하나에 NodeCore 4 개를 붙이고
가짜 link 로 numpy plant 4 대를 날린다 (wiring A). node 형태에만 있는 부분을 본다: PX4 마다의 local frame
(world = local + spawn), 기체마다의 pilot surrogate, 모든 기체가 추적을 시작할 때 출발하는 공통 mission clock,
다른 기체의 측정 상태로 만드는 containment reference, log 구성."""
import json
import os

import numpy as np
import pytest

from common.frames import euler_to_quat
from common.params import load_profile, plant_vehicle_params
from common.types import NAV_LAND, NAV_LOITER, NAV_OFFBOARD, NAV_TAKEOFF
from plant.quad import ActuatorInput, QuadPlant

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROFILE = os.path.join(ROOT, "config", "profiles", "sitl_multi_local45.yaml")

try:
    from controllers.containment import ContainmentReference
    ContainmentReference(np.array([[0.0]]), np.array([[1.0]]))
    STUB = False
except NotImplementedError:
    STUB = True
pytestmark = pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")


class FakePx4:
    """기체 하나의 PX4 대역: 자기 local frame, 작은 commander (arm / takeoff / loiter / offboard / land),
    node 가 보내는 setpoint 에 대한 PX4 제어기를 numpy plant 로 흉내 낸다."""

    def __init__(self, plant, spawn, t_boot):
        self.plant, self.spawn, self.t_boot = plant, np.asarray(spawn, float), float(t_boot)
        self.armed, self.nav = False, NAV_LOITER
        self.cmd = ActuatorInput(kind="pos", p_sp=self.spawn.copy(), yaw_sp=0.0)
        self.takeoff_z = None
        self.kinds, self.st, self.last_mode = [], None, None
        self.offboard_sp = None

    # ---- node 가 호출하는 것
    def read(self):
        return self.st

    def send_mode(self, kind):
        self.last_mode = kind

    def _take(self, cmd):
        self.offboard_sp = cmd
        if self.nav == NAV_OFFBOARD:
            self.cmd = cmd

    def send_pos(self, p, v=None, a=None, yaw=0.0):
        self._take(ActuatorInput(kind="pos", p_sp=np.asarray(p, float) + self.spawn, v_sp=None if v is None else np.asarray(v),
                                 a_ff=None if a is None else np.asarray(a), yaw_sp=yaw))
        self.kinds.append("pos")

    def send_acc(self, a, yaw=0.0):
        self._take(ActuatorInput(kind="acc", acc_sp=np.asarray(a, float), yaw_sp=yaw))
        self.kinds.append("acc")

    def send_att(self, th, thr):
        self._take(ActuatorInput(kind="att", q_d=euler_to_quat(th), thr_att=thr))

    def send_tq(self, tau_n, thr_n, ts):
        self._take(ActuatorInput(kind="tq", tau_n=np.asarray(tau_n, float), thr_n=thr_n))

    def send_motors(self, u, ts):
        self._take(ActuatorInput(kind="mot", u_motor=np.asarray(u, float)))

    def torque_sp_mean(self, *a):
        return None

    def cmd_arm(self):
        self.armed = True

    def cmd_takeoff(self, alt_amsl):
        if self.armed:
            self.nav = NAV_TAKEOFF
            self.takeoff_z = -(alt_amsl - 10.0)                     # ref_alt 10 m (아래)
            self.cmd = ActuatorInput(kind="pos", p_sp=self.spawn + np.array([0.0, 0.0, self.takeoff_z]), yaw_sp=0.0)

    def cmd_offboard(self):
        if self.armed and self.last_mode is not None:               # PX4 는 OCM stream 이 먼저 있어야 하고 setpoint 는 그 뒤
            self.nav = NAV_OFFBOARD
            if self.offboard_sp is not None:
                self.cmd = self.offboard_sp

    def cmd_land(self):
        self.nav = NAV_LAND
        p = self.plant.truth()["p"]
        self.cmd = ActuatorInput(kind="pos", p_sp=np.array([p[0], p[1], self.spawn[2]]), yaw_sp=0.0)

    # ---- "기체"
    def sample(self, t, k_us):
        st = self.plant.measure(t)
        st.p = np.asarray(st.p, float) - self.spawn                 # PX4 자기 local frame
        st.t_att_us = int(k_us + self.t_boot * 1e6)                 # PX4 마다 boot time 이 다르다
        st.nav_state = st.nav_state_user_intention = self.nav
        st.armed = self.armed
        st.ref_alt = 10.0
        if self.nav == NAV_TAKEOFF and abs(st.p[2] - self.takeoff_z) < 0.2:
            self.nav = NAV_LOITER
        if self.nav == NAV_LAND and st.p[2] > -0.15:
            self.armed = False
        self.st = st
        return st


def fly(tmp_path, controller, sets=(), t_end=70.0, pilot=True):
    from ros2_pegasus_isaac.multi_node import MultiCore
    cfg = load_profile(PROFILE, ["trajectory.circle.turns=0.4", "sim.duration=10.0", "sim.settle_s=6.0", *sets])
    cfg["controller"] = controller
    start = np.asarray(cfg["multi"]["start_p"], float)
    N = len(start)
    spawn = np.array([[p[0], p[1], 0.0] for p in start])
    plants, fakes = [], []
    for i in range(N):
        pl = QuadPlant(plant_vehicle_params(cfg), cfg["sim"], i)
        pl.reset(spawn[i] + np.array([0.0, 0.0, -0.05]) if pilot else start[i], 0.0)
        plants.append(pl)
        fakes.append(FakePx4(pl, spawn[i], t_boot=3.0 + 0.37 * i))
    if not pilot:
        for i, f in enumerate(fakes):
            f.armed = True
            f.cmd = ActuatorInput(kind="pos", p_sp=start[i].copy(), yaw_sp=0.0)
    t_now = [0.0]
    mc = MultiCore(cfg, fakes, str(tmp_path), say=lambda *a: None, now_fn=lambda: t_now[0], pilot=pilot)
    k = 0
    while k * 0.001 < t_end and not mc.all_done():
        t = k * 0.001
        t_now[0] = t
        if k % 10 == 0:
            for i, f in enumerate(fakes):
                st = f.sample(t, k * 1000)
                if not pilot and t >= 0.5 and f.nav != NAV_OFFBOARD and not mc.board.done():
                    f.cmd_offboard()
                mc.on_attitude(i, st)
            if mc.watchdog():
                break
            if not pilot and mc.board.done():
                break
        for f, pl in zip(fakes, plants):
            pl.step(0.001, f.cmd)
        k += 1
    met = mc.finish()
    return mc, met, plants, fakes, cfg


def test_board_frames_and_clock():
    from ros2_pegasus_isaac.multi_node import Board, ContainmentTraj
    cfg = load_profile(PROFILE)
    b = Board(cfg)
    assert b.N == 4 and b.spawn.shape == (4, 3) and np.allclose(b.spawn[:, 2], 0.0)
    assert np.allclose(b.spawn[:, :2], np.asarray(cfg["multi"]["start_p"], float)[:, :2])
    tr = ContainmentTraj(1, b)
    tr.start(np.array([0.0, 0.0, -6.0]), 0.2)
    r = tr.ref(0.0)                                                  # mission 전: 자기 시작점 유지
    assert np.allclose(r.p, [0.0, 0.0, -6.0]) and np.allclose(r.v, 0.0) and r.yaw == 0.2 and not b.started

    class S:
        p = np.zeros(3); v = np.zeros(3); t_att_us = 5_000_000
    for i in range(4):
        b.update(i, S, True)
    assert b.started and b.mission_t() == 0.0
    S.t_att_us = 6_500_000
    b.update(0, S, True)
    assert b.mission_t() == pytest.approx(1.5)
    w = b.ref_world(1)
    assert np.allclose(tr.ref(0.0).p, w.p - b.spawn[1])              # local = world - spawn


@pytest.mark.parametrize("controller", ["hinf", "smc"])
def test_containment_in_node_form(tmp_path, controller):
    try:
        mc, met, plants, fakes, cfg = fly(tmp_path, controller, pilot=False)
    except (ImportError, NotImplementedError) as e:
        pytest.skip(f"position controller {controller!r} not implemented: {e}")
    b = mc.board
    assert b.started and not b.aborted and not met["diverged"], met
    z = np.load(os.path.join(str(tmp_path), "multi.npz"))
    assert z["p"].shape[1:] == (4, 3) and z["t"][-1] > 9.5
    truth = np.array([pl.truth()["p"] for pl in plants])
    assert np.allclose(z["p"][-1], truth, atol=0.05)                 # log 의 world 위치 = plant 위치
    eps = np.linalg.norm(z["p"] - z["r"], axis=2)
    assert eps[z["t"] > 8.5].max() < 0.25, eps[z["t"] > 8.5].max()   # 그때는 모든 기체가 reference 위에 있다
    assert all("acc" in f.kinds for f in fakes)
    assert os.path.exists(os.path.join(str(tmp_path), "uav4", "flight.csv"))
    assert json.load(open(os.path.join(str(tmp_path), "metrics.json")))["mode"] == "sitl"


def test_pilot_surrogates_start_the_mission_together_and_land(tmp_path):
    mc, met, plants, fakes, cfg = fly(tmp_path, "hinf", sets=["attack.enabled=true", "attack.profile=sine",
                                                                 "attack.window.t0=4.0", "attack.window.t1=9.0",
                                                                 "multi.attack_phase_deg=[0,75,150,225]"])
    b = mc.board
    assert b.started and not b.aborted, mc.status_line()
    assert mc.all_done() and not any(c.fsm.failed for c in mc.cores), [c.fsm.reason for c in mc.cores]
    assert all(f.nav == NAV_LAND for f in fakes)                     # hold 뒤 모든 surrogate 가 LAND 를 보냈다
    z = np.load(os.path.join(str(tmp_path), "multi.npz"))
    start = np.asarray(cfg["multi"]["start_p"], float)
    assert np.allclose(z["p"][0], start, atol=0.6)                   # mission t = 0: 모든 기체가 시작점에
    assert z["on"][(z["t"] > 5.0) & (z["t"] < 8.0)].all() and not z["on"][z["t"] < 3.5].any()
    w = z["w"][(z["t"] > 5.0) & (z["t"] < 8.0)]
    assert np.abs(w[:, 0] - w[:, 2]).max() > 0.3                     # 기체마다 위상이 다르다


def test_namespaced_link_topics_and_command_target():
    import copy
    from types import SimpleNamespace

    from ros2_pegasus_isaac import px4_io
    from ros2_pegasus_isaac.multi_node import PX4LinkNS

    class Pub:
        def __init__(self, rec, name):
            self.rec, self.name = rec, name

        def publish(self, m):
            self.rec.append((self.name, m))

    class FakeNode:
        def __init__(self, topics):
            self.rec, self.subs, self.pubs, self.topics = [], {}, {}, list(topics)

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

    ncfg = copy.deepcopy(load_profile(PROFILE)["node"])
    ncfg["topics"]["resolve_timeout_s"] = 0.0
    topics = [("/fmu/out/vehicle_status_v1", ["x"]), ("/px4_2/fmu/out/vehicle_status_v1", ["x"]),
              ("/px4_2/fmu/out/vehicle_local_position_v1", ["x"]), ("/px4_2/fmu/in/vehicle_command", ["x"])]
    node = FakeNode(topics)
    l0 = PX4LinkNS(node, ncfg, "", 1, msgs=px4_io.fake_msgs(), qos=object(), now_us=lambda: 42)
    l2 = PX4LinkNS(node, ncfg, "/px4_2", 3, msgs=px4_io.fake_msgs(), qos=object(), now_us=lambda: 42)
    assert l0.names["status"] == "/fmu/out/vehicle_status_v1" and l0.names["attitude"] == "/fmu/out/vehicle_attitude"
    assert l2.names["status"] == "/px4_2/fmu/out/vehicle_status_v1"
    assert l2.names["local_position"] == "/px4_2/fmu/out/vehicle_local_position_v1"
    assert l2.names["traj"] == "/px4_2/fmu/in/trajectory_setpoint" and l2.names["ocm"] == "/px4_2/fmu/in/offboard_control_mode"
    assert "/px4_2/fmu/out/vehicle_attitude" in node.subs and "/fmu/out/vehicle_attitude" in node.subs
    l2.cmd_arm()
    name, m = node.rec[-1]
    assert name == "/px4_2/fmu/in/vehicle_command" and m.target_system == 3 and m.command == 400 and m.param1 == 1.0
    l0.cmd_arm()
    assert node.rec[-1][0] == "/fmu/in/vehicle_command" and node.rec[-1][1].target_system == 1


def test_mission_clock_survives_px4_time_sync_resets():
    """PX4 time synchroniser 가 reset 되면 한 기체의 stamp 가 튄다 (낡은 sample 하나, 그 뒤 약 0.2 s 뒤로).
    mission clock 이 t = 0 으로 돌아가거나 뒤로 가지 않고 정상 step 으로 계속 가는지 확인한다."""
    from types import SimpleNamespace as NS
    from ros2_pegasus_isaac.multi_node import Board
    try:
        b = Board(load_profile(PROFILE, []))
    except NotImplementedError:
        pytest.skip("controllers/containment.py is a stub")
    stamps, raw = [], 5_000_000
    for k in range(600):
        raw += 10_000
        if k == 300:
            stamps.append(1_000)                         # 낡은 sample
            raw -= 200_000                               # 그 뒤 기준이 0.2 s 뒤로 간다
            continue
        stamps.append(raw)
    ts = []
    for k, us in enumerate(stamps):
        st = NS(p=np.zeros(3), v=np.zeros(3), t_att_us=us)
        for i in range(b.N):
            b.update(i, st if i == 0 else NS(p=np.zeros(3), v=np.zeros(3), t_att_us=None), tracking=True)
        ts.append(b.mission_t())
    d = np.diff(ts)
    assert b.clock_jumps == 2 and np.all(d > 0.0) and abs(float(d.max()) - 0.01) < 1e-6
    assert abs(ts[-1] - 0.01 * (len(stamps) - 1)) < 1e-6
