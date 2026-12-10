"""기체별 containment node (ros2_pegasus_isaac/swarm_core.py) 를 ROS 없이 확인한다. SwarmCore 4 개가 각자 numpy plant 와
자기 local frame 의 PX4 대역을 갖고, 다른 기체는 memory bus (지연 / 손실 설정 가능) 위의 state message 로만 안다.
확인 항목: message 구성, 공통 frame (spawn, GPS), 출발 barrier, 단일 process node 와 같은 containment 비행,
이웃 손실 (자리로 대체 / hold), 간격 trip, 기록 합치기."""
import math

import numpy as np
import pytest

from common.geo import ned_offset
from common.params import load_profile, plant_vehicle_params
from common.types import NAV_OFFBOARD
from plant.quad import ActuatorInput, QuadPlant
from tests.test_multi_node import PROFILE, STUB, FakePx4

pytestmark = pytest.mark.skipif(STUB, reason="controllers/containment.py is not implemented")

LAT0, LON0, ALT0 = 37.5, 127.0, 40.0          # 임의의 기준점 (어느 점이든 된다)


def latlon_of(ned):
    """작은 offset 에 대해 (LAT0, LON0) 기준 ned_offset 의 역함수 (시험 data 용)."""
    lat = LAT0 + 1.0
    for _ in range(5):                         # 평면 지구 식 위의 고정점 반복
        d = ned_offset(lat, LON0, ALT0, LAT0, LON0, ALT0)
        lat -= (d[0] - ned[0]) / 111000.0
    lon = LON0 + 1.0
    for _ in range(5):
        d = ned_offset(LAT0, lon, ALT0, LAT0, LON0, ALT0)
        lon -= (d[1] - ned[1]) / (111000.0 * math.cos(math.radians(LAT0)))
    return lat, lon


class GpsPx4(FakePx4):
    """EKF 원점 (boot 위치) 을 vehicle_local_position ref_* 처럼 WGS84 로도 알려 주는 FakePx4."""

    def sample(self, t, k_us):
        st = super().sample(t, k_us)
        st.ref_lat, st.ref_lon = latlon_of(self.spawn)
        st.ref_alt, st.xy_global, st.z_global = 10.0, True, True
        return st


def fly_swarm(tmp_path, sets=(), t_end=40.0, gps=False, drop=None, delay_s=0.0, controller="hinf", ground=None,
              cmds=(), auto_go=None, on_tick=None, profile=PROFILE):
    """ground: 모든 state message 를 듣는 GroundCore. cmds: 그것이 시각 t 에 보내는 [(t, kind)]. auto_go: auto-GO
    유지 시간 [s] (None = 끔). 명령은 다음 millisecond 에 모든 기체 node 에 닿는다."""
    from ros2_pegasus_isaac.swarm_core import SwarmCore
    cfg = load_profile(profile, ["trajectory.circle.turns=0.4", "sim.duration=10.0", "sim.settle_s=6.0", *sets])
    cfg["controller"] = controller
    start = np.asarray(cfg["multi"]["start_p"], float)
    N = len(start)
    spawn = np.array([[p[0], p[1], 0.0] for p in start])
    t_now = [0.0]
    bus = []                                                   # (deliver_at, sender, data)
    plants, fakes, cores = [], [], []
    for i in range(N):
        pl = QuadPlant(plant_vehicle_params(cfg), cfg["sim"], i)
        pl.reset(start[i], 0.0)
        plants.append(pl)
        f = (GpsPx4 if gps else FakePx4)(pl, spawn[i], t_boot=3.0 + 0.37 * i)
        f.armed = True
        f.cmd = ActuatorInput(kind="pos", p_sp=start[i].copy(), yaw_sp=0.0)
        fakes.append(f)
        pub = (lambda data, i=i: bus.append((t_now[0] + delay_s, i, data)))
        cores.append(SwarmCore(cfg, i, f, str(tmp_path / f"uav{i + 1}"), publish=pub, say=lambda *a: None,
                               now_fn=lambda: t_now[0], pilot=False))
    k = 0
    while k * 0.001 < t_end and not all(c.done() or c.board.done() for c in cores):
        t = k * 0.001
        t_now[0] = t
        keep = []
        for (at, src, data) in bus:                            # 때가 된 message 를 다른 모든 기체에 전달
            if at > t:
                keep.append((at, src, data))
                continue
            if drop is not None and drop(t, src):
                continue
            for j, c in enumerate(cores):
                if j != src:
                    c.on_peer(data, rx=t)
            if ground is not None:
                ground.on_state(data, rx=t)
        bus[:] = keep
        if ground is not None:
            texts = [ground.command(kind) for (tc, kind) in cmds if abs(tc - t) < 5e-4]
            if auto_go is not None and k % 10 == 0:
                g = ground.auto_go(auto_go, now=t)
                if g is not None:
                    texts.append(g)
            for text in texts:
                for c in cores:
                    c.on_cmd(text)
        if k % 10 == 0:
            if on_tick is not None:
                on_tick(t, cores)
            for i, f in enumerate(fakes):
                st = f.sample(t, k * 1000)
                if t >= 0.5 and f.nav != NAV_OFFBOARD and not cores[i].board.done():
                    f.cmd_offboard()
                cores[i].on_attitude(st)
            for c in cores:
                c.watchdog()
        for f, pl in zip(fakes, plants):
            pl.step(0.001, f.cmd)
        k += 1
    mets = [c.finish() for c in cores]
    return cores, mets, plants, fakes, cfg, spawn


# ------------------------------------------------------------------ 부품
def test_message_roundtrip_and_peer_table():
    from ros2_pegasus_isaac.swarm_core import FIELDS, Peers, pack, unpack
    d = pack(uav=3, seq=7, phase=2, ready=1, valid=1, started=0, mission_t=-1, px=1, py=2, pz=-5, vx=0.1, vy=0, vz=0,
             ax=0, ay=0, az=0, t_own=12.5, ref_lat=LAT0, ref_lon=LON0, ref_alt=ALT0)
    assert len(d) == len(FIELDS)
    m = unpack(d)
    assert m["uav"] == 3 and m["ready"] and not m["started"] and np.allclose(m["p"], [1, 2, -5]) and m["ref_lat"] == LAT0
    assert unpack(d[:-1]) is None and unpack([1.0] + d[1:]) is None           # 길이 틀림 / 옛 version (1)
    p = Peers(4, now_fn=lambda: 1.0)
    assert p.put(d) and not p.put(d)                                          # 중복 seq 무시
    assert not p.put(pack(uav=9, seq=1, phase=0)) and not p.put(pack(uav=2))    # 모르는 기체, NaN seq
    assert p.snapshot()[3][1] == 1.0 and p.bad == 2


def test_ned_offset_values():
    d = ned_offset(LAT0 + 1e-4, LON0, ALT0, LAT0, LON0, ALT0)
    assert d[0] == pytest.approx(11.09, abs=0.02) and abs(d[1]) < 1e-9 and d[2] == 0.0
    d = ned_offset(LAT0, LON0 + 1e-4, ALT0 + 2.0, LAT0, LON0, ALT0, use_alt=True)
    assert d[1] == pytest.approx(11.13 * math.cos(math.radians(LAT0)) / math.cos(math.radians(LAT0)) * math.cos(math.radians(LAT0)), rel=0.01)
    assert d[2] == pytest.approx(-2.0)
    n, e = latlon_of(np.array([-7.0, -6.0, 0.0]))
    assert np.allclose(ned_offset(n, e, ALT0, LAT0, LON0, ALT0)[:2], [-7.0, -6.0], atol=1e-3)


def test_config_checks():
    from ros2_pegasus_isaac.swarm_core import px4_domain, swarm_cfg
    cfg = load_profile(PROFILE)
    assert px4_domain(cfg, 0) == 11 and px4_domain(cfg, 3) == 14
    for bad in ({"frame": "mocap"}, {"lost_action": "land"}, {"stale_s": 2.0, "lost_s": 1.0}):
        c = load_profile(PROFILE)
        c["multi"]["swarm"] = bad
        with pytest.raises(ValueError):
            swarm_cfg(c)


# ------------------------------------------------------------------ 비행
def test_swarm_flight_matches_single_process_node(tmp_path):
    """같은 profile, 같은 제어기에서 기체별 node 가 multi_node.py 와 같은 대형으로 수렴하는지 확인한다."""
    from ros2_pegasus_isaac.swarm_core import merge_runs
    from tests.test_multi_node import fly
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path / "swarm")
    assert all(c.board.started for c in cores)
    t0 = [c.board.t0_us - f.t_boot * 1e6 for c, f in zip(cores, fakes)]   # 공통 시간축 위의 출발 시각
    assert max(t0) - min(t0) <= 20_000                                     # 두 tick 안 (bus 전달)
    assert all(np.allclose(c.board.offset, spawn[i]) for i, c in enumerate(cores))
    arr, met = merge_runs([str(tmp_path / "swarm" / f"uav{i + 1}") for i in range(4)], cfg)
    mc, met1, *_ = fly(tmp_path / "single", "hinf", pilot=False)
    assert not met1["diverged"]
    for k in ("eps_rms_m", "spot_rms_m"):
        if k in met and k in met1:
            assert met[k] == pytest.approx(met1[k], abs=0.02), (k, met[k], met1[k])
    final = np.array([pl.truth()["p"] for pl in plants])
    spots = cores[0].board.cref.W @ cores[0].board.leaders(cores[0].board.duration)[0]
    assert np.max(np.linalg.norm(final[:, :2] - spots[:, :2], axis=1)) < 0.6


def test_gps_frame_uses_uav1_origin(tmp_path):
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path, sets=["multi.swarm.frame=gps"], gps=True, t_end=6.0)
    for i, c in enumerate(cores):
        assert c.board.offset is not None
        assert np.allclose(c.board.offset[:2], spawn[i, :2], atol=0.01)   # UAV 1 의 EKF 원점 = start_p[0]: spawn 과 같은 frame
        assert c.board.offset[2] == 0.0                                                  # use_alt false
    assert all(c.board.started for c in cores)


def test_silent_neighbour_is_replaced_by_its_spot(tmp_path):
    """UAV 2 가 mission 3 s 째에 조용해진다 (UAV 1 이 듣는다). lost_action spot 이면 UAV 1 은 UAV 2 의 자리를 대신 쓰며 계속 날고,
    hold 면 lost_s 뒤 PX4 hold 로 trip 하는지 확인한다."""
    drop = lambda t, src: src == 1 and t > 4.0                 # noqa: E731  (출발은 약 1-2 s)
    cores, mets, *_ = fly_swarm(tmp_path / "spot", sets=["multi.swarm.lost_action=spot"], drop=drop, t_end=12.0)
    st = np.asarray(cores[0].rec["status"])
    assert st[0, 1] == 0 and st[-1, 1] == 4                     # 처음엔 ok, 끝에는 lost
    assert not cores[0].core.fsm.safety_trip
    cores, mets, *_ = fly_swarm(tmp_path / "hold", drop=drop, t_end=12.0)
    assert cores[0].core.fsm.safety_trip and "UAV 2 lost" in cores[0].core.fsm.reason
    assert not cores[2].core.fsm.safety_trip                    # UAV 3 은 UAV 2 를 듣지 않는다


def test_neighbour_in_hold_is_not_followed(tmp_path):
    cores, mets, *_ = fly_swarm(tmp_path, t_end=6.0)
    b = cores[0].board
    from ros2_pegasus_isaac.swarm_core import PHASE_CODE, pack
    b2 = cores[1].board
    msg = pack(uav=2, seq=10 ** 6, phase=PHASE_CODE["HOLD"], ready=1, valid=1, started=1, mission_t=3.0,
               px=b2.P[1, 0], py=b2.P[1, 1], pz=b2.P[1, 2] + 3.0, vx=0, vy=0, vz=1.0, ax=0, ay=0, az=0, t_own=0,
               ref_lat=float("nan"), ref_lon=float("nan"), ref_alt=float("nan"))
    cores[0].on_peer(msg, rx=6.0)
    b.update(cores[0].core.link.read(), True, cores[0].peers.snapshot(), 6.0)
    assert b.status[1] == "out"
    r = b.ref_world()
    spots = b.cref.W @ b.leaders(b.mission_t())[0]
    P = b.P.copy(); P[1] = spots[1]
    LP, LV, LA = b.leaders(b.mission_t())
    V = b.V.copy(); V[1] = LV[0]
    A = b.A.copy(); A[1] = LA[0]
    expect = b.cref.ref(0, b.mission_t(), P, V, A, LP, LV, LA, b.yaw0)
    assert np.allclose(r.p, expect.p)                         # UAV 2 는 따라 내려가지 않고 자기 자리로 대체된다


def test_separation_trips(tmp_path):
    cores, mets, *_ = fly_swarm(tmp_path, sets=["multi.swarm.min_sep_m=50.0"], t_end=3.0)
    assert all(c.core.fsm.safety_trip and "min_sep_m" in c.core.fsm.reason for c in cores)
    assert not any(c.board.started for c in cores)


def test_start_waits_for_everybody(tmp_path):
    drop = lambda t, src: src == 3                             # noqa: E731  UAV 4 는 한 번도 안 들린다
    cores, mets, *_ = fly_swarm(tmp_path, sets=["multi.swarm.start_timeout_s=5.0"], drop=drop, t_end=9.0)
    assert not any(c.board.started for c in cores[:3])
    assert all(c.aborted for c in cores[:3])


def test_neighbour_that_left_and_went_silent_does_not_trip_me(tmp_path):
    """이웃이 HOLD 로 trip 해 pilot surrogate 가 착륙시키고 node 가 끝나도, 그 이웃을 듣는 기체가 'lost' 로 trip 하지 않는지
    확인한다. 마지막 message 가 HOLD / DONE 인 이웃은 계속 'out' 이다."""
    from ros2_pegasus_isaac.swarm_core import PHASE_CODE, pack
    cores, mets, *_ = fly_swarm(tmp_path, t_end=6.0)
    b = cores[3].board
    assert b.started and 0 in b.listen
    msg = pack(uav=1, seq=10 ** 6, phase=PHASE_CODE["HOLD"], ready=0, valid=1, started=1, mission_t=3.0,
               px=b.P[0, 0], py=b.P[0, 1], pz=b.P[0, 2], vx=0, vy=0, vz=0, ax=0, ay=0, az=0, t_own=0,
               ref_lat=float("nan"), ref_lon=float("nan"), ref_alt=float("nan"))
    cores[3].on_peer(msg, rx=6.0)
    st = cores[3].core.link.read()
    b.update(st, True, cores[3].peers.snapshot(), 6.0 + 10.0)          # 그 뒤 10 초 동안 조용함
    assert b.status[0] == "out" and b.safety() is None


# ------------------------------------------------------------------ 지상국 (swarm_ground.GroundCore)
def _ground(cfg_sets=()):
    from ros2_pegasus_isaac.swarm_ground import GroundCore
    t = [0.0]
    g = GroundCore(load_profile(PROFILE, list(cfg_sets)), now_fn=lambda: t[0])
    return g, t


def test_command_text_roundtrip():
    from ros2_pegasus_isaac.swarm_core import pack_cmd, unpack_cmd
    assert unpack_cmd(pack_cmd("go", 3)) == ("go", 3) and unpack_cmd("hold 12") == ("hold", 12)
    assert unpack_cmd("land 1") is None and unpack_cmd("go x") is None and unpack_cmd("") is None
    with pytest.raises(ValueError):
        pack_cmd("land", 1)


def test_go_carries_the_hover_centre(tmp_path):
    """원 / 사각형의 중심을 GO 때 기체들이 hover 하는 곳에 두는지 확인한다 (리허설, 실기 같음). 지상은 GO 와 함께 기체 위치 평균을
    보내고, 각 node 는 자리들의 무게중심을 거기 둔다. GO 를 놓친 기체는 진행 중인 mission 에 합류할 때 이웃 message 에서 중심을 받는다."""
    from ros2_pegasus_isaac.swarm_core import pack_cmd, unpack_cmd
    from reference.room import room_sets
    assert unpack_cmd(pack_cmd("go", 5, (1.25, -2.5))) == ("go", 5, (1.25, -2.5))
    assert unpack_cmd("hold 5 1 2") is None and unpack_cmd("go 5 nan 1") is None and unpack_cmd("go 5 1") is None
    with pytest.raises(ValueError):
        pack_cmd("hold", 1, (0.0, 0.0))
    sets = ["multi.swarm.start=go", "multi.swarm.start_timeout_s=100"] + room_sets("room_circle", laps=0.25, radius=1.5)
    g, _ = _ground(sets)
    sent = {}

    def go_to_three(t, cores):                 # UAV 4 는 GO 를 직접 듣지 못한다
        if abs(t - 0.6) < 5e-4:
            sent["text"] = g.command("go")
            for c in cores[:3]:
                c.on_cmd(sent["text"])
    cores, *_ = fly_swarm(tmp_path, sets=sets, t_end=4.0, ground=g, on_tick=go_to_three)
    start = np.asarray(cores[0].board.start_p, float)
    want = start[:, :2].mean(axis=0)                                       # 각자 시작점에서 hover 한다
    kind, _, centre = unpack_cmd(sent["text"])
    assert kind == "go" and np.allclose(centre, want, atol=0.05)
    for c in cores:
        b = c.board
        assert b.started and b.centre() is not None and np.allclose(b.centre(), centre, atol=1e-9)
        spots0 = b.cref.W @ b.leaders(0.0)[0]
        assert np.allclose(spots0[:, :2].mean(axis=0), centre, atol=1e-9)  # 기체 무게중심이 그 위에 온다
    assert cores[3].board.joined is not None                               # UAV 4 는 자기 GO 없이 합류했다
    assert not any(k == "go" for (_, k, _, _) in cores[3].cmd_log)


def test_go_mode_needs_the_ground(tmp_path):
    """start: go 에서는 'all ready' 만으로 아무도 출발하지 않고, 모두 ready 가 되기 전의 GO 는 거부되며, 지상의 auto GO
    (1 s 동안 all ready) 가 넷을 함께 출발시키고, GO 반복은 무시하는지 확인한다."""
    cores, *_ = fly_swarm(tmp_path / "nogo", sets=["multi.swarm.start=go", "multi.swarm.start_timeout_s=100"], t_end=5.0)
    assert not any(c.board.started for c in cores) and all(c.board.peer_ready.all() for c in cores)
    g, _ = _ground()
    cores, *_ = fly_swarm(tmp_path / "go", sets=["multi.swarm.start=go", "multi.swarm.go_window_s=0.5"], t_end=12.0, ground=g,
                          cmds=[(0.2, "go")], auto_go=1.0)
    assert all(c.board.started for c in cores)
    for c in cores:
        results = [r for (_, k, _, r) in c.cmd_log if k == "go"]
        assert results[0].startswith("armed") and results[1].startswith("expired") and "started" in results[2:]
    t0 = [c.board.t0_us - f for c, f in zip(cores, [3.0e6 + 0.37e6 * i for i in range(4)])]
    assert max(t0) - min(t0) <= 10_000
    assert "all ready: no" in g.table() or "all ready: YES" in g.table()
    assert g.any_started() and [k for (_, k, _) in g.sent] == ["go", "go"]


def test_ground_all_hold(tmp_path):
    g, _ = _ground()
    cores, *_ = fly_swarm(tmp_path, t_end=6.0, ground=g, cmds=[(5.0, "hold")])
    assert all(c.board.started for c in cores)
    assert all(c.core.fsm.safety_trip and "ground: all hold" in c.core.fsm.reason for c in cores)
    rows = g.rows(now=6.0)
    assert len(rows) == 4 and all(r["heard"] for r in rows) and all(r["nearest"] > 1.0 for r in rows)


def test_hold_after_a_ground_restart_is_not_lost(tmp_path):
    """다시 켠 지상 도구가 번호를 1 부터 다시 매겨도 그 ALL HOLD 가 옛 반복으로 버려지지 않는지 확인한다."""
    g1, _ = _ground()
    g2, _ = _ground()

    def restart_hold(t, cores):
        if abs(t - 5.0) < 5e-4:
            for c in cores:
                c.on_cmd("hold 1")             # 옛 번호로 다시 켠 도구가 보내는 것
    cores, *_ = fly_swarm(tmp_path, t_end=6.0, ground=g1, cmds=[(0.3, "go"), (0.4, "hold")], on_tick=restart_hold)
    assert all(c.core.fsm.safety_trip and "ground: all hold" in c.core.fsm.reason for c in cores)
    assert g2.command("hold") != "hold 1" and int(g2.command("go").split()[1]) > 10 ** 12


def test_late_vehicle_joins_the_running_mission_clock(tmp_path):
    """UAV 4 가 GO 전후 0.7 s 동안 UAV 2 를 못 들어 그때 'all ready' 가 아니어도, 자기 clock 으로 몇 초 늦게 출발하지 않고
    다른 기체가 보내는 mission time 에 합류하는지 확인한다."""
    g, _ = _ground()
    drop = lambda t, src: src == 1 and 3.8 < t < 4.5        # noqa: E731
    cores, *_ = fly_swarm(tmp_path, sets=["multi.swarm.start=go", "multi.swarm.go_window_s=0.2"], t_end=9.0,
                          ground=g, cmds=[(4.0, "go")], drop=drop)
    assert all(c.board.started for c in cores)
    mt = [c.board.mission_t() for c in cores]
    assert max(mt) - min(mt) < 0.05, mt
    assert cores[3].board.joined is not None or cores[3].board.t0_us is not None


def test_done_is_announced_on_its_own_tick(tmp_path):
    """state 가 position step 에서만 나가면 pilot 이 홀수 tick 에 OFFBOARD 를 떠난 기체는 DONE 없이 사라지고 듣는 쪽이
    'lost' 로 trip 한다. DONE 이 자기 tick 에 따로 나가는지 확인한다."""
    from ros2_pegasus_isaac.swarm_core import PHASE_CODE, unpack
    sent = []

    def leave(t, cores):
        c = cores[0]
        if abs(t - 4.01) < 5e-4:                       # 홀수 attitude tick (position step 아님)
            c.publish = lambda d: sent.append(unpack(d))
            c.core.fsm.fail("pilot left OFFBOARD (test)")
    cores, *_ = fly_swarm(tmp_path, t_end=4.2, on_tick=leave)
    assert sent and sent[0]["phase"] == PHASE_CODE["DONE"]


def test_ground_attack_switch(tmp_path):
    """attack.rc.source ground: 운용자 키 'a' (atk_on / atk_off) 가 RC switch 규칙으로 공격 대상 기체의 공격을 열고 닫으며,
    'off' 뒤에 반복된 옛 'on' 은 아무 일도 하지 않는지 확인한다."""
    g, _ = _ground()
    sets = ["attack.enabled=true", "attack.profile=sine", "attack.trigger=rc", "attack.rc.source=ground",
            "multi.attack_uavs=[2]"]
    on_off = []

    def watch(t, cores):
        if abs(t - 6.5) < 5e-4:
            on_off.append([bool(c.core.last_out.atk.on) for c in cores])
        if abs(t - 8.0) < 5e-4:
            on_off.append([bool(c.core.last_out.atk.on) for c in cores])
            cores[1].on_cmd(atk_on_text[0])                    # 'off' 뒤에 반복된 옛 'on'
        if abs(t - 8.5) < 5e-4:
            on_off.append([bool(c.core.last_out.atk.on) for c in cores])
    atk_on_text = []
    g_cmd = g.command

    def capture(kind):
        text = g_cmd(kind)
        if kind == "atk_on":
            atk_on_text.append(text)
        return text
    g.command = capture
    cores, *_ = fly_swarm(tmp_path, sets=sets, t_end=9.0, ground=g, cmds=[(5.0, "atk_on"), (7.5, "atk_off")],
                          on_tick=watch)
    assert all(c.board.started for c in cores)
    assert on_off[0] == [False, True, False, False]           # UAV 2 만 공격, 'on' 뒤 1.5 s
    assert on_off[1] == [False, False, False, False]          # 'off' 가 바로 닫았다
    assert on_off[2] == [False, False, False, False]          # 반복된 옛 'on' 은 다시 열지 않았다


def test_ground_chooses_the_attack_signal_and_vehicles(tmp_path):
    """공격은 지상에서 고른다 (a = on, s = off). 모든 기체가 armed 일 때 지상의 'atk_on <seq> gamma2 3' 은 UAV 3 만 H∞ game 의
    최악 공격으로 바꿔 열고, 지상 표는 UAV 3 의 공격 상태를 보며, 'atk_off' 가 닫는지 확인한다. 선택이 없는 명령은 기체 자신의 신호를 쓴다."""
    from ros2_pegasus_isaac.swarm_core import pack_cmd, unpack_cmd
    assert unpack_cmd(pack_cmd("atk_on", 7, attack=("gamma2", [1, 3]))) == ("atk_on", 7, ("gamma2", [1, 3]))
    assert unpack_cmd("atk_on 7 gamma2 all") == ("atk_on", 7, ("gamma2", "all")) and unpack_cmd("atk_off 7 x y") is None
    sets = ["attack.enabled=true", "attack.profile=sine", "attack.trigger=rc", "attack.rc.source=ground",
            "attack.w_max=0.5", "attack.gain=0.4", "multi.attack_uavs=all"]
    g, _ = _ground(sets)
    g.attack_kind, g.attack_uavs = "gamma2", [3]
    seen = {}

    def watch(t, cores):
        if abs(t - 5.0) < 5e-4:
            for c in cores:
                c.on_cmd(g.attack(True))
        if abs(t - 6.5) < 5e-4:
            seen["on"] = [bool(c.core.last_out.atk.on) for c in cores]
            seen["kind"] = [c.core.attack_kind for c in cores]
            seen["opt"] = [bool(c.core.pipe.use_w_opt) for c in cores]
            seen["table"] = [r.get("atk") for r in g.rows(now=t)]
        if abs(t - 7.0) < 5e-4:
            for c in cores:
                c.on_cmd(g.attack(False))
        if abs(t - 7.5) < 5e-4:
            seen["off"] = [bool(c.core.last_out.atk.on) for c in cores]
    cores, *_ = fly_swarm(tmp_path, sets=sets, t_end=8.0, ground=g, on_tick=watch)
    assert all(c.board.started for c in cores)
    assert seen["on"] == [False, False, True, False] and seen["kind"] == [None, None, "gamma2", None]
    assert seen["opt"] == [False, False, True, False] and seen["table"] == [False, False, True, False]
    assert seen["off"] == [False, False, False, False]
    assert "atk_on gamma2 -> 3" in [k for (_, k, _) in g.sent]


def test_three_vehicle_profile(tmp_path):
    """config/profiles/sitl_swarm3_local45.yaml (field 배치: 10 m 삼각형, 8 m 밖에서 출발): 세 node 가 함께 출발하고, 들어오는 동안
    2.5 m 간격 trip 이 없으며, 변 3.78 m 의 자리 삼각형으로 향하는지 확인한다."""
    import os
    p3 = os.path.join(os.path.dirname(PROFILE), "sitl_swarm3_local45.yaml")
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path, t_end=14.0, profile=p3)
    assert len(cores) == 3 and all(c.board.started for c in cores)
    assert not any(c.core.fsm.safety_trip for c in cores), [c.core.fsm.reason for c in cores]
    W = cores[0].board.cref.W
    assert np.allclose(W * 7, [[4, 2, 1], [1, 4, 2], [2, 1, 4]])
    final = np.array([pl.truth()["p"] for pl in plants])
    d = [np.linalg.norm(final[i, :2] - final[j, :2]) for i in range(3) for j in range(i + 1, 3)]
    assert min(d) > 2.5


def test_layouts_three_and_four():
    """ros2_pegasus_isaac/swarm_layout: 정삼각형 위의 3-ring (field 배치) 은 변 s/sqrt(7) 의 정삼각형 자리를 만들고,
    논문의 직각삼각형은 참고용으로 남고, 4 = config 의 정사각형인지 확인한다."""
    from ros2_pegasus_isaac.swarm_layout import layout, overrides
    eq = layout(3, "equilateral", 10.0, start_r=8.0)
    assert np.allclose(list(eq["spacing"].values()), 10.0 / np.sqrt(7), atol=1e-3)
    assert np.allclose(eq["hull_margin"], 1.237, atol=2e-3)
    assert np.allclose(np.linalg.norm(eq["start_p"][:, :2] - eq["offsets"][:, :2].mean(axis=0), axis=1), 8.0, atol=1e-2)
    pa = layout(3, "paper", 4.0)
    assert abs(pa["min_spacing"] - 1.278) < 2e-3                      # min_spacing 1.278 m
    sq = layout(4, "square", 4.0)
    assert np.allclose(sq["offsets"], [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]])  # config/multi.yaml L1..L4
    assert abs(sq["min_spacing"] - 1.789) < 2e-3
    s = overrides(3, "equilateral", 10.0, 8.0)
    assert any(x.startswith("multi.start_p=") for x in s) and "multi.attack_phase_deg=[0, 120, 240]" in s
    with pytest.raises(ValueError):
        layout(4, "paper", 4.0)


def test_single_vehicle_tracking_through_the_swarm_node(tmp_path):
    """--uavs 1 (config/profiles/sitl_swarm1_local45.yaml): 이웃 없이 leader 하나면 containment reference 가 궤적 자체다
    (W = [[1]]). frame start: pilot 이 OFFBOARD 로 바꾼 곳 (여기서는 leader home 에서 N 3 m, E 4 m) 에서 원이 시작하고,
    지상 GO 가 출발시키며 'a' 가 공격하는지 확인한다."""
    import os
    p1 = os.path.join(os.path.dirname(PROFILE), "sitl_swarm1_local45.yaml")
    g, _ = _ground(["multi.adjacency=[[0]]", "multi.pinning=[[1]]", "multi.leaders.offsets=[[0,0,0]]",
                    "multi.start_p=[[3,4,-2.5]]"])
    sets = ["multi.start_p=[[3.0, 4.0, -2.5]]", "multi.swarm.start=go", "attack.enabled=true", "attack.profile=sine",
            "attack.gain=0.4", "attack.w_max=0.5"]
    seen = {}

    def watch(t, cores):
        b = cores[0].board
        if b.started and "first" not in seen:
            seen["first"] = (np.asarray(b.last_ref.p, float).copy(), np.asarray(cores[0].core.link.read().p, float).copy())
    # profile 은 GO 뒤에 자리로 모인다 (hold 2 s + 자리 (= hover 점) 에서 dwell 3 s). 그래서 mission 은 GO 뒤 약 5 s 에
    # 시작하고 운용자의 'a' 는 그 뒤에 온다
    cores, mets, plants, fakes, cfg, spawn = fly_swarm(tmp_path, sets=sets, t_end=18.0, profile=p1, ground=g,
                                                       auto_go=1.0, cmds=[(10.0, "atk_on"), (12.0, "atk_off")],
                                                       on_tick=watch)
    c = cores[0]
    assert c.board.N == 1 and c.board.listen == [] and np.allclose(c.board.cref.W, [[1.0]])
    assert c.board.started and not c.core.fsm.safety_trip
    ref0, p0 = seen["first"]
    assert np.linalg.norm(ref0[:2] - p0[:2]) < 0.1                   # 원은 hover 점에서 시작한다
    e = np.asarray(c.rec["p"]) - np.asarray(c.rec["r"])
    assert np.sqrt(np.mean(np.sum(e[:, :2] ** 2, axis=1))) < 0.15     # 원을 추적한다
    on = np.asarray(c.rec["on"])
    assert on.any() and not on[-1]                                     # 'a' 는 10 s 에 on, 12 s 에 off


def test_frame_start_anchor_follows_an_ekf_reset():
    """frame start: EKF xy reset (FlightProcedure.shift_frame -> traj.start(home + d)) 이 anchor 를 같이 옮겨
    local reference 가 다른 local 점처럼 d 만큼 움직이는지 확인한다."""
    import os
    from common.params import load_profile
    from ros2_pegasus_isaac.swarm_core import SwarmBoard, SwarmTraj
    cfg = load_profile(os.path.join(os.path.dirname(PROFILE), "sitl_swarm1_local45.yaml"))
    cfg["controller"] = "hinf"
    b = SwarmBoard(cfg, 0)
    tr = SwarmTraj(b)
    p0 = np.array([3.0, 4.0, -2.5])
    tr.start(p0, 0.0)
    off0 = b.frame_offset(None, {})
    d = np.array([1.5, -0.8, 0.0])
    tr.start(p0 + d, 0.0)
    assert np.allclose(b.start_local, p0 + d)
    assert np.allclose(b.frame_offset(None, {}), off0 - d)       # local = world - offset -> +d 만큼 이동



# ------------------------------------------------------------------ mission 전에 자리로 모이기
GATHER = ["multi.swarm.start=go", "multi.swarm.gather.enabled=true", "multi.swarm.start_timeout_s=100"]


def test_gather_then_start_together(tmp_path):
    """GO -> 각 기체가 mission time 0 의 자리로 날아가고 (leader 정지), tol_m 안에서 hold_s 가 지나면 at_spot 을 알리며,
    모두 모인 뒤 dwell_s 가 지나 mission clock 이 함께 시작하는지 확인한다."""
    from ros2_pegasus_isaac.swarm_core import STAGE
    g, _ = _ground()
    cores, *_ = fly_swarm(tmp_path, sets=GATHER, t_end=40.0, ground=g, auto_go=1.0)
    assert all(c.board.started for c in cores)
    for c in cores:
        go = [t for (t, k, _, r) in c.cmd_log if k == "gather"]
        assert go, c.cmd_log                                       # 모이기가 일어났다
        b = c.board
        assert b.stage() == STAGE["mission"]
        t_start = b.t0_us * 1e-6 - (b.t0_us - b.gather_t0_us) * 1e-6
        assert (b.t0_us - b.gather_t0_us) * 1e-6 >= 2.0 + 3.0 - 0.05   # GO 뒤 적어도 hold_s + dwell_s
        p0 = np.asarray(c.rec["p"][0])                              # 기록된 첫 mission tick
        assert np.linalg.norm(p0 - b.spot_world(b.i, 0.0)) < 0.45   # 자기 자리에서 출발했다 (tol 0.3, hysteresis 1.5x)
    t0 = [c.board.t0_us - f for c, f in zip(cores, [3.0e6 + 0.37e6 * i for i in range(len(cores))])]
    assert max(t0) - min(t0) <= 100_000                             # 0.1 s 안에 같이 출발


def test_gather_timeout_holds_everybody(tmp_path):
    """GO 뒤 timeout_s 안에 모두 자리에 오지 않으면 position hold 하고 mission 은 시작하지 않는지 확인한다."""
    g, _ = _ground()
    cores, *_ = fly_swarm(tmp_path, sets=GATHER + ["multi.swarm.gather.tol_m=0.0001", "multi.swarm.gather.timeout_s=3.0"],
                          t_end=12.0, ground=g, auto_go=1.0)
    assert not any(c.board.started for c in cores)
    assert all(c.aborted for c in cores)
    assert all("gather" in (c.core.fsm.reason or "") for c in cores if c.core.fsm.safety_trip)


def test_reference_never_goes_below_the_floor(tmp_path):
    """multi.swarm.ref_floor_m: leader 를 0.5 m 높이에 두어도 모든 기체의 reference (그래서 기체도) 가 약 1 m 위에 머무는지 확인한다."""
    cores, *_ = fly_swarm(tmp_path, sets=["multi.leaders.home=[0.0, 0.0, -0.5]", "multi.swarm.ref_floor_m=1.0"], t_end=14.0)
    assert all(c.board.started for c in cores)
    for c in cores:
        r = np.asarray(c.rec["r"])
        assert (-r[:, 2]).min() >= 1.0 - 1e-6


def test_go_heading_turns_the_straight_line_and_the_layout(tmp_path):
    """VL 의 앞 = GO 때 기체들 머리 방향의 평균. 지상은 GO 와 함께 heading 의 원형 평균을 보내고, 각 node 는 경로와 leader 배치를
    경로 시작점 기준으로 그만큼 돌려, 기체 무게중심은 hover 중심에 그대로 있고 직선은 머리 방향을 따른다.
    multi.swarm.heading hover 가 없으면 GO heading 은 아무것도 바꾸지 않는지 확인한다."""
    from ros2_pegasus_isaac.swarm_core import SwarmBoard, pack_cmd, unpack_cmd
    from reference.room import room_sets
    assert unpack_cmd(pack_cmd("go", 7, (1.0, -2.0), heading=0.5)) == ("go", 7, (1.0, -2.0, 0.5))
    assert unpack_cmd(pack_cmd("go", 7, (1.0, -2.0))) == ("go", 7, (1.0, -2.0))
    assert unpack_cmd("go 7 1 2 nan") is None and unpack_cmd("hold 7 1 2 3") is None
    with pytest.raises(ValueError):
        pack_cmd("go", 1, None, heading=0.3)
    sets = room_sets("room_line", length=6.0)
    assert "multi.swarm.heading=hover" in sets and "multi.swarm.centre=hover" in sets
    cfg = load_profile(PROFILE, sets)
    psi = math.radians(60.0)
    b0, b1 = SwarmBoard(cfg, 0), SwarmBoard(cfg, 0)
    b0.set_centre((3.0, -1.0))
    b1.set_centre((3.0, -1.0), psi)
    assert b0.heading() is None and abs(b1.heading() - psi) < 1e-12
    for b, h in ((b0, 0.0), (b1, psi)):                     # 직선은 hover 점이 가운데: 3 m 뒤에서 시작해
        u = np.array([math.cos(h), math.sin(h)])            # 3 m 앞에서 끝난다 (머리 방향으로)
        assert np.allclose((b.cref.W @ b.leaders(0.0)[0])[:, :2].mean(axis=0), np.array((3.0, -1.0)) - 3.0 * u, atol=1e-9)
        assert np.allclose((b.cref.W @ b.leaders(b.duration)[0])[:, :2].mean(axis=0), np.array((3.0, -1.0)) + 3.0 * u,
                           atol=1e-9)
    T = b1.duration
    d0 = (b0.cref.W @ b0.leaders(T)[0]).mean(axis=0) - (b0.cref.W @ b0.leaders(0.0)[0]).mean(axis=0)
    d1 = (b1.cref.W @ b1.leaders(T)[0]).mean(axis=0) - (b1.cref.W @ b1.leaders(0.0)[0]).mean(axis=0)
    assert np.allclose(d0[:2], (6.0, 0.0), atol=1e-6)                       # heading 이 없으면 북쪽으로 6 m
    assert np.allclose(d1[:2], 6.0 * np.array([math.cos(psi), math.sin(psi)]), atol=1e-6)   # 머리 방향으로 6 m
    L0, L1 = b0.leaders(5.0)[0], b1.leaders(5.0)[0]                          # 배치도 같이 돈다 (모양 유지)
    assert np.allclose(np.linalg.norm(L0 - L0.mean(axis=0), axis=1), np.linalg.norm(L1 - L1.mean(axis=0), axis=1))
    c, sn = math.cos(psi), math.sin(psi)                                    # 속도 = 돌리지 않은 속도를 psi 만큼 돌린 것
    R = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    for t in (5.0, 20.0, 35.0):
        assert np.allclose(b1.leaders(t)[1][0], R @ b0.leaders(t)[1][0], atol=1e-12)
        assert np.allclose(b1.leaders(t)[2][0], R @ b0.leaders(t)[2][0], atol=1e-12)
    off = load_profile(PROFILE, sets + ["multi.swarm.heading=config"])
    b2 = SwarmBoard(off, 0)
    b2.set_centre((3.0, -1.0), psi)
    assert b2.heading() is None                                             # heading 설정 없음: GO heading 무시


def test_ground_sends_the_mean_nose_direction():
    """지상의 GO heading 이 기체 최신 heading 의 원형 평균인지 확인한다 (350 deg 와 10 deg -> 0)."""
    from ros2_pegasus_isaac.swarm_core import pack, unpack_cmd
    from reference.room import room_sets
    g, _ = _ground(room_sets("room_line"))
    now = g.now_fn()
    for k, (yaw, p) in enumerate([(math.radians(350.0), (0.0, 0.0)), (math.radians(10.0), (1.0, 0.0)),
                                  (math.radians(0.0), (0.5, 1.0))]):
        g.peers.put(pack(uav=k + 1, seq=1, phase=2, ready=1, valid=1, started=0, mission_t=-1.0, px=p[0], py=p[1],
                         pz=-2.0, vx=0, vy=0, vz=0, ax=0, ay=0, az=0, t_own=0.0, stage=0, yaw=yaw), now)
    assert abs(g.hover_heading(now)) < 1e-9
    kind, _, go = unpack_cmd(g.command("go"))
    assert kind == "go" and len(go) == 3 and abs(go[2]) < 1e-3 and np.allclose(go[:2], (0.5, 1.0 / 3.0), atol=1e-3)
