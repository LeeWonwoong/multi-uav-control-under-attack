"""조종사 공격 switch (attack.trigger rc, attack/rc_gate.py), 이름 붙은 공격 (attack/presets.py), field profile
field_A_track, 제어용 firmware topic 목록 (config/px4_firmware/dds_topics_lqr_field.yaml) 을 확인한다."""
import copy
import os

import numpy as np
import pytest
import yaml

from attack.injector import AttackInjector
from attack.presets import apply_preset, preset_name
from attack.profiles import make_profile
from attack.rc_gate import GatedInjector, RcSwitch, make_injector
from tests.conftest import profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATTACK = yaml.safe_load(open(os.path.join(ROOT, "config", "attack.yaml"), encoding="utf-8"))
FW_LIST = os.path.join(ROOT, "config", "px4_firmware", "dds_topics_lqr_field.yaml")
PX4_TREE_LIST = os.path.expanduser("~/PX4-v1162/src/modules/uxrce_dds_client/dds_topics.yaml")


class Msg:
    def __init__(self, aux1, valid=True):
        self.aux1, self.aux2, self.valid = aux1, -1.0, valid


class Rig:
    """가짜 clock 위의 GatedInjector + RcSwitch (여기서는 wall time = trajectory time)."""

    def __init__(self, **attack):
        cfg = copy.deepcopy(ATTACK)
        cfg.update(enabled=True, trigger="rc", profile="sine", w_max=10.0)
        cfg["rc"] = {**cfg["rc"], **attack.pop("rc", {})}
        cfg.update(attack)
        self.cfg = cfg
        self.t = 0.0
        self.sw = RcSwitch(now_fn=lambda: self.t)
        self.tracking, self.trip = True, False
        self.said = []
        self.inj = make_injector(cfg, gate=self.gate, say=lambda level, m: self.said.append(m))

    def gate(self):
        if self.trip:
            return self.sw.state(), False, "safety trip"
        return self.sw.state(), self.tracking, "" if self.tracking else "not tracking"

    def at(self, t, aux=None, valid=True):
        self.t = t
        if aux is not None:
            self.sw.update(Msg(aux, valid))
        return self.inj.w_at(t)

    def run(self, t0, t1, aux, dt=0.02):
        """switch 를 `aux` 로 유지하고 (dt 마다 message) dt 마다 w 를 sample 한다. [(t, w, on)] 을 돌려준다."""
        out = []
        for k in range(int(round((t1 - t0) / dt))):
            t = t0 + k * dt
            w, on = self.at(t, aux)
            out.append((t, w, on))
        return out


def test_make_injector_triggers():
    cfg = copy.deepcopy(ATTACK)
    assert type(make_injector(cfg)) is AttackInjector                 # 기본 trigger window: 동작 그대로
    cfg["trigger"] = "rc"
    with pytest.raises(ValueError, match="needs the RC switch"):
        make_injector(cfg)                                            # numpy 에는 switch 가 없다
    assert isinstance(make_injector(cfg, gate=lambda: (None, False, "")), GatedInjector)
    cfg["trigger"] = "vra"
    with pytest.raises(ValueError, match="trigger"):
        make_injector(cfg)
    with pytest.raises(ValueError, match="aux1..aux6"):
        RcSwitch(channel="aux7")


def test_switch_already_on_needs_off_then_on():
    r = Rig()
    assert not any(on for _, _, on in r.run(0.0, 3.0, 1.0))           # tracking 시작 전 / 시작 때 on: 아무 일 없음
    assert not any(on for _, _, on in r.run(3.0, 4.0, -1.0))          # off
    seg = r.run(4.0, 6.0, 1.0)                                        # off -> on: event 하나
    assert seg[0][2] and np.allclose(seg[0][1], 0.0)                  # ramp-in 은 0 에서 시작
    assert any(np.linalg.norm(w) > 0.1 for _, w, _ in seg)
    assert len(r.inj.events) == 1 and r.inj.events[0]["t_on"] == pytest.approx(4.0)


def test_profile_time_starts_at_switch_on():
    r = Rig()
    r.run(0.0, 1.0, -1.0)
    r.run(1.0, 1.02, 1.0)                                             # t = 1.0 에 on
    prof = make_profile(r.cfg)
    for tau in (0.6, 1.3, 2.7):
        w, on = r.at(1.0 + tau, 1.0)
        assert on and np.allclose(w, r.cfg["gain"] * prof.sample(tau))    # 0.5 s ramp 뒤: gain x profile(tau)


def test_switch_off_is_zero_at_once():
    r = Rig()
    r.run(0.0, 1.0, -1.0)
    r.run(1.0, 3.0, 1.0)
    w, on = r.at(3.0, -1.0)
    assert not on and np.allclose(w, 0.0)
    assert r.inj.events[0]["why"] == "switch off" and r.inj.events[0]["t_off"] == pytest.approx(3.0)


def test_max_s_then_off_on_for_another():
    r = Rig(rc={"max_s": 2.0})
    r.run(0.0, 1.0, -1.0)
    seg = r.run(1.0, 5.0, 1.0)
    on_t = [t for t, _, on in seg if on]
    assert on_t[0] == pytest.approx(1.0) and on_t[-1] <= 3.0 + 1e-9  # switch 가 on 인 채로 있으면 0 유지
    assert "limit" in r.inj.events[0]["why"]
    r.run(5.0, 5.5, -1.0)
    assert any(on for _, _, on in r.run(5.5, 6.5, 1.0)) and len(r.inj.events) == 2


def test_stale_reading_closes_and_needs_off_on():
    r = Rig()
    r.run(0.0, 1.0, -1.0)
    r.run(1.0, 2.0, 1.0)
    assert r.inj.active
    w, on = r.at(2.6)                                                 # 0.6 s 동안 message 없음 > timeout 0.5 s
    assert not on and r.inj.events[0]["why"].startswith("switch reading stale")
    assert not any(on for _, _, on in r.run(2.7, 4.0, 1.0))           # 다시 들어와도 on 그대로면 새 switch-on 이 아니다
    r.run(4.0, 4.5, -1.0)
    assert any(on for _, _, on in r.run(4.5, 5.5, 1.0))


def test_rc_lost_closes():
    r = Rig()
    r.run(0.0, 1.0, -1.0)
    r.run(1.0, 2.0, 1.0)
    w, on = r.at(2.0, 1.0, valid=False)                               # PX4: valid false = RC 신호 끊김
    assert not on and r.sw.state() is None


def test_not_tracking_or_trip_closes_and_edge_is_not_kept():
    r = Rig()
    r.tracking = False
    r.run(0.0, 1.0, -1.0)
    assert not any(on for _, _, on in r.run(1.0, 2.0, 1.0))           # tracking 이 아닐 때 switch-on: 무시
    assert any("ignored" in m for m in r.said)
    r.tracking = True
    assert not any(on for _, _, on in r.run(2.0, 3.0, 1.0))           # 이제 tracking 이지만 switch 가 계속 on: 아무 일 없음
    r.run(3.0, 3.5, -1.0)
    r.run(3.5, 4.5, 1.0)
    assert r.inj.active
    r.trip = True
    w, on = r.at(4.5, 1.0)
    assert not on and r.inj.events[-1]["why"] == "safety trip"


def test_presets():
    for name, src, gamma in (("gamma2", "game", 2.0), ("gamma16", "game", 1.6), ("g16", "game", 1.6)):
        cfg = copy.deepcopy(ATTACK)
        assert apply_preset(cfg, name)
        assert (cfg["enabled"], cfg["profile"], cfg["gain"], cfg["opt"]["scale"], cfg["opt"]["source"],
                cfg["opt"]["gamma"]) == (True, "opt", 1.0, 1.0, src, gamma)
    cfg = copy.deepcopy(ATTACK)
    gain = cfg["gain"]
    assert apply_preset(cfg, "sin") and cfg["profile"] == "sine" and cfg["gain"] == gain   # gain 은 profile 값
    assert preset_name("step") is None and not apply_preset(cfg, "step")


@pytest.mark.parametrize("atk", ["gamma2", "gamma16", "sine"])
@pytest.mark.parametrize("ctrl", ["lqr", "hinf"])
def test_field_track_profile_passes_refusals(atk, ctrl):
    import main as M
    cfg = M.compose(M.parse_args(["--mode", "field", "--profile", profile("field_A_track"), "--controller", ctrl,
                                  "--attack", atk]))
    assert cfg["attack"]["trigger"] == "rc" and cfg["attack"]["w_max"] <= 0.5 and cfg["att_controller"] == "px4"
    assert M.refuse_reason(cfg, "field") is None
    assert M.preflight_controllers(cfg) is None
    if atk == "sine":                                                 # field sine 은 자르지 않아도 cap 아래
        prof = make_profile(cfg["attack"])
        ts = np.arange(0.0, 60.0, 0.02)
        assert max(np.linalg.norm(cfg["attack"]["gain"] * prof.sample(t)) for t in ts) < cfg["attack"]["w_max"]
    cfg2 = M.compose(M.parse_args(["--mode", "numpy", "--profile", profile("field_A_track"), "--attack", atk]))
    assert "sitl/field node" in M.refuse_reason(cfg2, "numpy")


def test_field_track_geometry_inside_the_fence():
    from common.params import load_profile
    cfg = load_profile(profile("field_A_track"))
    c, s = cfg["trajectory"]["circle"], cfg["node"]["safety"]
    assert 2.0 * c["radius"] < s["max_radius"] - 1.0                  # 시작점에서 가장 먼 점, 여유 1 m
    climb = c["helix_rate"] * c["turns"] * c["period"]
    assert climb < s["max_alt_dev"] - 0.5


def test_firmware_list_has_what_the_node_reads():
    from ros2_pegasus_isaac.px4_io import TOPIC_MANUAL, TOPICS_OUT
    y = yaml.safe_load(open(FW_LIST, encoding="utf-8"))
    pubs = [t["topic"] for t in y["publications"]]
    need = [TOPICS_OUT[k][0] for k in ("status", "local_position", "attitude", "angular_velocity", "torque_sp_out")]
    assert set(need + [TOPIC_MANUAL[0]]) <= set(pubs) and len(pubs) == len(set(pubs)) == 12
    assert "/fmu/out/sensor_combined" not in pubs
    subs = [t["topic"] for t in y["subscriptions"]]
    assert {"/fmu/in/offboard_control_mode", "/fmu/in/trajectory_setpoint", "/fmu/in/vehicle_thrust_setpoint",
            "/fmu/in/vehicle_torque_setpoint"} <= set(subs) and "/fmu/in/actuator_attack" not in subs


@pytest.mark.skipif(not os.path.exists(PX4_TREE_LIST), reason="no ~/PX4-v1162 tree on this machine")
def test_firmware_list_subscriptions_are_the_trees():
    ours = yaml.safe_load(open(FW_LIST, encoding="utf-8"))
    tree = yaml.safe_load(open(PX4_TREE_LIST, encoding="utf-8"))
    if [t["topic"] for t in tree["publications"]] == [t["topic"] for t in ours["publications"]]:
        pytest.skip("the tree holds our list right now (a build is running)")
    assert ours["subscriptions"] == tree["subscriptions"]
    assert ours.get("subscriptions_multi") == tree.get("subscriptions_multi")


def test_node_core_field_track_switch_end_to_end(tmp_path):
    """numpy plant 위 field mode NodeCore: tracking 전 switch on 은 무시, TRACK 중 off -> on 이면 rc.max_s 로 끝나는
    event 하나가 생기고, publish 된 가속이 switch 없는 run 과 그때만 다른지 확인한다."""
    from tests.test_node_safety import NAV_OFFBOARD, POSCTL, fly, make
    sets = ["attack.enabled=true", "attack.profile=sine", "attack.rc.max_s=3.0", "controller=lqr",
            # 새 firmware 의 약 100 Hz stream (vehicle_real_q250.yaml 은 20 Hz firmware 값이라 시작 때 거부된다)
            "plant_vehicle.sensor.att_rate_hz=100", "plant_vehicle.sensor.pos_rate_hz=100"]

    def run(switch):
        cfg, plant, link, core, t_now = make(tmp_path, prof="field_A_track", sets=sets, mode="field")
        link.rc_switch = RcSwitch(now_fn=lambda: t_now[0])

        def hook(t, st):
            if round(t * 1000) % 20 == 0:                                 # 50 Hz RC frame
                link.rc_switch.update(Msg(switch(t)))
        fly(core, plant, link, t_now, 0.0, 12.0, nav=lambda t: POSCTL if t < 0.6 else NAV_OFFBOARD, hook=hook)
        return core, link

    core, link = run(lambda t: 1.0 if (t < 5.0 or t >= 6.0) else -1.0)
    assert isinstance(core.injector, GatedInjector) and core.fsm.tracking
    ev = core.injector.events
    t_track0 = 6.0 - ev[0]["t_on"]                                    # t_traj = 0 의 wall time
    assert len(ev) == 1 and 2.0 < t_track0 < 5.0                      # TRACK 전 1 s 의 on 은 아무 일도 하지 않았다
    assert ev[0]["t_off"] - ev[0]["t_on"] == pytest.approx(3.0, abs=0.05) and "limit" in ev[0]["why"]
    assert core.summary()["attack_events"] == ev
    core0, link0 = run(lambda t: -1.0)
    assert core0.injector.events == []
    acc_on = [s for s in link.sent if s[0] == "acc"]
    acc_off = [s for s in link0.sent if s[0] == "acc"]
    n = min(len(acc_on), len(acc_off))
    diff = [np.linalg.norm(a[1] - b[1]) for a, b in zip(acc_on[:n], acc_off[:n])]
    assert max(diff) > 0.05                                           # 공격이 publish 된 명령에 닿았다
