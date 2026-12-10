"""ros2_pegasus_isaac/rc_bridge.RcBridgeCore: 조종기 하나로 SITL 기체 여럿을 실기와 같은 switch 동작으로 다루는지 확인한다."""
import pytest

from ros2_pegasus_isaac.rc_bridge import RcBridgeCore, quantize, stick_pwm

MAP = {1: "a0", 2: "-a1", 3: "a2", 4: "a3", 5: "a4", 6: "a5", 7: "a6", 8: "a7", 9: "a8", 10: "a9"}
LO, HI = -32767, 32767


def axes(roll=0, pitch=0, thr=0, yaw=0, arm=LO, offb=LO, mode=0, kill=LO, aux1=LO, aux2=LO):
    return [roll, pitch, thr, yaw, arm, offb, mode, kill, aux1, aux2]


def test_pwm_helpers():
    assert quantize(-1) == 1000 and quantize(0) == 1500 and quantize(0.77) == 2000
    assert stick_pwm(0) == 1500 and stick_pwm(1) == 2000 and stick_pwm(-2) == 1000


def test_unmapped_sticks_are_refused():
    with pytest.raises(ValueError):
        RcBridgeCore(3, {1: "a0", 2: "a1"})


def test_switch_goes_only_to_the_selected_vehicle_and_stays_latched():
    c = RcBridgeCore(3, MAP)
    c.step(axes(), [])                                   # 기준 읽기
    c.select(1)                                          # UAV 2
    out = c.step(axes(arm=HI), [])                       # SWA on
    assert [o[4] for o in out] == [1000, 2000, 1000]     # UAV 2 만 arm
    c.select(0)                                          # UAV 1: SWA 가 물리적으로 아직 ON 이라 UAV 1 에는 edge 가 없다
    out = c.step(axes(arm=HI), [])
    assert [o[4] for o in out] == [1000, 2000, 1000]
    out = c.step(axes(arm=LO), [])                       # UAV 1 선택 중 SWA off -> UAV 1 latch (이미 off)
    out = c.step(axes(arm=HI), [])                       # on -> UAV 1 arm, UAV 2 는 latch 유지
    assert [o[4] for o in out] == [2000, 2000, 1000]
    assert all(len(o) == 18 and o[10:] == [0] * 8 for o in out)


def test_sticks_need_pick_up_after_a_selection_change():
    c = RcBridgeCore(3, MAP)
    c.step(axes(), [])
    c.select(0)
    out = c.step(axes(thr=20000), [])                    # throttle 이 가운데가 아니면 neutral 을 보낸다
    assert out[0][:4] == [1500, 1500, 1500, 1500]
    out = c.step(axes(), [])                             # 한 번 가운데로 오면 live
    out = c.step(axes(thr=16384), [])
    assert out[0][2] == stick_pwm(16384 / 32767) and out[1][:4] == [1500] * 4
    c.select(1)
    out = c.step(axes(thr=16384), [])                    # 새로 선택했는데 stick 이 가운데가 아니면 다시 neutral
    assert out[1][:4] == [1500] * 4 and out[0][:4] == [1500] * 4


def test_all_mode_and_aux1_reach_the_attack_threshold():
    c = RcBridgeCore(3, MAP, cal={8: [-25000, 25000]})   # +-0.77 까지만 나오는 조종기 knob
    c.step(axes(), [])
    c.select("all")
    out = c.step(axes(aux1=25000), [])
    assert all(o[8] == 2000 for o in out)                # 모든 기체에서 aux1 = +1 > 0.9
    assert c.unsafe_start(axes(arm=HI), []) == [5] and c.unsafe_start(axes(), []) == []


def test_guided_setup_finds_the_moved_control_and_keeps_the_yaml(tmp_path):
    """rc_bridge --setup: 가장 많이 움직인 control(부호 붙은 axis, 없으면 button)을 고르되 이미 쓴 것은 빼고,
    channel 표와 device 줄만 다시 쓰고 주석과 PX4 parameter 는 남기는지 확인한다."""
    import os
    import shutil

    import yaml

    from ros2_pegasus_isaac.rc_bridge import _write_channels, pick_control
    rest, rb = [0] * 8, [0] * 4
    assert pick_control(rest, rb, [0, 0, 0, 30000, 0, 0, 0, 0], rb) == "a3"
    assert pick_control(rest, rb, [0, -32000, 0, 0, 0, 0, 0, 0], rb) == "-a1"
    assert pick_control(rest, rb, [0, 0, 0, 30000, 0, 0, 0, 0], rb, taken={"a3"}) is None
    assert pick_control(rest, rb, rest, [0, 1, 0, 0]) == "b1"
    assert pick_control(rest, rb, [500] * 8, rb) is None                 # noise 는 움직임이 아니다
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = tmp_path / "rc.yaml"
    shutil.copy(os.path.join(root, "config", "rc_bridge.yaml"), p)
    _write_channels(str(p), "/dev/input/js1", {1: "a3", 2: "-a1", 3: "a2", 4: "a0", 5: "b4", 6: "a5", 8: "a7"})
    y = yaml.safe_load(open(p))
    assert y["joystick"] == "/dev/input/js1" and y["channels"][2] == "-a1" and 9 not in y["channels"]
    assert y["px4_params"]["COM_RC_IN_MODE"] == 0 and "MEASURED" in open(p).read() and len(y["vehicles"]) == 3


def test_fs_i6x_measured_layout():
    """USB 로 잰 FS-i6X 배치: switch 는 button 쌍, SWC 는 b4/b5 로 3 단, stick 끝은 +-25337. 쉬는 자세는 안전하고
    switch 마다 PWM 이 나오며, 'auto' 는 일련번호로 조종기를 찾는지 확인한다."""
    import json
    import os

    from ros2_pegasus_isaac.rc_bridge import RcBridgeCore, _load_cfg, pick_control, vehicle_devices
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = _load_cfg(os.path.join(root, "config", "rc_bridge.yaml"))
    cal = json.load(open(os.path.join(root, "config", "rc_bridge_cal.json")))
    c = RcBridgeCore(1, cfg["channels"], cal)
    ax = [0, 0, -24661, 0, -25337, -25337]
    up = [1, 0, 1, 0, 1, 0, 1, 0] + [0] * 8                     # 모든 switch 위
    assert c.unsafe_start(ax, up) == []
    sticks, sw = c.physical(ax, up)
    assert sw == {5: 1000, 6: 1000, 7: 1000, 8: 1000} and sticks[2] < -0.95 and max(map(abs, sticks[:2])) < 0.01
    def sw_of(b):
        return c.physical(ax, b + [0] * 8)[1]
    assert sw_of([0, 1, 1, 0, 1, 0, 1, 0])[5] == 2000            # SWA 아래 = arm
    assert sw_of([1, 0, 0, 1, 1, 0, 1, 0])[6] == 2000            # SWB 아래 = offboard
    assert sw_of([1, 0, 1, 0, 0, 0, 1, 0])[7] == 1500            # SWC 가운데 = Position
    assert sw_of([1, 0, 1, 0, 0, 1, 1, 0])[7] == 2000            # SWC 아래 = Position Slow
    assert sw_of([1, 0, 1, 0, 1, 0, 0, 1])[8] == 2000            # SWD 아래 = kill
    assert c.unsafe_start(ax, [0, 1, 1, 0, 1, 0, 1, 0] + [0] * 8) == [5]
    stick_full = c.physical([25336, 25336, 25336, 25336, 0, 0], up)[0]
    assert all(x > 0.99 for x in stick_full)                     # +-0.77 조종기도 full deflection 에 닿는다
    # button switch 의 guided setup: 새로 눌린 button. SWC 는 released:pressed
    assert pick_control([0] * 6, up, [0] * 6, [0, 1, 1, 0, 1, 0, 1, 0] + [0] * 8) == "b1"
    assert pick_control([0] * 6, up, [0] * 6, [1, 0, 1, 0, 0, 1, 1, 0] + [0] * 8, three_pos=True) == "b4:b5"
    devs = vehicle_devices(cfg, "auto", 3)
    assert [lab for _, lab in devs] == ["2호기", "6호기", "7호기"] and all("by-id" in d for d, _ in devs)
    assert vehicle_devices(cfg, "auto", 1) == devs[:1]


def test_rc_override_packs_18_channels_with_mavlink2():
    """MAVLINK20 이 없으면 pymavlink 가 MAVLink 1 (8 channel) 을 불러 18 channel rc_channels_override_send 가
    TypeError 를 낸다. rc_bridge 가 pymavlink import 전에 MAVLink 2 를 켜는지 확인한다."""
    import os
    import subprocess
    import sys

    import pytest
    pytest.importorskip("pymavlink")
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {k: v for k, v in os.environ.items() if k != "MAVLINK20"}
    code = ("import ros2_pegasus_isaac.rc_bridge\n"
            "from pymavlink import mavutil\n"
            "m = mavutil.mavlink.MAVLink(None)\n"
            "msg = m.rc_channels_override_encode(1, 1, *([1500] * 4 + [1000] * 6 + [0] * 8))\n"
            "print(len(msg.pack(m)) > 0)\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "True", r.stderr[-500:]
