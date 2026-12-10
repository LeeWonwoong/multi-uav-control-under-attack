"""실제 RC 조종기(USB joystick)로 Isaac SITL 기체 N 대를 실기와 같은 방식으로 날린다.

    python3 -m ros2_pegasus_isaac.rc_bridge --setup            # 안내형 설정: 묻는 대로 움직이면 채널 표를 쓴다
    python3 -m ros2_pegasus_isaac.rc_bridge --probe [--dev /dev/input/js1]   # 어느 axis / button 이 무엇인지 (어느 device 인지)
    python3 -m ros2_pegasus_isaac.rc_bridge --cal              # 모든 stick 과 switch 를 양 끝까지 움직인 뒤 q
    python3 -m ros2_pegasus_isaac.rc_bridge --n 3              # 비행: 1..N 기체 선택, 0 전체, space 선택 해제, q 종료
    python3 -m ros2_pegasus_isaac.rc_bridge --js auto --n 3    # 실기처럼 기체마다 조종기 하나
                                                               # (yaml 의 'vehicles' = 조종기별 USB serial)

경로 (PX4 v1.16.2 코드 기준): 각 instance 의 API link (UDP 14580+i, target system i+1) 로 보낸 MAVLink RC_CHANNELS_OVERRIDE 를
PX4 가 input_rc -> rc_update (RC_MAP_*, RCx_*) -> manual_control_setpoint / manual_control_switches 로 바꾼다.
실기 수신기와 같은 code path 이므로 arm (SWA), OFFBOARD (SWB), mode slot (SWC), kill (SWD), aux1 (attack 스위치,
attack.rc.source rc), RC-loss failsafe 가 실기 FC 와 같게 동작한다.
MANUAL_CONTROL (--proto manual) 은 쓰지 않는다. PX4 는 SOURCE_RC 일 때만 switch 를 처리한다 (ManualControl.cpp).

필요한 PX4 SITL parameter (config/rc_bridge.yaml px4_params; scripts/run_isaac_swarm.py --pilot human 이 설정한다):
  COM_RC_IN_MODE 0 (3 은 안 된다). SITL 에서 rcS 는 PX4_PARAM_* override 뒤에 기본값을 1 로 두고, 펌웨어 기본값 3 으로의
  'param set' 은 건너뛴다. 그래서 3 이 소리 없이 1 (joystick 전용) 이 되어 RC_CHANNELS_OVERRIDE 가 무시된다.
  RC_CHAN_CNT > 0: 기본값 0 이면 rc_update 가 입력을 invalid 로 본다. RC_MAP_* 는 실기 FC 와 같게 둔다.

기체별 latch: 조종기 하나로 여러 기체를 날린다. 조종기의 switch 변화는 선택된 기체에만 쓴다. 나머지 기체는 마지막 switch 값과
중립 stick (throttle 1500 = Position mode 에서 고도 유지) 을 50 Hz 로 계속 받으므로 RC 를 잃지도 않고 switch edge 도 보지 않는다.
선택을 바꾼 뒤에는 네 stick 이 모두 가운데 근처로 돌아온 다음에야 stick 을 보낸다 ("pick-up"). 공중에서 throttle 이 튀지 않게 한다.
종료하거나 조종기를 뽑으면 stream 이 멈추고, PX4 는 실기와 똑같이 RC loss (NAV_RCL_ACT) 로 처리한다.
핵심 로직 (RcBridgeCore) 은 socket 과 device 를 쓰지 않는다 (tests/test_rc_bridge.py).
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
# 18 channel RC_CHANNELS_OVERRIDE 는 MAVLink 2 다. 이 값이 없으면 pymavlink 가 MAVLink 1 정의(8 channel)를 읽어
# rc_channels_override_send(...) 가 "takes from 11 to 12 positional arguments" 예외를 낸다.
# pymavlink 를 import 하기 전에 설정해야 한다 (아래 함수 안에서 import 한다).
os.environ.setdefault("MAVLINK20", "1")

STICK_CH = (1, 2, 3, 4)            # roll, pitch, throttle, yaw
SWITCH_CH = (5, 6, 7, 8, 9, 10)    # arm, offboard, mode (3-pos), kill, aux1, aux2
OFF = 1000


def quantize(v: float) -> int:
    """[-1, 1] 의 switch 또는 knob 값 -> 1000 / 1500 / 2000 (+-0.77 까지만 나오는 조종기도 aux1 > 0.9 에 닿는다)."""
    return 1000 if v < -0.33 else (2000 if v > 0.33 else 1500)


def stick_pwm(v: float) -> int:
    return int(round(1500 + 500 * max(-1.0, min(1.0, float(v)))))


class RcBridgeCore:
    """channels: {ch: 'a3' | '-a1' | 'b2'} (axis index, 반전 axis, button). cal: {axis: [lo, hi]} raw 끝값."""

    def __init__(self, n: int, channels: dict, cal: dict | None = None):
        self.n = int(n)
        self.map = {int(k): str(v) for k, v in channels.items()}
        missing = [c for c in STICK_CH + (5, 6, 8) if c not in self.map]
        if missing:
            raise ValueError(f"rc_bridge channels {missing} are not mapped (run --probe, fill config/rc_bridge.yaml)")
        self.cal = {int(k): v for k, v in (cal or {}).items()}
        # 기체별 초기값: switch 는 OFF, mode slot 1500 (실기 FC 의 COM_FLTMODE4 = Position)
        self.latch = [{5: OFF, 6: OFF, 7: 1500, 8: OFF, 9: OFF, 10: OFF} for _ in range(self.n)]
        self.sel = None                # None (선택 없음), 기체 index, 또는 'all'
        self.picked = False
        self.prev = None               # 앞 step 의 실제 switch 값

    # ---- 조종기 읽기
    def axis(self, axes, i: int) -> float:
        raw = float(axes[i]) if i < len(axes) else 0.0
        lo, hi = self.cal.get(i, (-32767.0, 32767.0))
        mid, half = 0.5 * (lo + hi), max(0.5 * (hi - lo), 1.0)
        return max(-1.0, min(1.0, (raw - mid) / half))

    def value(self, axes, buttons, src: str) -> float:
        inv = src.startswith("-")
        s = src.lstrip("-")
        if s.startswith("a"):
            v = self.axis(axes, int(s[1:]))
        elif s.startswith("b") and ":" in s:          # 'b4:b5' = 3단 switch 를 button 두 개로 읽는다 (FS-i6X USB):
            lo, hi = (int(x.lstrip("b")) for x in s.split(":"))   # lo 눌림 -1, 둘 다 아님 0, hi 눌림 +1
            v = (1.0 if (hi < len(buttons) and buttons[hi]) else 0.0) - (1.0 if (lo < len(buttons) and buttons[lo]) else 0.0)
        elif s.startswith("b"):
            b = int(s[1:])
            v = 1.0 if (b < len(buttons) and buttons[b]) else -1.0
        else:
            raise ValueError(f"rc_bridge source {src!r}: use a<i>, -a<i>, b<i> or b<i>:b<j>")
        return -v if inv else v

    def physical(self, axes, buttons):
        sticks = [self.value(axes, buttons, self.map[c]) for c in STICK_CH]
        sw = {c: quantize(self.value(axes, buttons, self.map[c])) for c in SWITCH_CH if c in self.map}
        return sticks, sw

    def unsafe_start(self, axes, buttons) -> list:
        """bridge 가 송신을 시작하기 전에 OFF 여야 하는 switch (조종기의 switch 경고와 같은 역할)."""
        _, sw = self.physical(axes, buttons)
        return [c for c in (5, 6, 8) if sw.get(c, OFF) != OFF]

    # ---- 기체 선택
    def select(self, which):
        if which is not None and which != "all" and not 0 <= int(which) < self.n:
            raise ValueError(f"no vehicle {which}")
        self.sel = which if which in (None, "all") else int(which)
        self.picked = False

    def targets(self):
        if self.sel is None:
            return []
        return list(range(self.n)) if self.sel == "all" else [self.sel]

    # ---- 50 Hz step 한 번 -> 기체별 18 channel 값 (RC_CHANNELS_OVERRIDE; 0 = 쓰지 않는 channel)
    def step(self, axes, buttons):
        sticks, sw = self.physical(axes, buttons)
        changed = {c: v for c, v in sw.items() if self.prev is None or self.prev.get(c) != v}
        first = self.prev is None
        self.prev = sw
        tg = self.targets()
        if not first:                                   # 첫 읽기는 기준값만 잡는다
            for k in tg:
                self.latch[k].update(changed)
        if tg and not self.picked and all(abs(x) < 0.1 for x in sticks):
            self.picked = True                          # 선택을 바꾼 뒤 stick 이 한 번 가운데로 돌아왔다
        out = []
        for k in range(self.n):
            st = [stick_pwm(x) for x in sticks] if (k in tg and self.picked) else [1500, 1500, 1500, 1500]
            out.append(st + [self.latch[k][c] for c in SWITCH_CH] + [0] * 8)
        return out


# ---------------------------------------------------------------- device (시험에서는 쓰지 않음)
JS_EVENT = struct.Struct("<IhBB")            # time ms, value, type, number (linux/joystick.h)


class Joystick:
    def __init__(self, dev: str):
        self.fd = os.open(dev, os.O_RDONLY | os.O_NONBLOCK)
        self.axes, self.buttons = [0] * 16, [0] * 32

    def poll(self) -> bool:
        """쌓인 event 를 모두 읽는다. device 가 사라졌으면 False."""
        while True:
            try:
                data = os.read(self.fd, JS_EVENT.size)
            except BlockingIOError:
                return True
            except OSError:
                return False
            if len(data) < JS_EVENT.size:
                return True
            _, value, typ, num = JS_EVENT.unpack(data)
            typ &= ~0x80                              # JS_EVENT_INIT
            if typ == 0x02 and num < len(self.axes):
                self.axes[num] = value
            elif typ == 0x01 and num < len(self.buttons):
                self.buttons[num] = value


# ---------------------------------------------------------------- 안내형 설정 (yaml 을 손으로 고치지 않는다)
SETUP = (   # channel, 조작부, +1 (PWM 2000) 이 되는 끝
    (1, "롤 (오른쪽 스틱 좌우)", "오른쪽 끝"),
    (2, "피치 (오른쪽 스틱 앞뒤)", "앞(위) 끝"),
    (3, "스로틀 (왼쪽 스틱 위아래)", "위 끝"),
    (4, "요 (왼쪽 스틱 좌우)", "오른쪽 끝"),
    (5, "SWA 시동 스위치", "시동(ARM) 쪽"),
    (6, "SWB OFFBOARD 스위치", "OFFBOARD 켬 쪽"),
    (7, "SWC 모드 3단 스위치", "맨 아래 (Position Slow 쪽; 가운데 = Position, 위 = Altitude)"),
    (8, "SWD kill 스위치", "kill 쪽"),
    (9, "VRA 다이얼 (공격 스위치 aux1)", "오른쪽 끝"),
    (10, "VRB 다이얼 (aux2)", "오른쪽 끝"),
)


def pick_control(rest_axes, rest_buttons, axes, buttons, taken=(), three_pos=False):
    """rest snapshot 에서 움직인 조작부: 'a<i>' (+: 요청한 끝에서 값이 커짐), '-a<i>', 'b<i>' (눌린 button. FS-i6X 의
    switch 는 button 쌍이다), 'b<i>:b<j>' (three_pos: 떼진 것:눌린 것). 충분히 움직인 것이 없으면 None
    (axis 는 반 범위의 30 % 넘게, button 은 상태가 바뀌어야 한다)."""
    best, d_best = None, 0.3 * 32767
    for i, (r, v) in enumerate(zip(rest_axes, axes)):
        if f"a{i}" in taken:
            continue
        d = float(v) - float(r)
        if abs(d) > d_best:
            best, d_best = (f"a{i}" if d > 0 else f"-a{i}"), abs(d)
    if best is not None:
        return best
    pressed = [i for i, (r, v) in enumerate(zip(rest_buttons, buttons)) if v and not r and f"b{i}" not in taken]
    released = [i for i, (r, v) in enumerate(zip(rest_buttons, buttons)) if r and not v and f"b{i}" not in taken]
    if pressed:
        return f"b{released[0]}:b{pressed[0]}" if (three_pos and released) else f"b{pressed[0]}"
    if released:
        return f"-b{released[0]}"
    return None


def _write_channels(path: str, dev: str, channels: dict):
    """rc_bridge.yaml 의 joystick 줄과 channels 블록만 바꾸고 주석과 PX4 블록은 그대로 둔다."""
    import re
    txt = open(path, encoding="utf-8").read()
    block = "channels:\n" + "".join(f"  {c}: {channels[c]}\n" for c in sorted(channels))
    txt = re.sub(r"^channels:\n(?:  [0-9]+: [^\n]*\n)+", block, txt, count=1, flags=re.M)
    txt = re.sub(r"^joystick: [^\n]*$", f"joystick: {dev}", txt, count=1, flags=re.M)
    open(path, "w", encoding="utf-8").write(txt)


def _setup(js, dev: str, cfg_path: str, cal_path: str) -> int:
    def settle(t=0.6):
        t0 = time.time()
        while time.time() - t0 < t:
            js.poll(); time.sleep(0.02)
        return list(js.axes), list(js.buttons)
    print("조종기 설정.  스틱은 모두 가운데, 스위치는 모두 꺼짐(위)에 두고 Enter.", flush=True)
    input()
    chans, lo, hi = {}, {}, {}
    for ch, what, end in SETUP:
        ra, rb = settle()
        print(f"\nCH{ch} {what}: '{end}' 으로 움직이고 그대로 잡고 있다가 Enter  (없으면 s + Enter 로 건너뛰기)", flush=True)
        if input().strip().lower() == "s":
            continue
        a_, b_ = settle(0.3)
        got = pick_control(ra, rb, a_, b_, taken=set(c.lstrip("-") for c in chans.values()), three_pos=(ch == 7))
        if got is None:
            print("  움직임이 안 보인다 -> 건너뜀 (나중에 --setup 을 다시)", flush=True)
            continue
        chans[ch] = got
        print(f"  CH{ch} = {got}", flush=True)
        print("  제자리로 돌려 놓고 Enter", flush=True)
        input()
    missing = [c for c in (1, 2, 3, 4, 5, 6, 8) if c not in chans]
    if missing:
        print(f"필수 채널이 비었다 {missing}: 저장하지 않는다.  --setup 을 다시", flush=True)
        return 1
    print("\n끝값 재기: 모든 스틱과 다이얼을 양 끝까지 몇 번 돌리고 Enter", flush=True)
    t0, done = time.time(), False
    import select
    while not done:
        js.poll()
        for i, v in enumerate(js.axes):
            lo[i], hi[i] = min(lo.get(i, v), v), max(hi.get(i, v), v)
        done = bool(select.select([sys.stdin], [], [], 0.02)[0]) and sys.stdin.readline() is not None
    _write_channels(cfg_path, dev, chans)
    json.dump({i: [lo[i], hi[i]] for i in lo if hi[i] - lo[i] > 1000}, open(cal_path, "w"), indent=1)
    print(f"저장: {cfg_path} 의 채널 표 {chans}, 끝값 {cal_path}", flush=True)
    return 0


def _load_cfg(path):
    import yaml
    return yaml.safe_load(open(path, encoding="utf-8"))


def _mode_name(custom_mode: int) -> str:
    main = (int(custom_mode) >> 16) & 0xFF
    return {1: "MANUAL", 2: "ALTCTL", 3: "POSCTL", 4: "AUTO", 5: "ACRO", 6: "OFFBOARD", 7: "STAB"}.get(main, f"m{main}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "rc_bridge.yaml"))
    ap.add_argument("--n", type=int, default=3, help="SITL 기체 수 (instance 0..n-1)")
    ap.add_argument("--probe", action="store_true", help="움직이는 대로 axis 와 button 값을 출력한다")
    ap.add_argument("--cal", action="store_true", help="모든 axis 의 끝값을 calibration 파일에 기록한다")
    ap.add_argument("--js", default="", help="쉼표로 구분한 joystick device 목록, 기체마다 조종기 하나 (k 번째 -> UAV k). "
                    "'auto' = yaml 의 'vehicles' 목록 (조종기별 USB serial) 의 앞 --n 개")
    ap.add_argument("--setup", action="store_true", help="안내형 설정: 묻는 대로 움직이면 채널 표와 끝값을 쓴다")
    ap.add_argument("--dev", default=None, help="--setup / --probe / --cal 에 쓸 joystick device (기본: yaml 값)")
    a = ap.parse_args(argv)
    cfg = _load_cfg(a.config)
    cal_path = os.path.join(ROOT, cfg.get("calibration", "config/rc_bridge_cal.json"))
    if a.js and not (a.setup or a.probe or a.cal):
        return _fly_per_vehicle(a, cfg, cal_path)
    dev = a.dev or cfg.get("joystick", "/dev/input/js0")
    if not os.path.exists(dev):
        print(f"[rc_bridge] {dev} 가 없다: 조종기를 USB(조이스틱 모드)로 꽂았는지, ls /dev/input/js*", file=sys.stderr)
        return 2
    js = Joystick(dev)
    cal_path = os.path.join(ROOT, cfg.get("calibration", "config/rc_bridge_cal.json"))
    if a.setup:
        return _setup(js, dev, a.config, cal_path)
    if a.probe or a.cal:
        lo, hi = {}, {}
        print("move every stick / switch; Ctrl-C to stop", flush=True)
        try:
            while True:
                if not js.poll():
                    print("joystick gone"); return 1
                for i, v in enumerate(js.axes):
                    lo[i], hi[i] = min(lo.get(i, v), v), max(hi.get(i, v), v)
                print("\r" + " ".join(f"a{i}:{v:+6d}" for i, v in enumerate(js.axes[:12]))
                      + "  " + "".join(f"b{i}" if b else "." for i, b in enumerate(js.buttons[:12])), end="", flush=True)
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        if a.cal:
            json.dump({i: [lo[i], hi[i]] for i in lo if hi[i] - lo[i] > 1000}, open(cal_path, "w"), indent=1)
            print(f"\ncalibration written to {cal_path}")
        return 0
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    core = RcBridgeCore(a.n, cfg["channels"], cal)
    js.poll()
    bad = core.unsafe_start(js.axes, js.buttons)
    if bad:
        print(f"REFUSED: switch channel(s) {bad} not OFF (arm 5, offboard 6, kill 8). Put them OFF and start again.")
        return 2
    from pymavlink import mavutil
    links = [mavutil.mavlink_connection(f"udpout:127.0.0.1:{14580 + k}", source_system=255, source_component=190)
             for k in range(a.n)]
    status = [{"armed": None, "mode": "-"} for _ in range(a.n)]
    import select
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    print(f"rc_bridge: {a.n} vehicles on UDP 14580..{14580 + a.n - 1}.  1..{a.n} select, 0 all, space none, q quit "
          f"(quit = RC loss on every vehicle)", flush=True)
    t_next, t_show = time.monotonic(), 0.0
    try:
        while True:
            if select.select([sys.stdin], [], [], 0)[0]:
                ch = sys.stdin.read(1)
                if ch == "q":
                    break
                if ch == " ":
                    core.select(None)
                elif ch == "0":
                    core.select("all")
                elif ch.isdigit() and 1 <= int(ch) <= a.n:
                    core.select(int(ch) - 1)
            if not js.poll():
                print("\ntransmitter unplugged: stream stopped (PX4 RC loss failsafe, as in the field)")
                break
            for k, chans in enumerate(core.step(js.axes, js.buttons)):
                links[k].mav.rc_channels_override_send(k + 1, 1, *chans)
                m = links[k].recv_match(type="HEARTBEAT", blocking=False)
                if m is not None:
                    status[k] = {"armed": bool(m.base_mode & 128), "mode": _mode_name(m.custom_mode)}
            now = time.monotonic()
            if now - t_show > 0.5:
                t_show = now
                sel = "none" if core.sel is None else ("all" if core.sel == "all" else f"UAV {core.sel + 1}")
                print("\r" + f"selected {sel:6s} sticks {'live' if core.picked else 'centre them'}  "
                      + "  ".join(f"{k + 1}:{'ARM' if s['armed'] else 'dis'}/{s['mode']}" for k, s in enumerate(status)),
                      end="", flush=True)
            t_next += 0.02
            time.sleep(max(0.0, t_next - time.monotonic()))
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()
    return 0


def vehicle_devices(cfg: dict, js: str, n: int):
    """--js 'auto' 면 yaml 의 vehicles (앞 n 개) 를 (device, label) 로, 아니면 쉼표 목록에 UAV k 이름을 붙인다."""
    if js == "auto":
        v = cfg.get("vehicles") or []
        if len(v) < n:
            raise ValueError(f"config/rc_bridge.yaml 'vehicles' lists {len(v)} transmitters, --n {n} asked")
        return [(str(x["dev"]), str(x.get("label", f"UAV {k + 1}"))) for k, x in enumerate(v[:n])]
    return [(d, f"UAV {k + 1}") for k, d in enumerate(x for x in js.split(",") if x)]


def _fly_per_vehicle(a, cfg, cal_path) -> int:
    """기체마다 조종기 하나 (--js): 조종기 k 는 UAV k 만 날리고, 선택 없이 항상 live 다 (실기와 같음)."""
    devs = vehicle_devices(cfg, a.js, a.n)
    off = [f"UAV {k + 1} ({lab})" for k, (d, lab) in enumerate(devs) if not os.path.exists(d)]
    if off:
        print(f"[rc_bridge] 조종기가 꺼져 있거나 USB 가 빠졌다: {', '.join(off)}.  켜고 다시 (ls /dev/input/by-id/*joystick)",
              file=sys.stderr)
        return 2
    cal = json.load(open(cal_path)) if os.path.exists(cal_path) else None
    sticks, cores = [Joystick(d) for d, _ in devs], []
    time.sleep(0.2)                                # device 마다 초기 상태 event 가 들어오기를 기다린다
    for k, j in enumerate(sticks):
        c = RcBridgeCore(1, cfg["channels"], cal)
        j.poll()
        bad = c.unsafe_start(j.axes, j.buttons)
        if bad:
            print(f"REFUSED: UAV {k + 1} ({devs[k][1]}) 조종기의 스위치 {bad} 가 켜져 있다 (시동 5, OFFBOARD 6, kill 8). 모두 위로 하고 다시.")
            return 2
        c.select(0)
        cores.append(c)
    return _run_many(len(sticks), sticks, cores, [lab for _, lab in devs])


def _run_many(n, sticks, cores, labels=None) -> int:
    """기체마다 조종기 하나 (--js): 조종기 k 는 UAV k 만 움직인다. 하나를 뽑으면 그 기체만 RC loss."""
    from pymavlink import mavutil
    links = [mavutil.mavlink_connection(f"udpout:127.0.0.1:{14580 + k}", source_system=255, source_component=190)
             for k in range(n)]
    alive = [True] * n
    labels = labels or [f"UAV {k + 1}" for k in range(n)]
    status = [{"armed": None, "mode": "-"} for _ in range(n)]
    print(f"rc_bridge: {n} transmitters -> " + ", ".join(f"UAV {k + 1} = {labels[k]}" for k in range(n))
          + f" (UDP 14580..{14580 + n - 1}); Ctrl-C quits (= RC loss)", flush=True)
    t_next, t_show = time.monotonic(), 0.0
    try:
        while any(alive):
            for k in range(n):
                if not alive[k]:
                    continue
                if not sticks[k].poll():
                    alive[k] = False
                    print(f"\ntransmitter {k + 1} unplugged: UAV {k + 1} gets no RC (PX4 RC loss failsafe)")
                    continue
                chans = cores[k].step(sticks[k].axes, sticks[k].buttons)[0]
                links[k].mav.rc_channels_override_send(k + 1, 1, *chans)
                m = links[k].recv_match(type="HEARTBEAT", blocking=False)
                if m is not None:
                    status[k] = {"armed": bool(m.base_mode & 128), "mode": _mode_name(m.custom_mode)}
            now = time.monotonic()
            if now - t_show > 0.5:
                t_show = now
                print("\r" + "  ".join(f"{k + 1}:{'ARM' if s['armed'] else 'dis'}/{s['mode']}"
                                       f"{'' if not alive[k] else ('' if cores[k].picked else ' (스로틀 가운데로)')}"
                                       for k, s in enumerate(status)) + "   ", end="", flush=True)
            t_next += 0.02
            time.sleep(max(0.0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
