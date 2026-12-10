"""실기용 스위치 attack (attack.trigger: rc).

조종기 스위치가 attack 을 연다. /fmu/out/manual_control_setpoint 의 aux1 이 0.9 보다 크고, 최근 0.5 s 안에 읽었고,
RC 가 살아 있을 때만 열린다. 어느 물리 스위치(SWA, VRA, ...)인지는 FC 의 RC_MAP_AUX1 로 정한다
(attack.rc.channel 로 AUX2..6 도 쓸 수 있다).

규칙 (안전한 쪽은 언제나 "닫힘", w = 0):
  - 스위치 켬은 자체 position controller 가 추적 중일 때 본 상승 에지(off 에서 on)만 센다. 추적 시작 때 이미 켜져
    있던 스위치나, stale / RC 끊김 뒤에 다시 켜진 값은 껐다 다시 켤 때까지 무시한다.
  - 스위치 켬 한 번이 attack 한 번이다. window 는 [t_on, t_on + rc.max_s] 이고 ramp-in 은 attack.window.ramp 를 쓴다.
    profile 시각은 t_on 부터 잰다 (sine 은 위상 0 에서 시작, game attack w = L e 는 되먹임이라 시각이 없다).
  - 스위치 끔, 추적 끝, safety trip, stale 값 (> rc.timeout_s), RC 끊김 (valid false) 이면 ramp-out 없이 바로 w = 0.
  - rc.max_s 가 지나면 스위치를 껐다 켤 때까지 attack 은 0 이다.
이 trigger 에서는 profile 의 attack.window t0/t1 을 쓰지 않는다.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .injector import AttackInjector
from .profiles import Window

TRIGGERS = ("window", "rc")
CLOSED = math.inf


class RcSwitch:
    """/fmu/out/manual_control_setpoint 의 aux 채널 하나의 마지막 값 (PX4Link.subscribe_rc_switch 가 채운다)."""

    def __init__(self, channel: str = "aux1", threshold: float = 0.9, timeout_s: float = 0.5, now_fn=time.monotonic,
                 on_change=None):
        if channel not in tuple(f"aux{i}" for i in range(1, 7)):
            raise ValueError(f"attack.rc.channel must be aux1..aux6, got {channel!r}")
        self.channel, self.threshold, self.timeout_s = channel, float(threshold), float(timeout_s)
        self.now_fn = now_fn
        self.on_change = on_change              # 메시지에서 state() 가 바뀌면 callback(state) 호출 (log 용)
        self.value = None
        self.valid = False
        self.t = -math.inf
        self.n = 0
        self._last_state = None

    def update(self, msg):
        ok = bool(getattr(msg, "valid", True))           # RC 신호가 끊기면 PX4 가 valid 를 false 로 둔다
        self.valid = ok
        self.value = float(getattr(msg, self.channel)) if ok else None
        self.t = self.now_fn()
        self.n += 1
        s = self.state()
        if s != self._last_state and self.on_change is not None:
            self.on_change(s)
        self._last_state = s

    def state(self):
        """True (on), False (off), None (모름: 메시지 없음, stale, RC 끊김)."""
        if not self.valid or self.value is None or self.now_fn() - self.t >= self.timeout_s:
            return None
        return self.value > self.threshold


class GroundSwitch:
    """RC 대신 지상국에 있는 운용자 attack 스위치 (attack.rc.source: ground, swarm_ground.py 의 키 'a',
    명령 'atk_on <seq>' / 'atk_off <seq>'). RcSwitch 와 인터페이스가 같아 GatedInjector 가 같은 규칙을 쓴다
    (추적 중 off 에서 on 이면 최대 rc.max_s 의 attack 한 번, off 면 바로 0).
    지상국은 명령을 2 s 동안 되풀이해 보내므로 가장 새 seq 만 받는다. 'off' 뒤에 옛 'on' 이 다시 들어오면 안 된다."""
    channel = "ground"

    def __init__(self, on_change=None):
        self.on_change = on_change
        self.valid = True
        self.value = 0.0
        self.n = 0
        self.seq = -1
        self._on = False

    def set(self, on: bool, seq: int) -> bool:
        if int(seq) <= self.seq:
            return False
        self.seq = int(seq)
        self.n += 1
        changed = bool(on) != self._on
        self._on = bool(on)
        self.value = 1.0 if self._on else 0.0
        if changed and self.on_change is not None:
            self.on_change(self._on)
        return True

    def state(self):
        return self._on


class GatedInjector(AttackInjector):
    """attack.window t0/t1 대신 조종사 스위치가 window 를 여는 AttackInjector."""

    def __init__(self, cfg_attack: dict, controller=None, seed=None, gate=None, say=None):
        super().__init__(cfg_attack, controller, seed)
        if gate is None:
            raise ValueError("attack.trigger rc needs the RC switch of a sitl/field node (no switch in the numpy sim)")
        rc = cfg_attack.get("rc") or {}
        self.max_s = float(rc.get("max_s", 20.0))
        if not self.max_s > 0.0:
            raise ValueError(f"attack.rc.max_s must be > 0, got {self.max_s}")
        self.ramp = float(cfg_attack["window"]["ramp"])
        self.gain = float(cfg_attack.get("gain", 1.0))
        self.gate = gate                     # () -> (스위치 True/False/None, 허용 bool, 불허 이유 str)
        self.say = say or (lambda level, msg: None)
        self.window = Window(CLOSED, CLOSED, self.ramp, self.gain)
        self.active = False
        self.events = []                     # 스위치 켬마다 {"t_on", "t_off", "why"} (t = trajectory 시각)
        self._sw_prev = None
        self._ignored_once = False

    def _start(self, t):
        self.window = Window(t, t + self.max_s, self.ramp, self.gain)
        self.active = True
        self.events.append({"t_on": float(t), "t_off": None, "why": ""})
        self.say("warn", f"attack ON (switch): {self.cfg.get('profile')} from t_traj {t:.1f} s, at most {self.max_s:g} s")

    def _end(self, t, why):
        if self.events and self.events[-1]["t_off"] is None:
            self.events[-1].update(t_off=float(t), why=why)
        self.say("warn", f"attack OFF: {why} (after {t - self.window.t0:.1f} s)")
        self.active = False
        self.window = Window(CLOSED, CLOSED, self.ramp, self.gain)

    def w_at(self, t: float, st=None, w_opt=None):
        if not self.enabled:
            return np.zeros(3), False
        sw, ok, why = self.gate()
        edge = sw is True and self._sw_prev is False
        self._sw_prev = sw
        if self.active and sw is not True:
            self._end(t, "switch off" if sw is False else "switch reading stale or RC lost")
        elif self.active and not ok:
            self._end(t, why or "not tracking")
        elif self.active and t > self.window.t1:
            self._end(t, f"{self.max_s:g} s limit (turn the switch off and on for another)")
        if edge and not self.active:
            if ok:
                self._start(t)
            elif not self._ignored_once:
                self._ignored_once = True
                self.say("warn", f"attack switch on ignored ({why or 'not tracking'}): turn it off and on while tracking")
        if not self.active:
            return np.zeros(3), False
        return super().w_at(t, st, w_opt)


def make_injector(cfg_attack: dict, controller=None, seed=None, gate=None, say=None) -> AttackInjector:
    """attack.trigger 'window' (기본, profile 의 t0/t1) 또는 'rc' (조종사 스위치, sitl/field node 전용)."""
    trig = str(cfg_attack.get("trigger", "window"))
    if trig not in TRIGGERS:
        raise ValueError(f"attack.trigger must be one of {TRIGGERS}, got {trig!r}")
    if trig == "rc":
        return GatedInjector(cfg_attack, controller, seed, gate=gate, say=say)
    return AttackInjector(cfg_attack, controller, seed)
