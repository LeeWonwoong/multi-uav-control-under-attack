"""Attitude reference builder: position 주기로 유지되는 계단꼴 Theta_d 에서 attitude 주기의 AttRef 를 만든다.

set_command(go) 는 position tick 에 부른다(Theta_d, F, thr 가 함께 바뀌고 position tick 사이에는 ZOH).
step(t, dt) 는 매 attitude tick 에 부르며, 같은 tick 에 둘 다 있으면 set_command 다음에 부른다.
  input_hold zoh: 미분기 입력 = 유지된 Theta_d
  input_hold foh: 미분기 입력 = 이전 Theta_d 에서 현재 Theta_d 로 공칭 position 주기 dt_pos = hold_ticks * dt_att
                  동안 선형 보간한 값. 즉 한 position 주기 늦은 ramp 다(docs/CMD_FILTER.md §2).
                  비율은 시간 기준이다: frac = clip((t - t_set) / dt_pos, 0, 1), t_set 은 set_command 뒤 첫 step()
                  시각(position tick 자체). attitude sample 이 흔들리거나 불규칙해도 ramp 는 곧게 나오고,
                  hold 가 길어지면(sample 공백) 새 값에서 포화한다.
                  hold_ticks = 1 (position 100 Hz) 이면 foh 는 순수한 1 tick 지연일 뿐이므로 zoh 를 쓴다(rate preset).
  z1_source filtered: AttRef.theta_d = z1.  raw: AttRef.theta_d = 유지된 Theta_d.
"""
from __future__ import annotations

import numpy as np

from common.frames import wrap_pi
from common.types import AttRef, GuidanceOut


class AttitudeRefBuilder:
    def __init__(self, deriv, cfg: dict, hold_ticks: int, dt_att: float | None = None):
        self.deriv = deriv
        self.hold = str(cfg.get("input_hold", "zoh"))
        if self.hold not in ("zoh", "foh"):
            raise ValueError(f"input_hold must be zoh|foh, got {self.hold!r}")
        self.z1_source = str(cfg.get("z1_source", "filtered"))
        if self.z1_source not in ("filtered", "raw"):
            raise ValueError(f"z1_source must be filtered|raw, got {self.z1_source!r}")
        self.wrap = np.asarray(cfg.get("wrap", [False, False, True]), dtype=bool)
        self.dt_clip = tuple(cfg.get("dt_clip", (0.005, 0.03)))
        self.n_hold = int(hold_ticks)
        if self.n_hold < 1:
            raise ValueError("hold_ticks must be >= 1")
        dt_att = float(cfg.get("dt_nominal", 0.01)) if dt_att is None else float(dt_att)
        self.dt_pos = self.n_hold * dt_att          # 공칭 position 주기 (foh ramp 길이)
        self.cur = None
        self.prev = None
        self.F = 0.0
        self.thr = 0.0
        self.t_set = None
        self._pending = False
        self.last = AttRef()

    def reset(self, theta0, dtheta0=None, F0: float = 0.0, thr0: float = 0.0):
        th = np.asarray(theta0, dtype=float).copy()
        self.cur, self.prev = th.copy(), th.copy()
        self.F, self.thr = float(F0), float(thr0)
        self.t_set = None
        self._pending = False
        self.deriv.reset(th, dtheta0)

    def set_command(self, go: GuidanceOut):
        th = np.asarray(go.theta_d, dtype=float)
        if self.cur is None:
            self.cur = th.copy()
            self.prev = th.copy()
        else:
            self.prev = self.cur
            self.cur = th.copy()
        self.F, self.thr = float(go.F), float(go.thr)
        self._pending = True                        # t_set 은 다음 step() (같은 tick) 의 시각

    def _input(self, t: float | None = None):
        if self.hold == "zoh" or self.prev is None or self.t_set is None:
            return self.cur.copy()
        tt = self.t_set if t is None else float(t)
        frac = float(np.clip((tt - self.t_set) / self.dt_pos, 0.0, 1.0))
        d = self.cur - self.prev
        d = np.where(self.wrap, wrap_pi(d), d)
        v = self.prev + frac * d
        return np.where(self.wrap, wrap_pi(v), v)

    def step(self, t: float, dt: float) -> AttRef:
        if self.cur is None:
            raise RuntimeError("AttitudeRefBuilder.step before set_command/reset")
        if self._pending:
            self.t_set = float(t)
            self._pending = False
        dt = float(np.clip(dt, self.dt_clip[0], self.dt_clip[1]))
        v = self._input(t)
        z1, z2, z2dot = self.deriv.update(v, dt)
        th = z1 if self.z1_source == "filtered" else self.cur
        self.last = AttRef(t=float(t), theta_d=np.asarray(th, float).copy(), dtheta_d=np.asarray(z2, float),
                           ddtheta_d=np.asarray(z2dot, float), F=self.F, thr=self.thr,
                           theta_d_raw=self.cur.copy(), z1=np.asarray(z1, float).copy())
        return self.last
