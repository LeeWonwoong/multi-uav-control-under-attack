"""곡률 연속 모서리를 가진 꺾은선 경로.  docs/reference/singleUAV_offboard_adp.py 의 Boustrophedon 구조를 옮겼다.

PolylinePath 는 원래 90 deg 로 고정된 모서리를 임의의 회전각으로 넓힌 것이고, Lawnmower (reference/lawnmower.py)
와 Waypoint 가 이 위에 만들어진다.  경로 방향 속도는 양 끝 C2 smootherstep ramp 를 따른다.
jerk 는 해석적 가속도의 중심차분 (h = 1e-3 s) 이다.  모서리 표를 보간하므로 닫힌 식이 없다.
"""
from __future__ import annotations

import math

import numpy as np

from .base import Trajectory, _ramp_profile, corner_table

JERK_FD_H = 1e-3   # s, jerk 중심차분 간격 (수치 상수, 튜닝 값 아님)


class PolylinePath(Trajectory):
    """시작점 기준 2-D 꼭짓점 (north, east) 을 지나는 경로.  climb 이 없으면 고도 유지."""
    name = "polyline"

    def __init__(self, points, speed, ramp, corner_r, blend, corner_speed=None, accel=1.0, corner_margin=0.6,
                 climb=0.0, climb_skip=0.0):
        super().__init__()
        self.wp = [np.asarray(p, dtype=float) for p in points]
        self.v = float(speed)
        self.ramp = float(ramp)
        self.R = float(corner_r)
        self.blend = float(blend)
        # corner_speed: 모서리에서 감속해 모서리 가속을 줄인다.
        # None 이면 양 끝 smootherstep ramp 만 있는 일정 속도.
        self.vc = None if corner_speed is None else float(corner_speed)
        self.a_long = float(accel)
        self.c_margin = float(corner_margin)
        # climb: 경로를 따라 호 길이에 비례해 `climb` m 올라간다.  처음과 마지막 `climb_skip` m (중심형 방 정사각형의
        # 진입 · 이탈 구간) 은 빼고, 상승의 시작과 끝은 1 m 에 걸쳐 C2 로 부드럽게 바꾼다
        self.climb = float(climb)
        self.c_skip = float(climb_skip)
        self._tabs = {}
        self._build()
        if self.vc is not None:
            self._build_profile()
        self.c_span = max(self.plen - 2.0 * self.c_skip, 1e-6)
        self.c_ramp = min(1.0, 0.5 * self.c_span)
        self.c_rate = self.climb / (self.c_span - self.c_ramp) if self.climb else 0.0

    def _table(self, turn):
        key = round(turn, 9)
        if key not in self._tabs:
            self._tabs[key] = corner_table(self.R, self.blend, turn)
        return self._tabs[key]

    # 참고 구현 Boustrophedon._build 을 옮김, 90 deg 고정 표 대신 모서리마다 회전각을 따로 둔다
    def _build(self):
        wp = self.wp
        prims, cur = [], wp[0].copy()
        last_d_out = 0.0
        for i in range(1, len(wp) - 1):
            din = wp[i] - wp[i - 1]; din = din / np.linalg.norm(din)
            dout = wp[i + 1] - wp[i]; dout = dout / np.linalg.norm(dout)
            cross = din[0] * dout[1] - din[1] * dout[0]
            turn = math.atan2(abs(cross), float(din @ dout))
            if turn < 1e-9:                         # 일직선: 모서리 없음
                continue
            if turn > math.pi - 1e-3:
                raise ValueError(f"waypoint {i}: reversal (turn {math.degrees(turn):.1f} deg) not supported")
            tab = self._table(turn)
            xe, ye = tab["x"][-1], tab["y"][-1]
            if abs(turn - math.pi / 2) < 1e-12:      # 90 deg 모서리: d = x_end
                d_in = d_out = tab["d"]
            else:
                d_in = xe - ye / math.tan(turn)
                d_out = ye / math.sin(turn)
            seg_len = float(np.linalg.norm(wp[i] - wp[i - 1]))
            if d_in + last_d_out > seg_len + 1e-9:
                raise ValueError(f"corner tangent distances ({last_d_out:.3f}+{d_in:.3f} m) do not fit segment "
                                 f"{i - 1}->{i} ({seg_len:.3f} m); reduce corner_r/blend")
            a0 = wp[i] - d_in * din
            seg = float(np.linalg.norm(a0 - cur))
            if seg > 1e-9:
                prims.append(("line", cur.copy(), din.copy(), seg))
            sgn = 1.0 if cross > 0 else -1.0
            e1, e2 = din.copy(), sgn * np.array([-din[1], din[0]])
            prims.append(("corner", a0.copy(), e1, e2, tab, tab["S"]))
            cur = wp[i] + d_out * dout
            last_d_out = d_out
        last = wp[-1] - cur
        seg = float(np.linalg.norm(last))
        if seg > 1e-9:
            prims.append(("line", cur.copy(), last / seg, seg))
        self.prims = prims
        self.plen = float(sum(p[-1] for p in prims))
        self.te = self.plen / self.v + self.ramp

    def _geom(self, sig):
        s_ = max(0.0, min(sig, self.plen))
        for p in self.prims:
            if s_ <= p[-1] or p is self.prims[-1]:
                break
            s_ -= p[-1]
        s_ = min(max(s_, 0.0), p[-1])
        if p[0] == "line":
            _, p0, dvec, _ = p
            return p0 + s_ * dvec, dvec.copy(), np.zeros(2)
        _, a0, e1, e2, tab, _ = p
        xl = np.interp(s_, tab["s"], tab["x"]); yl = np.interp(s_, tab["s"], tab["y"])
        psi = np.interp(s_, tab["s"], tab["psi"]); k = np.interp(s_, tab["s"], tab["k"])
        pos = a0 + xl * e1 + yl * e2
        T = math.cos(psi) * e1 + math.sin(psi) * e2
        N = -math.sin(psi) * e1 + math.cos(psi) * e2
        return pos, T, k * N

    def _build_profile(self):
        """경로 방향 속도 프로파일.  직선에서 speed, 모서리 (+- corner_margin) 에서 corner_speed, 양 끝에서 0.
        1. 호 길이 위에서 |dv/dt| <= accel 로 앞 · 뒤 두 번 훑는다 (v 연속, 양 끝 도달 시간 유한).
        2. 5 ms 시간 격자로 옮겨 0.15 s Gaussian 으로 평활한다 (양 끝 홀함수 확장으로 v = 0 유지, 가속도 연속).
           margin (0.6 m) 이 평활 폭보다 넓어 모서리 원호 위에서는 corner_speed 가 유지된다.
        3. s(t) 를 다시 적분하고 경로 길이에 맞춰 배율을 준다."""
        if not (0.0 < self.vc <= self.v) or self.a_long <= 0.0:
            raise ValueError(f"corner_speed must be in (0, speed] and accel > 0 (got {self.vc}, {self.a_long})")
        ds = 0.005
        S = np.arange(0.0, self.plen + ds, ds)
        S[-1] = self.plen
        vlim = np.full(len(S), self.v)
        s0 = 0.0
        for p in self.prims:
            if p[0] == "corner":
                vlim[(S >= s0 - self.c_margin) & (S <= s0 + p[-1] + self.c_margin)] = self.vc
            s0 += p[-1]
        v = vlim.copy()
        v[0] = v[-1] = 0.0
        d = np.diff(S)
        for i in range(1, len(S)):
            v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2.0 * self.a_long * d[i - 1]))
        for i in range(len(S) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * self.a_long * d[i]))
        T = np.r_[0.0, np.cumsum(d / np.maximum(0.5 * (v[1:] + v[:-1]), 1e-6))]
        dt = 0.005
        tg = np.arange(0.0, T[-1] + dt, dt)
        vt = np.interp(tg, T, v)
        sig = 0.15
        n = int(4 * sig / dt)
        k = np.exp(-0.5 * (np.arange(-n, n + 1) * dt / sig) ** 2)
        k /= k.sum()
        pad = np.r_[-vt[1:n + 1][::-1], vt, -vt[-n - 1:-1][::-1]]          # 홀함수 확장: 양 끝에서 v = 0 유지
        vt = np.convolve(pad, k, mode="same")[n:-n]
        vt[0] = vt[-1] = 0.0
        st = np.r_[0.0, np.cumsum(0.5 * (vt[1:] + vt[:-1]) * dt)]
        scale = self.plen / st[-1]                                          # 아주 작은 보정, 경로 길이를 정확히 맞춘다
        self._T, self._S, self._V = tg, st * scale, vt * scale
        self._A = np.gradient(self._V, dt)
        self.te = float(tg[-1])

    def _height(self, sig):
        """상승 높이 h(s) [m, 위로] 와 dh/ds, d2h/ds2.  climb 이 없으면 0."""
        x = sig - self.c_skip
        if not self.climb or x <= 0.0:
            return 0.0, 0.0, 0.0
        k, kd, S = _ramp_profile(x, self.c_ramp, self.c_span)
        return self.c_rate * S, self.c_rate * k, self.c_rate * kd

    def _with_climb(self, sig, sd, sdd, p, v, a):
        if not self.climb:
            return p, v, a
        h, hd, hdd = self._height(sig)
        p[2] -= h                                       # NED 에서 위쪽은 -z
        v[2] -= hd * sd
        a[2] -= hdd * sd * sd + hd * sdd
        return p, v, a

    def _pva(self, t):
        if self.vc is not None:                            # 모서리 감속 속도 프로파일
            tt = min(max(float(t), 0.0), self.te)
            sig = float(np.interp(tt, self._T, self._S))
            sd = float(np.interp(tt, self._T, self._V)) if t < self.te else 0.0
            sdd = float(np.interp(tt, self._T, self._A)) if t < self.te else 0.0
            xy, T, N = self._geom(sig)
            p = np.array([self.home[0] + xy[0], self.home[1] + xy[1], self.home[2]])
            v = np.array([T[0] * sd, T[1] * sd, 0.0])
            a = np.array([N[0] * sd * sd + T[0] * sdd, N[1] * sd * sd + T[1] * sdd, 0.0])
            return self._with_climb(sig, sd, sdd, p, v, a)
        k, kd, Sk = _ramp_profile(t, self.ramp, self.te)
        sig = self.v * Sk
        sd, sdd = self.v * k, self.v * kd
        xy, T, N = self._geom(sig)
        p = np.array([self.home[0] + xy[0], self.home[1] + xy[1], self.home[2]])
        v = np.array([T[0] * sd, T[1] * sd, 0.0])
        a = np.array([N[0] * sd * sd + T[0] * sdd, N[1] * sd * sd + T[1] * sdd, 0.0])
        return self._with_climb(sig, sd, sdd, p, v, a)

    def ref(self, t):
        p, v, a = self._pva(t)
        h = JERK_FD_H
        j = (self._pva(t + h)[2] - self._pva(max(t - h, 0.0))[2]) / (t + h - max(t - h, 0.0))
        return self._mk(t, p, v, a, j)

    def done(self, t):
        return t >= self.te

    def end_point(self):
        xy = self._geom(self.plen)[0]
        return np.array([self.home[0] + xy[0], self.home[1] + xy[1], self.home[2] - self.climb])

    def duration(self):
        return self.te


class Waypoint(PolylinePath):
    name = "waypoint"

    def __init__(self, cfg: dict):
        super().__init__(cfg["points"], cfg["speed"], cfg["ramp"], cfg["corner_r"], cfg["blend"],
                         corner_speed=cfg.get("corner_speed"), accel=cfg.get("accel", 1.0),
                         climb=cfg.get("climb", 0.0) or 0.0, climb_skip=cfg.get("climb_skip", 0.0) or 0.0)

    def describe(self):
        return (f"waypoint {len(self.wp)} points, {self.v:.2f} m/s"
                + (f" (corners {self.vc:.2f} m/s)" if self.vc is not None else "") + f", path {self.plen:.1f} m, {self.te:.0f} s")
