"""안전 한계와 검사. 참고 구현 docs/reference/singleUAV_offboard_adp.py 의 Safety (가속도 · torque clip, 자세 오차) 에
NaN, 비행 범위, position / attitude / rate sample 나이 검사를 더했다."""
from __future__ import annotations

import math

import numpy as np


class Safety:
    def __init__(self, pos_cfg: dict, att_cfg: dict, node_cfg: dict):
        self.acc_limit = float(pos_cfg["limits"]["acc_max"])
        self.tq_lim = np.asarray(att_cfg["limits"]["tau_body_max"], dtype=float)
        s = node_cfg["safety"]
        self.att_abort = math.radians(float(s["att_abort_deg"]))
        self.stale_pos_s = float(s["stale_pos_s"])
        self.stale_att_s = float(s["stale_att_s"])
        self.invalid_pos_s = float(s.get("invalid_pos_s", 0.5))   # 비행 중 EKF position 이 이 시간 동안 invalid 면 trip
        self._invalid_since = None
        self.max_radius = float(s["max_radius"])
        self.max_alt_dev = float(s["max_alt_dev"])
        d = s.get("max_descent_below_start")
        self.max_descent = None if d is None else float(d)

    # 크기(norm)만 줄이고 방향은 유지한다
    def clip_acc(self, a):
        n = float(np.linalg.norm(a))
        return a * (self.acc_limit / n) if n > self.acc_limit else a

    def clip_torque(self, tau_b):
        return np.clip(tau_b, -self.tq_lim, self.tq_lim)

    # roll / pitch 오차의 norm 만 본다 (yaw 제외)
    def att_exceeded(self, e_att) -> bool:
        return float(np.linalg.norm(np.asarray(e_att)[:2])) > self.att_abort

    def invalid_pos(self, st, now: float) -> bool:
        """vehicle_local_position.xy_valid / z_valid 가 invalid_pos_s (wall clock) 동안 false 이면 True.
        비행 중 GNSS 손실이나 EKF 고장을 잡는다. OFFBOARD 진입 때도 같은 플래그를 본다(FlightProcedure)."""
        ok = bool(getattr(st, "xy_valid", True)) and bool(getattr(st, "z_valid", True))
        if ok:
            self._invalid_since = None
            return False
        if self._invalid_since is None:
            self._invalid_since = now
        return (now - self._invalid_since) >= self.invalid_pos_s

    def stale_pos(self, st, now: float) -> bool:
        return st.t_rx is not None and (now - st.t_rx) > self.stale_pos_s

    def stale_att(self, st, now: float) -> bool:
        return st.t_att_rx is not None and (now - st.t_att_rx) > self.stale_att_s

    def stale_rate(self, st, now: float) -> str | None:
        """attitude 는 계속 오는데 vehicle_angular_velocity (state_source split) 가 멈췄는지 본다(omega 가 고정된다).
        마지막 rate sample 의 wall-clock 나이가 stale_att_s 를 넘거나, 그 timestamp_sample 이 attitude sample 보다
        stale_att_s 이상 늦으면 사유 문자열을 반환한다. 정상이거나 rate sample 을 추적하지 않으면(numpy plant) None."""
        rx = (getattr(st, "rx", None) or {}).get("rate")
        if rx is not None and (now - rx) > self.stale_att_s:
            return f"angular velocity sample {1e3 * (now - rx):.0f} ms old"
        tc = getattr(st, "tc", None) or {}          # PX4Link 가 이어 붙인 연속 stamp 가 있으면 그것을 쓴다 (SYNCT reset 대비)
        ts = tc if (tc.get("rate") is not None and tc.get("att") is not None) else (getattr(st, "ts", None) or {})
        if ts.get("rate") is not None and ts.get("att") is not None:
            skew = (int(ts["att"]) - int(ts["rate"])) * 1e-6
            if self.stale_att_s < skew < 30.0:      # 30 s 를 넘으면 두 stamp 의 시간 기준이 다른 것이다 (PX4 time-sync 계단)
                return f"angular velocity sample {1e3 * skew:.0f} ms behind the attitude sample"
        return None

    def out_of_bounds(self, p, home) -> str | None:
        if home is None:
            return None
        d = np.asarray(p, float) - np.asarray(home, float)
        if float(np.hypot(d[0], d[1])) > self.max_radius:
            return f"radius {np.hypot(d[0], d[1]):.1f} m > {self.max_radius:.1f} m"
        if abs(float(d[2])) > self.max_alt_dev:
            return f"altitude deviation {abs(d[2]):.1f} m > {self.max_alt_dev:.1f} m"
        if self.max_descent is not None and float(d[2]) > self.max_descent:      # NED: +z 가 아래
            return f"{d[2]:.1f} m below the start point > {self.max_descent:.1f} m"
        return None

    @staticmethod
    def nonfinite(*arrays) -> bool:
        return any(not np.all(np.isfinite(np.asarray(a, dtype=float))) for a in arrays if a is not None)
