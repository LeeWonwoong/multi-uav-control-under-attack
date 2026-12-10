"""런 지표 계산 (numpy 만 사용)."""
from __future__ import annotations

import numpy as np


def rms(x, axis=None):
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.nanmean(x * x))) if axis is None else np.sqrt(np.nanmean(x * x, axis=axis))


def peak_abs(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmax(np.abs(x))) if x.size else float("nan")


def _cols(log, names):
    return np.column_stack([np.asarray(log[n], dtype=float) for n in names])


def rms_pos(log, mask=None):
    """3-D 위치 RMS 오차 |p - p_ref| [m]."""
    e = _cols(log, ("x", "y", "z")) - _cols(log, ("ref_x", "ref_y", "ref_z"))
    if mask is not None:
        e = e[mask]
    return float(np.sqrt(np.mean(np.sum(e * e, axis=1)))) if len(e) else float("nan")


def rms_att(log, mask=None):
    """실제로 추종한 자세 기준 대비 roll/pitch 추종 RMS [deg] (eth1, eth2)."""
    e = _cols(log, ("eth1", "eth2"))
    if mask is not None:
        e = e[mask]
    return float(np.degrees(np.sqrt(np.mean(np.sum(e * e, axis=1))))) if len(e) else float("nan")


def sat_ratio(flags):
    f = np.asarray(flags, dtype=float)
    return float(np.mean(f > 0.5)) if f.size else 0.0


def settle_time(e, t, tol):
    """|e| 가 그 뒤로 계속 tol 아래에 머무는 첫 시각.  없으면 nan."""
    e = np.abs(np.asarray(e, dtype=float))
    t = np.asarray(t, dtype=float)
    bad = np.where(e > tol)[0]
    if len(bad) == 0:
        return float(t[0])
    if bad[-1] == len(e) - 1:
        return float("nan")
    return float(t[bad[-1] + 1])


def phase_lag(x, y, dt, max_lag):
    """평균 제곱 차이를 최소로 하는 y 의 x 대비 지연 [s] (0..max_lag 범위)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = int(round(max_lag / dt))
    errs = [np.mean((y[l:] - x[:len(x) - l]) ** 2) for l in range(0, max(n, 0) + 1)]
    return float(np.argmin(errs) * dt)


def l2_ratio(e, u_fb, w, Q, R, T, dt):
    """int(e'Qe + u'Ru) dt / int(w'Tw) dt.  H-inf 설계의 gamma^2 와 비교한다."""
    e, u, w = (np.atleast_2d(np.asarray(a, float)) for a in (e, u_fb, w))
    num = np.sum(np.einsum("ij,jk,ik->i", e, Q, e) + np.einsum("ij,jk,ik->i", u, R, u)) * dt
    den = np.sum(np.einsum("ij,jk,ik->i", w, T, w)) * dt
    return float(num / den) if den > 0 else float("inf")


def torque_tv(tau_n):
    """시간에 대한 총변동 sum |delta tau_n| (축 합)."""
    a = np.asarray(tau_n, float)
    return float(np.sum(np.abs(np.diff(a, axis=0)))) if len(a) > 1 else 0.0


def summarize(log: dict, settle_s: float, extra: dict | None = None) -> dict:
    t = np.asarray(log["t"], float)
    m = t >= settle_s
    if not np.any(m):
        m = np.ones_like(t, dtype=bool)
    tn = _cols(log, ("tn1", "tn2", "tn3"))
    um = _cols(log, ("um1", "um2", "um3", "um4"))
    gt = _cols(log, ("gt_x", "gt_y", "gt_z"))
    ref = _cols(log, ("ref_x", "ref_y", "ref_z"))
    eg = (gt - ref)[m]
    out = {
        "samples": int(len(t)), "t_end": float(t[-1]) if len(t) else 0.0, "settle_s": float(settle_s),
        "rms_pos_m": rms_pos(log, m), "rms_pos_truth_m": float(np.sqrt(np.mean(np.sum(eg * eg, axis=1)))),
        "max_pos_err_m": float(np.max(np.linalg.norm((_cols(log, ("x", "y", "z")) - ref)[m], axis=1))),
        "rms_pos_xy_m": float(np.sqrt(np.mean(np.sum(((gt - ref)[m][:, :2]) ** 2, axis=1)))),
        "rms_pos_z_m": float(np.sqrt(np.mean(((gt - ref)[m][:, 2]) ** 2))),
        "rms_att_deg": rms_att(log, m),
        "peak_tau_n": peak_abs(tn[m]), "peak_tau_n_all": peak_abs(tn),
        "peak_u_motor": peak_abs(um[m]), "min_u_motor": float(np.nanmin(um[m])) if np.any(m) else float("nan"),
        "sat_tau_ratio": sat_ratio(log["sat_tau"][m]), "sat_motor_ratio": sat_ratio(log["sat_mot"][m]),
        "acc_clip_ratio": sat_ratio(log["acc_clip"][m]), "tilt_clip_ratio": sat_ratio(log["tilt_clip"][m]),
        "torque_tv": torque_tv(tn[m]),
        "peak_dthd": peak_abs(_cols(log, ("dthd1", "dthd2", "dthd3"))[m]),
        "peak_ddthd": peak_abs(_cols(log, ("ddthd1", "ddthd2", "ddthd3"))[m]),
        "peak_w": peak_abs(_cols(log, ("atk_x", "atk_y", "atk_z"))),
        "pos_steps": int(np.nansum(log["pos_step"])), "att_ticks": int(len(t)),
        "nan_found": bool(not np.all(np.isfinite(tn)) or not np.all(np.isfinite(gt))),
    }
    dur = out["t_end"] - (float(t[0]) if len(t) else 0.0)
    out["pos_steps_per_s"] = out["pos_steps"] / dur if dur > 0 else float("nan")
    out.update(extra or {})
    return out
