"""실기에서 기록한 trim torque 를 시뮬레이션 기체에 재생한다 (isaac_multi.py --trim-wander-file).

기록 파일(trim_<ulog>.csv, 50 Hz)은 attitude loop 가 버텨야 했던 값이다:
    trim = lowpass 0.7 Hz (torque setpoint) - lowpass 0.7 Hz (angular acceleration) / G      [각가속도 단위, rad/s^2]
열은 t_fc_s, t_rel_log_s, ours, roll_trim_norm, roll_trim_rads2, pitch_trim_norm, pitch_trim_rads2 (body FRD).
PX4 가 attitude 를 제어한 행(ours = 0)만 trim 으로 쓴다. 나머지 행은 자체 제어기의 torque 다.

기체에 거는 disturbance 는 trim 의 반대다: d = -trim (FRD). 시뮬레이터 body frame 은 FLU 이므로
roll 부호는 그대로, pitch 부호는 바뀐다: d_FLU = [-trim_roll, +trim_pitch, 0]. numpy 만 쓰므로 Isaac 없이 시험할 수 있다.
"""
from __future__ import annotations

import csv

import numpy as np


def load(path: str, mean: str = "remove") -> dict:
    """반환: {'t': (n,) 첫 PX4 행부터의 시간 [s], 'acc': (n, 3) body FLU disturbance [rad/s^2], 'mean_trim': (2,) FRD}.

    mean 'remove'(기본): 기록 자체의 평균을 빼고 움직임만 남긴다. 시뮬레이션 기체에는 자기 trim 이 있고
    handover 가 그것을 feedforward 로 넣기 때문이다. 'keep': offset 과 움직임 모두.
    끊기지 않은 가장 긴 PX4 구간만 쓴다."""
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].lstrip().startswith("#")]
    a = np.array(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] < 7:
        raise ValueError(f"{path}: 7 columns expected (t_fc_s, t_rel_log_s, ours, roll norm, roll rad/s^2, pitch norm, pitch rad/s^2)")
    px4 = a[:, 2] < 0.5
    cut = np.where((np.diff(a[:, 0]) > 0.1) | (np.diff(px4.astype(int)) != 0))[0] + 1
    edges = np.r_[0, cut, len(a)]
    segs = [(i0, i1) for i0, i1 in zip(edges[:-1], edges[1:]) if px4[i0]]
    if not segs:
        raise ValueError(f"{path}: no row with ours = 0 (PX4 flying the attitude)")
    i0, i1 = max(segs, key=lambda s: a[s[1] - 1, 0] - a[s[0], 0])
    a = a[i0:i1]
    trim = a[:, [4, 6]]
    m = trim.mean(axis=0)
    if mean == "remove":
        trim = trim - m
    elif mean != "keep":
        raise ValueError("mean: remove | keep")
    acc = np.zeros((len(a), 3))
    acc[:, 0], acc[:, 1] = -trim[:, 0], trim[:, 1]
    return {"t": a[:, 0] - a[0, 0], "acc": acc, "mean_trim": m}


def sample(rec: dict, t: float, scale: float = 1.0) -> np.ndarray:
    """기록 시각 t [s] 의 disturbance. 기록 끝을 넘으면 처음부터 다시 돈다."""
    T = float(rec["t"][-1])
    tt = float(t) % T if T > 0.0 else 0.0
    return scale * np.array([np.interp(tt, rec["t"], rec["acc"][:, k]) for k in range(3)])


def stats(rec: dict, t0: float, t1: float, win: float = 4.0) -> dict:
    """기록의 [t0, t1] 구간에서 roll / pitch 별 std 와 `win` 초 창 안의 변화폭(median, 90 %, max)."""
    m = (rec["t"] >= t0) & (rec["t"] <= t1)
    x = rec["acc"][m][:, :2]
    dt = float(np.median(np.diff(rec["t"])))
    n = max(int(round(win / dt)), 1)
    if len(x) <= n:
        return {"std": x.std(axis=0).tolist(), "win_median": None, "win_p90": None, "win_max": None}
    r = np.array([x[i:i + n].max(axis=0) - x[i:i + n].min(axis=0) for i in range(0, len(x) - n, max(n // 20, 1))])
    return {"std": x.std(axis=0).tolist(), "win_median": np.median(r, axis=0).tolist(),
            "win_p90": np.percentile(r, 90, axis=0).tolist(), "win_max": r.max(axis=0).tolist()}
