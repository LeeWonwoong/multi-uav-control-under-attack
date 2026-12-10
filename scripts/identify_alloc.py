#!/usr/bin/env python3
"""allocation 과 토크 이득 G 의 오프라인 식별. CSV 파일만 쓴다(ROS · PX4 없음).

  motors : 노드가 예측한 u_i(flight.csv um1..um4, ts_att)를 ulog 에서 뽑은 PX4 actuator_motors
           (ulog2csv: 열 timestamp[, timestamp_sample], control[0]..control[3])와 비교해 모터별 RMS 를 낸다.
  gain   : 작은 정규화 토크 펄스로 G_i = d(omega_dot_i)/d(tau_n_i) [rad/s^2 per unit] 를 추정한다.
           입력은 flight.csv(t, tn1..3) + vehicle_angular_velocity export(timestamp, xyz[0..2] 또는 xyz_derivative[0..2]).

    python3 scripts/identify_alloc.py motors --node flight.csv --ulog-csv log_actuator_motors_0.csv
    python3 scripts/identify_alloc.py gain   --node flight.csv --rate-csv log_vehicle_angular_velocity_0.csv
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.logging import read_log  # noqa: E402


def read_csv_cols(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    data = np.genfromtxt(path, delimiter=",", skip_header=1)
    data = np.atleast_2d(data)
    return {h: data[:, i] for i, h in enumerate(header)}


def compare_motors(node: dict, px4: dict) -> dict:
    """예측 u 와 PX4 actuator_motors.control[0:4] 를 가장 가까운 timestamp_sample 끼리 맞춘다(20 ms 이내)."""
    ts_node = node["ts_att"]
    key = "timestamp_sample" if "timestamp_sample" in px4 else "timestamp"
    ts_px4 = px4[key]
    order = np.argsort(ts_px4)
    ts_px4 = ts_px4[order]
    idx = np.clip(np.searchsorted(ts_px4, ts_node), 0, len(ts_px4) - 1)
    ok = np.isfinite(ts_node) & (np.abs(ts_px4[idx] - ts_node) < 20000)
    out = {"matched": int(ok.sum())}
    for i in range(4):
        u_px4 = px4[f"control[{i}]"][order][idx]
        d = node[f"um{i + 1}"] - u_px4
        out[f"rms_u{i + 1}"] = float(np.sqrt(np.nanmean(d[ok] ** 2))) if ok.any() else float("nan")
    return out


def estimate_G(t_node, tau_n, t_rate, omega_dot, min_step: float = 0.01) -> np.ndarray:
    """펄스 경계에서 최소제곱: delta omega_dot_i ~ G_i * delta tau_n_i (축마다 따로)."""
    G = np.full(3, np.nan)
    od = np.column_stack([np.interp(t_node, t_rate, omega_dot[:, i]) for i in range(3)])
    for i in range(3):
        d_tau = np.diff(tau_n[:, i])
        d_od = np.diff(od[:, i])
        m = np.abs(d_tau) > min_step
        if m.sum() >= 2:
            G[i] = float(np.sum(d_tau[m] * d_od[m]) / np.sum(d_tau[m] ** 2))
    return G


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("motors", "gain"))
    ap.add_argument("--node", required=True)
    ap.add_argument("--ulog-csv")
    ap.add_argument("--rate-csv")
    a = ap.parse_args(argv)
    node = read_log(a.node)
    if a.what == "motors":
        print(compare_motors(node, read_csv_cols(a.ulog_csv)))
        return 0
    r = read_csv_cols(a.rate_csv)
    t_rate = r["timestamp"] * 1e-6
    if "xyz_derivative[0]" in r:
        od = np.column_stack([r[f"xyz_derivative[{i}]"] for i in range(3)])
    else:
        om = np.column_stack([r[f"xyz[{i}]"] for i in range(3)])
        od = np.gradient(om, t_rate, axis=0)
    tn = np.column_stack([node[f"tn{i}"] for i in (1, 2, 3)])
    G = estimate_G(node["ts_att"] * 1e-6, tn, t_rate, od)
    print({"G_est": G.tolist()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
