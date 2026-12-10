#!/usr/bin/env python3
"""U 경로 Isaac SITL run 하나 (results/u_flight/<run>/) 의 수치. 실기 비행 기록 (UAV 1, log414) 을 분석한 것과 같은 양을 낸다.

    python3 scripts/u_flight/analyze_run.py RUN [--quiet]        # RUN/analysis.json 을 쓰고 요약을 출력한다

입력 (모두 scripts/run_isaac_swarm.py 가 쓴다):
  multi.npz              기체별 기록을 UAV 1 의 mission 시계로 합친 것: p (EKF 위치, 공통 frame), r (position loop 가
                         따르는 reference), lead (virtual leader), on / w (attack), acmd
  uav<n>/flight.csv      node 의 attitude tick 마다 (PX4 시각): attitude, attitude command, torque, flag
  uav<n>/node.log        PX4 시각으로 적힌 mission 시작
  sim/px4_log_k/*.ulg    기체별 PX4 log (MAV_SYS_ID 로 짝짓는다): GNSS, EKF, yaw estimator, torque 시각
위치 오차는 실기 기록과 같이 EKF 기준이다 (실외 비행에는 참값이 없다).
  spot   = 기체의 자리 W x leaders (대형이 정확할 때 설 곳). 그림의 reference
  ref    = position loop 가 받는 containment reference (leader 와 이웃 위치를 함께 쓴다)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def stats(x) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0, "mean": None, "rms": None, "p95": None, "max": None}
    return {"n": int(len(x)), "mean": float(x.mean()), "rms": float(np.sqrt(np.mean(x ** 2))),
            "p95": float(np.percentile(x, 95)), "max": float(x.max())}


def _csv(path: str) -> dict:
    """flight.csv 를 열별 배열로 읽는다 (문자열 열은 list, 주석 줄은 건너뛴다)."""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip() and not ln.startswith("#")]
    head = [h for h in lines[0].split(",")]
    cols = {h: [] for h in head if h}
    text = {"state", "ctrl_mode", "frame", "trip"}
    for ln in lines[1:]:
        parts = ln.split(",")
        if len(parts) < len(head) - 1:
            continue
        for h, v in zip(head, parts):
            if not h:
                continue
            if h in text:
                cols[h].append(v)
            else:
                try:
                    cols[h].append(float(v) if v != "" else np.nan)
                except ValueError:
                    cols[h].append(np.nan)
    return {h: (np.asarray(v, dtype=float) if h not in text else v) for h, v in cols.items()}


def mission_t0(run: str, n: int):
    """기체 n 의 mission 시작 PX4 시각 [s]. swarm.json 에 없으면 node.log 의 줄에서 읽는다."""
    try:
        t0 = json.load(open(os.path.join(run, f"uav{n}", "swarm.json"), encoding="utf-8")).get("mission_t0_px4_s")
        if t0 is not None:
            return float(t0)
    except (OSError, ValueError):
        pass
    try:
        m = re.findall(r"mission start: .*\(my PX4 time ([0-9.]+) s\)", open(os.path.join(run, f"uav{n}", "node.log"),
                                                                             errors="replace").read())
        return float(m[-1]) if m else None
    except OSError:
        return None


def ulogs(run: str) -> dict:
    """{기체 번호: ulog 경로}. MAV_SYS_ID 로 짝짓는다 (px4_log_k 폴더 순서는 기체 순서가 아니다)."""
    from pyulog import ULog
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "sim", "px4_log_*", "*", "*.ulg"))):
        try:
            u = ULog(f, ["vehicle_status"])
            sid = int(u.initial_parameters.get("MAV_SYS_ID", 0))
        except Exception:  # noqa: BLE001
            continue
        if sid and (sid not in out or os.path.getsize(f) > os.path.getsize(out[sid])):
            out[sid] = f
    return out


def _topic(u, name, inst=0):
    ds = [d for d in u.data_list if d.name == name and d.multi_id == inst]
    return ds[0].data if ds else None


def twin_G() -> np.ndarray:
    """twin 기체의 정규화 torque 1 당 각가속도 [rad/s^2] (config/vehicle_isaac45_local.yaml G)."""
    import yaml
    v = yaml.safe_load(open(os.path.join(ROOT, "config", "vehicle_isaac45_local.yaml"), encoding="utf-8"))
    return np.asarray(v["G"]["value"], float)


def trim_stats(t: np.ndarray, u: np.ndarray, fc: float = 0.7, win_s: float = 4.0) -> dict:
    """trim torque 가 움직인 크기를 실기 기록과 같은 방법으로 잰다. torque setpoint [정규화] 를 0.7 Hz 로 low-pass 하고
    G 를 곱해 각가속도 [rad/s^2] 로 바꾼 뒤 표준편차, 4 s 창마다의 변화폭 (max - min, 창들의 median / 90 % / max),
    변화율의 95 % 값 [rad/s^3] 을 낸다. t 는 FC 시각 [s], u 는 (n, 2) roll, pitch."""
    from scipy.signal import butter, sosfiltfilt
    G = twin_G()
    fs = 50.0
    tt = np.arange(t[0], t[-1], 1.0 / fs)
    sos = butter(2, fc, fs=fs, output="sos")
    w, hop = int(win_s * fs), int(0.5 * fs)
    out = {"seconds": float(tt[-1] - tt[0])}
    for k, ax in enumerate(("roll", "pitch")):
        y = sosfiltfilt(sos, np.interp(tt, t, u[:, k])) * G[k]
        y = y[int(fs):-int(fs)] if len(y) > 4 * fs else y                    # filter 양 끝 1 s 를 버린다
        r = np.array([np.ptp(y[i:i + w]) for i in range(0, max(len(y) - w, 1), hop)]) if len(y) > w else np.array([np.ptp(y)])
        out[ax] = {"std": float(np.std(y)), "win4s_median": float(np.median(r)), "win4s_p90": float(np.percentile(r, 90)),
                   "win4s_max": float(r.max()), "rate_p95": float(np.percentile(np.abs(np.gradient(y, 1.0 / fs)), 95))}
    return out


def ulog_numbers(path: str, t0: float | None, t1: float | None) -> dict:
    """PX4 log 의 수치: GNSS 주기, EKF - GNSS 위치 차, EKF yaw - yaw estimator (GSF), alignment / fusion flag, FC 시계로 본
    companion torque setpoint 지연, trim torque, gyro 대역 크기. [t0, t1] (PX4 시각, s) 을 주면 그 구간, 아니면 log 전체."""
    from pyulog import ULog
    want = ["vehicle_gps_position", "vehicle_local_position", "yaw_estimator_status", "estimator_status_flags",
            "vehicle_torque_setpoint", "vehicle_attitude", "sensor_combined", "vehicle_status"]
    u = ULog(path, want)
    P = u.initial_parameters
    out = {"file": os.path.relpath(path, ROOT), "sys_id": int(P.get("MAV_SYS_ID", 0)),
           "params": {k: (float(P[k]) if k in P else None) for k in (
               "EKF2_MAG_TYPE", "EKF2_REQ_PDOP", "EKF2_GPS_CHECK", "MC_ROLL_P", "MC_PITCH_P", "MC_ROLLRATE_P", "MC_PITCHRATE_P",
               "MC_ROLLRATE_I", "MC_PITCHRATE_I", "MC_ROLLRATE_D", "MC_PITCHRATE_D", "MC_ROLLRATE_K", "MC_PITCHRATE_K",
               "MC_RR_INT_LIM", "MC_PR_INT_LIM", "IMU_GYRO_CUTOFF", "MPC_XY_P", "MPC_XY_VEL_P_ACC", "THR_MDL_FAC",
               "UXRCE_DDS_SYNCT")},
           "params_changed": [[float(t) * 1e-6, k, float(v)] for t, k, v in u.changed_parameters
                              if k in ("EKF2_MAG_TYPE", "EKF2_REQ_PDOP", "EKF2_GPS_CHECK")]}

    def win(t_us):
        t = np.asarray(t_us, float) * 1e-6
        m = np.ones(len(t), bool)
        if t0 is not None:
            m &= t >= t0
        if t1 is not None:
            m &= t <= t1
        return t, m
    lp, gps = _topic(u, "vehicle_local_position"), _topic(u, "vehicle_gps_position")
    if gps is not None and len(gps["timestamp"]) > 3:
        tg, mg = win(gps["timestamp"])
        dt = np.diff(tg[mg]) if mg.sum() > 3 else np.diff(tg)
        out["gps"] = {"rate_hz": float(1.0 / np.median(dt)), "dt_ms_p5": float(1e3 * np.percentile(dt, 5)),
                      "dt_ms_p95": float(1e3 * np.percentile(dt, 95)),
                      "eph_m": [float(np.min(gps["eph"][mg])), float(np.max(gps["eph"][mg]))] if mg.any() else None,
                      "satellites": [int(np.min(gps["satellites_used"][mg])), int(np.max(gps["satellites_used"][mg]))] if mg.any() else None}
    if lp is not None and gps is not None:
        tl, ml = win(lp["timestamp"])
        tg, mg = win(gps["timestamp"])
        if mg.sum() > 5 and ml.sum() > 5:
            lat_k = "latitude_deg" if "latitude_deg" in gps else "lat"
            lon_k = "longitude_deg" if "longitude_deg" in gps else "lon"
            sc = 1.0 if lat_k == "latitude_deg" else 1e-7
            lat, lon = np.asarray(gps[lat_k], float)[mg] * sc, np.asarray(gps[lon_k], float)[mg] * sc
            rl, ro = float(np.nanmedian(lp["ref_lat"][ml])), float(np.nanmedian(lp["ref_lon"][ml]))
            R = 6371000.0
            gn = np.radians(lat - rl) * R
            ge = np.radians(lon - ro) * R * np.cos(np.radians(rl))
            en = np.interp(tg[mg], tl, lp["x"]) - gn
            ee = np.interp(tg[mg], tl, lp["y"]) - ge
            d = np.hypot(en - en.mean(), ee - ee.mean())               # 일정한 offset 은 뺀다
            out["ekf_minus_gps"] = {"offset_m": [float(en.mean()), float(ee.mean())], **stats(d)}
    ye = _topic(u, "yaw_estimator_status")
    if lp is not None and ye is not None and "yaw_composite" in ye:
        tl, ml = win(lp["timestamp"])
        ty, my = win(ye["timestamp"])
        if my.sum() > 5:
            d = np.degrees(np.arctan2(np.sin(np.interp(ty[my], tl, np.unwrap(lp["heading"])) - ye["yaw_composite"][my]),
                                      np.cos(np.interp(ty[my], tl, np.unwrap(lp["heading"])) - ye["yaw_composite"][my])))
            out["yaw_ekf_minus_gsf_deg"] = {"median": float(np.median(d)), "min": float(d.min()), "max": float(d.max()),
                                            "p5": float(np.percentile(d, 5)), "p95": float(np.percentile(d, 95))}
    fl = _topic(u, "estimator_status_flags")
    if fl is not None:
        tf = np.asarray(fl["timestamp"], float) * 1e-6
        for k in ("cs_yaw_align", "cs_gnss_pos", "cs_gps", "cs_mag", "cs_mag_hdg", "cs_mag_3d", "cs_gnss_vel"):
            if k in fl:
                v = np.asarray(fl[k]).astype(int)
                first = tf[np.argmax(v > 0)] if (v > 0).any() else None
                at0 = int(v[np.searchsorted(tf, t0, side="right") - 1]) if (t0 is not None and tf[0] <= t0) else None
                out.setdefault("flags", {})[k] = {"first_on_s": None if first is None else float(first), "at_mission_start": at0,
                                                  "on_frac_mission": float(v[(tf >= (t0 or -1e18)) & (tf <= (t1 or 1e18))].mean())
                                                  if ((tf >= (t0 or -1e18)) & (tf <= (t1 or 1e18))).any() else None}
    tq = _topic(u, "vehicle_torque_setpoint")
    if tq is not None and "timestamp_sample" in tq:
        tt, mt = win(tq["timestamp"])
        d = (np.asarray(tq["timestamp"], float) - np.asarray(tq["timestamp_sample"], float))[mt] * 1e-3      # ms
        d = d[np.isfinite(d)]
        if len(d) > 5:
            # Isaac 에서 PX4 시계는 physics step (200 Hz 에서 5 ms) 단위로 가므로 지연도 5 ms 칸으로 나온다.
            # 그래서 median 보다 평균과 칸별 비율을 본다.
            bins = {f"{k:g}": float(np.mean(np.abs(d - k) < 0.5)) for k in sorted(set(np.round(d)))}
            out["torque_sp_minus_sample_ms"] = {"n": int(len(d)), "median": float(np.median(d)), "p5": float(np.percentile(d, 5)),
                                                "p95": float(np.percentile(d, 95)), "max": float(d.max()), "min": float(d.min()),
                                                "mean": float(d.mean()), "share": bins}
    if tq is not None and "xyz[0]" in tq:
        tt, mt = win(tq["timestamp"])
        if mt.sum() > 500:
            try:
                out["trim_rad_s2"] = trim_stats(tt[mt], np.stack([tq["xyz[0]"][mt], tq["xyz[1]"][mt]], axis=1))
            except Exception as e:  # noqa: BLE001
                out["trim_error"] = f"{type(e).__name__}: {e}"
    sc = _topic(u, "sensor_combined")
    if sc is not None:
        ts, ms = win(sc["timestamp"])
        if ms.sum() > 200:
            from scipy.signal import butter, sosfiltfilt
            fs = 1.0 / np.median(np.diff(ts[ms]))
            tt = np.arange(ts[ms][0], ts[ms][-1], 1.0 / 200.0)
            sos = butter(3, [0.8, 4.0], btype="band", fs=200.0, output="sos")
            g = {}
            for ax, k in (("roll", "gyro_rad[0]"), ("pitch", "gyro_rad[1]"), ("yaw", "gyro_rad[2]")):
                y = sosfiltfilt(sos, np.interp(tt, ts[ms], sc[k][ms]))
                g[ax] = float(np.std(y[100:-100])) if len(y) > 400 else float(np.std(y))
            out["gyro_0p8_4hz_rad_s"] = dict(g, log_rate_hz=float(fs))
    return out


def dob_dmax(metrics: dict) -> np.ndarray:
    """run 의 attitude.smc.dob.d_max [rad/s^2]. run 의 --set 에 있으면 그 값, 없으면 config/attitude.yaml 값."""
    import ast
    import yaml
    for kv in reversed(metrics.get("set") or []):
        if str(kv).startswith("attitude.smc.dob.d_max="):
            return np.asarray(ast.literal_eval(str(kv).split("=", 1)[1]), float)
    y = yaml.safe_load(open(os.path.join(ROOT, "config", "attitude.yaml"), encoding="utf-8"))
    return np.asarray(y["smc"]["dob"]["d_max"], float)


def analyze(run: str) -> dict:
    out = {"run": os.path.relpath(os.path.abspath(run), ROOT)}
    try:
        out["metrics"] = json.load(open(os.path.join(run, "metrics.json"), encoding="utf-8"))
    except (OSError, ValueError):
        out["metrics"] = {}
    mf = os.path.join(run, "multi.npz")
    vehicles = sorted(int(os.path.basename(d)[3:]) for d in glob.glob(os.path.join(run, "uav[0-9]")))
    out["vehicles"] = vehicles
    t_end = None
    if os.path.exists(mf):
        z = np.load(mf)
        t, p, r, lead = z["t"], z["p"], z["r"], z["lead"]
        n = p.shape[1]
        sj = json.load(open(os.path.join(run, "uav1", "swarm.json"), encoding="utf-8")) if os.path.exists(os.path.join(run, "uav1", "swarm.json")) else {}
        W = np.load(os.path.join(run, "uav1", "swarm.npz"))["W"]
        spot = np.einsum("ij,njk->nik", W, lead)
        on = z["on"] > 0.5
        any_on = on.any(axis=1)
        rv = z["rv"]
        t_end = float(t[-1])
        out["mission"] = {"t_end_s": t_end, "rows": int(len(t)), "path_centre": sj.get("path_centre"),
                          "ref_speed_max": float(np.linalg.norm(rv[:, 0, :2], axis=1).max()),
                          "ref_speed_median_moving": float(np.median(np.linalg.norm(rv[:, 0, :2], axis=1)[np.linalg.norm(rv[:, 0, :2], axis=1) > 0.05]))
                          if (np.linalg.norm(rv[:, 0, :2], axis=1) > 0.05).any() else 0.0,
                          "attack_on_s": float(t[any_on][0]) if any_on.any() else None,
                          "attack_off_s": float(t[any_on][-1]) if any_on.any() else None,
                          "attack_w_max": float(np.linalg.norm(z["w"], axis=2).max()), "attacked": [int(k + 1) for k in range(n) if on[:, k].any()]}
        per = {}
        for k in range(n):
            es, er = p[:, k] - spot[:, k], p[:, k] - r[:, k]
            hs, hr = np.linalg.norm(es[:, :2], axis=1), np.linalg.norm(er[:, :2], axis=1)
            d = {"spot_h": stats(hs), "ref_h": stats(hr), "height": {**stats(np.abs(es[:, 2])), "mean_signed_up": float(-es[:, 2].mean())},
                 "spot_h_bias_ne": [float(es[:, 0].mean()), float(es[:, 1].mean())],
                 "spot_h_unbiased": stats(np.linalg.norm(es[:, :2] - es[:, :2].mean(axis=0), axis=1))}
            sp = np.linalg.norm(rv[:, k, :2], axis=1)
            mv = sp > 0.1
            if mv.sum() > 10:
                u = rv[mv, k, :2] / sp[mv, None]
                along = np.abs(np.sum(er[mv, :2] * u, axis=1))
                cross = np.abs(er[mv, 0] * (-u[:, 1]) + er[mv, 1] * u[:, 0])
                d["ref_along"], d["ref_cross"] = stats(along), stats(cross)
            if any_on.any():
                d["spot_h_attack"], d["spot_h_outside"] = stats(hs[any_on]), stats(hs[~any_on])
                d["ref_h_attack"], d["ref_h_outside"] = stats(hr[any_on]), stats(hr[~any_on])
            per[str(k + 1)] = d
        out["track"] = per
        allh = np.stack([np.linalg.norm(p[:, k, :2] - spot[:, k, :2], axis=1) for k in range(n)], axis=1)
        allr = np.stack([np.linalg.norm(p[:, k, :2] - r[:, k, :2], axis=1) for k in range(n)], axis=1)
        out["track_all"] = {"spot_h": stats(allh.ravel()), "ref_h": stats(allr.ravel()),
                            "worst_vehicle_spot_rms": int(np.argmax(np.sqrt((allh ** 2).mean(axis=0))) + 1)}
        if any_on.any():
            out["track_all"].update({"spot_h_attack": stats(allh[any_on].ravel()), "spot_h_outside": stats(allh[~any_on].ravel()),
                                     "ref_h_attack": stats(allr[any_on].ravel()), "ref_h_outside": stats(allr[~any_on].ravel())})
        if n > 1:
            fe, sep = [], []
            for i in range(n):
                for j in range(i + 1, n):
                    fe.append(np.linalg.norm((p[:, i] - p[:, j]) - (spot[:, i] - spot[:, j]), axis=1))
                    sep.append(np.linalg.norm(p[:, i] - p[:, j], axis=1))
            fe, sep = np.stack(fe, axis=1), np.stack(sep, axis=1)
            out["formation"] = {"error": stats(fe.ravel()), "min_sep_m": float(sep.min())}
            if any_on.any():
                out["formation"].update({"error_attack": stats(fe[any_on].ravel()), "error_outside": stats(fe[~any_on].ravel())})
    ul = {}
    try:
        ul = ulogs(run)
    except Exception as e:  # noqa: BLE001
        out["ulog_error"] = f"{type(e).__name__}: {e}"
    out["vehicle"] = {}
    for n in vehicles:
        d = {}
        t0 = mission_t0(run, n)
        t1 = None if (t0 is None or t_end is None) else t0 + t_end
        d["mission_t0_px4_s"] = t0
        try:
            sj = json.load(open(os.path.join(run, f"uav{n}", "swarm.json"), encoding="utf-8"))
            d.update({"started": sj.get("started"), "aborted": sj.get("aborted"), "trip": sj.get("trip"), "failed": sj.get("failed"),
                      "link_delay": (sj.get("summary") or {}).get("link_delay"), "tick_ms_max": (sj.get("summary") or {}).get("tick_ms_max"),
                      "pos_ctrl_counts": sj.get("pos_ctrl_counts"), "ekf_resets": (sj.get("summary") or {}).get("ekf_resets"),
                      "attack_events": (sj.get("summary") or {}).get("attack_events")})
        except (OSError, ValueError):
            pass
        fc = os.path.join(run, f"uav{n}", "flight.csv")
        if os.path.exists(fc):
            c = _csv(fc)
            tt = c["t"]
            m = np.ones(len(tt), bool) if t0 is None else (tt >= t0) & (tt <= (t1 if t1 is not None else 1e18))
            ours = np.array([x in ("C", "D") for x in c["ctrl_mode"]])
            d["ctrl_modes_mission"] = sorted(set(np.asarray(c["ctrl_mode"])[m]))
            if m.sum() > 10:
                tilt = np.degrees(np.arccos(np.clip(np.cos(c["th1"][m]) * np.cos(c["th2"][m]), -1.0, 1.0)))
                d["tilt_deg"] = stats(tilt)
                d["acc_cmd_h"] = stats(np.hypot(c["ax"][m], c["ay"][m]))
                d["tick_ms_p99"] = float(np.nanpercentile(c["tick_ms"][m], 99))
                em = np.degrees(np.stack([c["eth1"][m], c["eth2"][m]], axis=1))       # 누가 attitude 를 날리든 companion 의 Theta_d 기준 오차
                em = em[np.isfinite(em).all(axis=1)]
                if len(em) > 10:
                    d["att_err_mission_deg"] = {"rms": {"roll": float(np.sqrt(np.mean(em[:, 0] ** 2))), "pitch": float(np.sqrt(np.mean(em[:, 1] ** 2)))},
                                                "max": {"roll": float(np.abs(em[:, 0]).max()), "pitch": float(np.abs(em[:, 1]).max())}}
            if t0 is not None:                                             # mission 시작 전 3 s 동안 위치 오차가 변한 폭
                pre = (tt >= t0 - 3.0) & (tt < t0)                         # (hover 가 자리를 잡았는지 보는 기준)
                eh = np.hypot(c["x"][pre] - c["ref_x"][pre], c["y"][pre] - c["ref_y"][pre])
                eh = eh[np.isfinite(eh)]
                if len(eh) > 20:
                    d["pre_go_3s"] = {"err_change_m": float(eh.max() - eh.min()), "err_max_m": float(eh.max())}
            mo = ours if t0 is None else ours & (tt >= t0 - 60.0)          # 자체 attitude 제어기가 날린 tick (mission 시작 60 s 전부터)
            if mo.sum() > 10:
                e = np.degrees(np.stack([c["eth1"][mo], c["eth2"][mo], c["eth3"][mo]], axis=1))
                d["att_ours"] = {"seconds": float(mo.sum() * np.nanmedian(c["dt_att"][mo])),
                                 "err_rms_deg": {"roll": float(np.sqrt(np.mean(e[:, 0] ** 2))), "pitch": float(np.sqrt(np.mean(e[:, 1] ** 2))),
                                                 "yaw": float(np.sqrt(np.mean(e[:, 2] ** 2)))},
                                 "err_max_deg": {"roll": float(np.abs(e[:, 0]).max()), "pitch": float(np.abs(e[:, 1]).max()),
                                                 "yaw": float(np.abs(e[:, 2]).max())},
                                 "err_mean_deg": {"roll": float(e[:, 0].mean()), "pitch": float(e[:, 1].mean())},
                                 "tilt_err_rms_deg": float(np.sqrt(np.mean(e[:, 0] ** 2 + e[:, 1] ** 2))),
                                 "tilt_err_max_deg": float(np.sqrt(e[:, 0] ** 2 + e[:, 1] ** 2).max()),
                                 "torque_clip_frac": float(np.nanmean(c["sat_tau"][mo])),
                                 "max_tilt_deg": float(np.degrees(np.arccos(np.clip(np.cos(c["th1"][mo]) * np.cos(c["th2"][mo]), -1, 1))).max())}
                if "dhat1" in c and np.isfinite(c["dhat1"][mo]).sum() > 10:    # DOB 추정값과 포화 한계 d_max 비교
                    dh = np.stack([c["dhat1"][mo], c["dhat2"][mo], c["dhat3"][mo]], axis=1)
                    dh = dh[np.isfinite(dh).all(axis=1)]
                    dmax = dob_dmax(out.get("metrics") or {})
                    d["att_ours"]["dob"] = {"d_max": [float(x) for x in dmax],
                                            "rms": [float(x) for x in np.sqrt(np.mean(dh ** 2, axis=0))],
                                            "max": [float(x) for x in np.abs(dh).max(axis=0)],
                                            "at_limit_frac": [float(x) for x in np.mean(np.abs(dh) >= 0.98 * dmax, axis=0)]}
                tw = tt[mo]
                d["att_ours"]["px4_time_s"] = [float(tw[0]), float(tw[-1])]
        if n in ul:
            try:
                ao = d.get("att_ours", {}).get("px4_time_s")
                d["ulog"] = ulog_numbers(ul[n], t0, t1)
                if ao:                                             # 자체 attitude 제어기 구간 전체 (hover 포함)
                    x = ulog_numbers(ul[n], ao[0], ao[1])
                    d["ulog_ours"] = {k: x.get(k) for k in ("torque_sp_minus_sample_ms", "gyro_0p8_4hz_rad_s", "trim_rad_s2")}
            except Exception as e:  # noqa: BLE001
                d["ulog_error"] = f"{type(e).__name__}: {e}"
        out["vehicle"][str(n)] = d
    return out


def summary(a: dict) -> str:
    f = lambda s, k="mean": "  -  " if not s or s.get(k) is None else f"{s[k]:.3f}"      # noqa: E731
    L = [f"run {a['run']}  status {a.get('metrics', {}).get('diverge_reason') or 'ok'}  node_exit {a.get('metrics', {}).get('node_exit')}"]
    if "mission" in a:
        m = a["mission"]
        L.append(f"  mission {m['t_end_s']:.1f} s, ref speed max {m['ref_speed_max']:.2f} m/s (median moving {m['ref_speed_median_moving']:.2f}), "
                 f"attack {m['attack_on_s']} .. {m['attack_off_s']} s on {m['attacked']} (|w| max {m['attack_w_max']:.2f})")
        L.append("  horizontal error to the SPOT  [m]   mean   rms    p95    max   | to the REF  mean   p95    max   | height max | tilt mean / p95 / max [deg]")
        for k, d in a["track"].items():
            v = a["vehicle"].get(k, {})
            tl = v.get("tilt_deg") or {}
            L.append(f"    UAV {k}                           {f(d['spot_h'])}  {f(d['spot_h'], 'rms')}  {f(d['spot_h'], 'p95')}  {f(d['spot_h'], 'max')}"
                     f"  |             {f(d['ref_h'])}  {f(d['ref_h'], 'p95')}  {f(d['ref_h'], 'max')}  |   {f(d['height'], 'max')}    | "
                     f"{f(tl)} / {f(tl, 'p95')} / {f(tl, 'max')}")
        ta = a["track_all"]
        L.append(f"    all                             {f(ta['spot_h'])}  {f(ta['spot_h'], 'rms')}  {f(ta['spot_h'], 'p95')}  {f(ta['spot_h'], 'max')}"
                 f"  |             {f(ta['ref_h'])}  {f(ta['ref_h'], 'p95')}  {f(ta['ref_h'], 'max')}")
        if "spot_h_attack" in ta:
            L.append(f"    all, attack on / off (spot)     {f(ta['spot_h_attack'])} / {f(ta['spot_h_outside'])} mean,  "
                     f"{f(ta['spot_h_attack'], 'max')} / {f(ta['spot_h_outside'], 'max')} max")
        if "formation" in a:
            L.append(f"  formation error mean {f(a['formation']['error'])} max {f(a['formation']['error'], 'max')} m, closest pair {a['formation']['min_sep_m']:.2f} m")
    for k, v in a["vehicle"].items():
        u = v.get("ulog") or {}
        bits = [f"  UAV {k}: started {v.get('started')} trip '{v.get('trip')}'"]
        if "gps" in u:
            bits.append(f"GNSS {u['gps']['rate_hz']:.1f} Hz")
        if "ekf_minus_gps" in u:
            bits.append(f"EKF-GNSS mean {u['ekf_minus_gps']['mean']:.2f} max {u['ekf_minus_gps']['max']:.2f} m")
        if "yaw_ekf_minus_gsf_deg" in u:
            y = u["yaw_ekf_minus_gsf_deg"]
            bits.append(f"yaw EKF-GSF median {y['median']:+.1f} ({y['min']:+.1f} .. {y['max']:+.1f}) deg")
        fl = u.get("flags") or {}
        if "cs_yaw_align" in fl:
            bits.append(f"yaw aligned at {fl['cs_yaw_align']['first_on_s']} s (mission t0 {v.get('mission_t0_px4_s')})")
        mg = [k2 for k2 in ("cs_mag_hdg", "cs_mag_3d", "cs_mag") if k2 in fl]
        if mg:
            bits.append("mag fused in mission " + ", ".join(f"{k2} {fl[k2]['on_frac_mission']}" for k2 in mg))
        if "att_ours" in v:
            o = v["att_ours"]
            x = v.get("ulog_ours") or {}
            dl = x.get("torque_sp_minus_sample_ms") or {}
            gy = x.get("gyro_0p8_4hz_rad_s") or {}
            bits.append(f"OUR attitude {o['seconds']:.0f} s: tilt error rms {o['tilt_err_rms_deg']:.2f} max {o['tilt_err_max_deg']:.2f} deg "
                        f"(roll {o['err_rms_deg']['roll']:.2f} pitch {o['err_rms_deg']['pitch']:.2f}), pitch mean {o['err_mean_deg']['pitch']:+.2f}, "
                        f"torque clip {100 * o['torque_clip_frac']:.1f} %, max tilt {o['max_tilt_deg']:.1f} deg")
            if dl:
                bits.append(f"sample -> FC torque {dl['median']:.1f} ms (p95 {dl['p95']:.1f}, max {dl['max']:.1f})")
            if gy:
                bits.append(f"gyro 0.8-4 Hz roll {gy['roll']:.3f} pitch {gy['pitch']:.3f} rad/s")
        L.append("; ".join(bits))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    res = analyze(a.run)
    with open(os.path.join(a.run, "analysis.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=lambda x: float(x) if np.isscalar(x) else str(x))
    if not a.quiet:
        print(summary(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
