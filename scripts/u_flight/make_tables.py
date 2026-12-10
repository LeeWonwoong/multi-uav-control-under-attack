#!/usr/bin/env python3
"""U 경로 SITL run 들의 analysis.json (analyze_run.py) 으로 markdown 표를 만든다.

    python3 scripts/u_flight/make_tables.py                 # results/u_flight 아래 모든 run 의 요약 표 (-o 로 파일 저장)
    python3 scripts/u_flight/make_tables.py --w1 RUN [RUN]  # 실기 비행 기록 (log414) 과 noise 를 견주는 표 (출력만)

오차는 수평 오차이고, 실기 기록과 같이 EKF (PX4 자체 위치 추정) 기준이다.
  place = 기체의 자리 W x leaders,  ref = position loop 가 따르는 containment reference.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BASE = os.path.join(ROOT, "results", "u_flight")

# SITL noise 를 맞춘 기준 실기 비행: UAV 1, log414, compass off, position MPC + attitude PX4, 1 대, 6 m 사각형 2 바퀴.
# 아래 값은 그 실기 기록에서 잰 수치다.
LOG414 = {"h_mean": 0.226, "h_rms": 0.239, "h_p95": 0.332, "h_max": 0.594, "along_mean": 0.129, "along_p95": 0.316, "along_max": 0.592,
          "cross_mean": 0.145, "cross_p95": 0.280, "cross_max": 0.339, "unb_mean": 0.096, "unb_p95": 0.230, "unb_max": 0.395,
          "z_p95": 0.049, "z_max": 0.080, "tilt_mean": 3.1, "tilt_p95": 8.2, "tilt_max": 10.2, "acc_mean": 0.56, "acc_p95": 1.47,
          "acc_max": 1.81, "ekf_gps_mean": 0.35, "ekf_gps_max": 0.67, "yaw_med": -4.2, "yaw_lo": -10.8, "yaw_hi": -2.6,
          "gps_hz": 5.0, "ref_speed_max": 1.49}


def load(run: str) -> dict:
    return json.load(open(os.path.join(run, "analysis.json"), encoding="utf-8"))


def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or d.get(k) is None:
            return default
        d = d[k]
    return d


def fmt(x, n=2, plus=False):
    if x is None:
        return "–"
    return f"{x:+.{n}f}" if plus else f"{x:.{n}f}"


def w1_rows(a: dict) -> list:
    """LOG414 와 같은 양을 기체마다 한 줄씩."""
    rows = []
    for k, v in sorted(a["vehicle"].items()):
        tr, u = a["track"][k], v.get("ulog") or {}
        rows.append({"uav": k, "h_mean": g(tr, "ref_h", "mean"), "h_rms": g(tr, "ref_h", "rms"), "h_p95": g(tr, "ref_h", "p95"),
                     "h_max": g(tr, "ref_h", "max"), "along_mean": g(tr, "ref_along", "mean"), "along_p95": g(tr, "ref_along", "p95"),
                     "along_max": g(tr, "ref_along", "max"), "cross_mean": g(tr, "ref_cross", "mean"), "cross_p95": g(tr, "ref_cross", "p95"),
                     "cross_max": g(tr, "ref_cross", "max"), "place_mean": g(tr, "spot_h", "mean"), "place_p95": g(tr, "spot_h", "p95"),
                     "place_max": g(tr, "spot_h", "max"), "unb_mean": g(tr, "spot_h_unbiased", "mean"),
                     "unb_p95": g(tr, "spot_h_unbiased", "p95"), "unb_max": g(tr, "spot_h_unbiased", "max"),
                     "z_p95": g(tr, "height", "p95"), "z_max": g(tr, "height", "max"), "tilt_mean": g(v, "tilt_deg", "mean"),
                     "tilt_p95": g(v, "tilt_deg", "p95"), "tilt_max": g(v, "tilt_deg", "max"), "acc_mean": g(v, "acc_cmd_h", "mean"),
                     "acc_p95": g(v, "acc_cmd_h", "p95"), "acc_max": g(v, "acc_cmd_h", "max"),
                     "ekf_gps_mean": g(u, "ekf_minus_gps", "mean"), "ekf_gps_max": g(u, "ekf_minus_gps", "max"),
                     "yaw_med": g(u, "yaw_ekf_minus_gsf_deg", "median"), "yaw_lo": g(u, "yaw_ekf_minus_gsf_deg", "min"),
                     "yaw_hi": g(u, "yaw_ekf_minus_gsf_deg", "max"), "gps_hz": g(u, "gps", "rate_hz"),
                     "mag_frac": max([g(u, "flags", f, "on_frac_mission", default=0.0) or 0.0 for f in ("cs_mag", "cs_mag_hdg", "cs_mag_3d")]),
                     "yaw_align_s": g(u, "flags", "cs_yaw_align", "first_on_s"), "t0": v.get("mission_t0_px4_s")})
    return rows


W1_LINES = [("horizontal error to the reference: mean / 95 % / max [m]", ("h_mean", "h_p95", "h_max"), 3),
            ("  along the path: mean / 95 % / max", ("along_mean", "along_p95", "along_max"), 3),
            ("  across the path: mean / 95 % / max", ("cross_mean", "cross_p95", "cross_max"), 3),
            ("  mean vector removed: mean / 95 % / max", ("unb_mean", "unb_p95", "unb_max"), 3),
            ("height error: 95 % / max [m]", ("z_p95", "z_max"), 3),
            ("tilt: mean / 95 % / max [deg]", ("tilt_mean", "tilt_p95", "tilt_max"), 1),
            ("horizontal acceleration command: mean / 95 % / max [m/s2]", ("acc_mean", "acc_p95", "acc_max"), 2),
            ("EKF - GNSS position (constant part removed): mean / max [m]", ("ekf_gps_mean", "ekf_gps_max"), 2),
            ("heading EKF - GSF in the mission: median (min .. max) [deg]", ("yaw_med", "yaw_lo", "yaw_hi"), 1),
            ("GNSS rate [Hz]", ("gps_hz",), 1)]


def w1_table(runs: list) -> str:
    cols = [("real log414", LOG414)]
    for r in runs:
        a = load(r)
        for row in w1_rows(a):
            cols.append((f"{os.path.basename(os.path.normpath(r)).split('_')[0]} UAV {row['uav']}", row))
    out = ["| quantity | " + " | ".join(c for c, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    for name, keys, n in W1_LINES:
        cells = []
        for _, d in cols:
            v = [d.get(k) for k in keys]
            cells.append(f"{fmt(v[0], n, True)} ({fmt(v[1], n, True)} .. {fmt(v[2], n, True)})" if keys[0] == "yaw_med"
                         else " / ".join(fmt(x, n) for x in v))
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("| compass fused in the mission (fraction of time) | – (off) | " + " | ".join(
        fmt(d.get("mag_frac"), 2) for _, d in cols[1:]) + " |")
    out.append("| heading first aligned / mission start [s, PX4 time] | 10.05 after arming | " + " | ".join(
        f"{fmt(d.get('yaw_align_s'), 1)} / {fmt(d.get('t0'), 1)}" for _, d in cols[1:]) + " |")
    return "\n".join(out)


def run_row(a: dict) -> str:
    m, ta = a.get("metrics", {}), a.get("track_all", {})
    name = os.path.basename(os.path.normpath(a["run"]))
    trips = [f"UAV {k}: {v.get('trip')}" for k, v in sorted(a["vehicle"].items()) if v.get("trip")]
    notst = [k for k, v in sorted(a["vehicle"].items()) if not v.get("started")]
    stop = "; ".join(trips) or ("not started: " + ",".join(notst) if notst else "none")
    tilt = max([g(v, "tilt_deg", "max", default=0.0) for v in a["vehicle"].values()] or [0.0])
    ld = m.get("link_delay") or {}
    return (f"| {name} | {m.get('controller')} / {m.get('att')} | {len(a['vehicle'])} | "
            f"{'–' if not m.get('attack_key') else str(g(a, 'mission', 'attack_on_s', default=0.0))[:5] + '–' + str(g(a, 'mission', 'attack_off_s', default=0.0))[:5] + ' s'} | "
            f"{fmt(ld.get('ms'), 1) if ld.get('ms') else '–'} | "
            f"{fmt(g(ta, 'spot_h', 'mean'), 3)} / {fmt(g(ta, 'spot_h', 'rms'), 3)} / {fmt(g(ta, 'spot_h', 'p95'), 3)} / {fmt(g(ta, 'spot_h', 'max'), 3)} | "
            f"{fmt(g(ta, 'spot_h_attack', 'mean'), 3)} / {fmt(g(ta, 'spot_h_attack', 'max'), 3)} | "
            f"{fmt(g(ta, 'spot_h_outside', 'mean'), 3)} / {fmt(g(ta, 'spot_h_outside', 'max'), 3)} | "
            f"{fmt(g(a, 'formation', 'error', 'mean'), 3)} / {fmt(g(a, 'formation', 'error', 'max'), 3)} | "
            f"{fmt(g(a, 'formation', 'min_sep_m'), 2)} | {fmt(tilt, 1)} | {stop} |")


RUN_HEAD = ("| run | position / attitude | vehicles | attack | link buffer [ms] | distance to its place: mean / RMS / 95 % / max [m] | "
            "in the attack: mean / max | outside: mean / max | formation error: mean / max [m] | closest pair [m] | max tilt [deg] | stop |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|---|")


CT_HEAD = ("| run | SMC values | flight | buffer ms + jitter | sample -> FC torque: mean / p95 / max [ms] (share of 5 ms bins) | stop | "
           "attitude error rms roll / pitch [deg] | max roll / pitch [deg] | pitch mean [deg] | gyro 0.8-4 Hz roll / pitch [rad/s] | "
           "torque limit ticks [%] | max tilt [deg] | position error mean / max [m] |\n|" + "---|" * 13)


def ct_row(a: dict, n: str = "1") -> str:
    """link delay 를 넣은 attitude SMC + DOB run (C-T, C-P) 의 기체 하나: 튜닝 표의 한 줄."""
    v = a["vehicle"][n]
    ao = v.get("att_ours") or {}
    uo = v.get("ulog_ours") or {}
    dl = uo.get("torque_sp_minus_sample_ms") or {}
    gy = uo.get("gyro_0p8_4hz_rad_s") or {}
    ld = v.get("link_delay") or {}
    name = os.path.basename(a["run"].rstrip("/"))
    cand = next((c for c in ("O10", "O0", "O4", "L3", "F") if f"_{c}_" in name or name.endswith(f"_{c}")), "?")
    share = ", ".join(f"{k} ms {100 * x:.0f} %" for k, x in (dl.get("share") or {}).items() if x >= 0.005)
    tr = a["track"][n]["spot_h"]
    stop = v.get("trip") or ("aborted" if v.get("aborted") else "none")
    buf = "-" if not ld else f"{fmt(ld.get('ms'), 1)} + {fmt(ld.get('jitter_ms'), 1)}"
    fl = "hover" if "hover" in name else ("VU1" if len(a["vehicle"]) == 1 else "VU")
    er, em = ao.get("err_rms_deg") or {}, ao.get("err_max_deg") or {}
    return (f"| {name} (UAV {n}) | {cand} | {fl} | {buf} | {fmt(dl.get('mean'), 1)} / {fmt(dl.get('p95'), 1)} / {fmt(dl.get('max'), 1)} ({share}) | "
            f"{stop} | {fmt(er.get('roll'))} / {fmt(er.get('pitch'))} | {fmt(em.get('roll'), 1)} / {fmt(em.get('pitch'), 1)} | "
            f"{fmt((ao.get('err_mean_deg') or {}).get('pitch'), 2, plus=True)} | {fmt(gy.get('roll'), 3)} / {fmt(gy.get('pitch'), 3)} | "
            f"{fmt(100 * ao['torque_clip_frac'], 1) if ao.get('torque_clip_frac') is not None else '-'} | {fmt(ao.get('max_tilt_deg'), 1)} | "
            f"{fmt(tr.get('mean'))} / {fmt(tr.get('max'))} |")


TRIM_HEAD = ("| run | attitude | flight | trim wander set [rad/s2 within 4 s] | torque (0.7 Hz low-pass) as rad/s2, change within 4 s: "
             "median / max, roll ; pitch | stop | seconds flown | attitude error rms roll / pitch [deg] | max roll / pitch [deg] | "
             "DOB |d_hat| max roll / pitch (clamp) [rad/s2] | DOB at its clamp roll / pitch [%] | torque limit ticks [%] | "
             "gyro 0.8-4 Hz roll / pitch [rad/s] | max tilt [deg] | position error mean / max [m] |\n|" + "---|" * 15)


def trim_row(a: dict, n: str = "1") -> str:
    """trim torque 흔들림을 넣은 run 의 기체 하나 (attitude PX4 또는 자체 SMC + DOB)."""
    v, m = a["vehicle"][n], a.get("metrics") or {}
    ao = v.get("att_ours") or {}
    ours = bool(ao)
    ul = (v.get("ulog_ours") if ours else v.get("ulog")) or {}
    tr_ = ul.get("trim_rad_s2") or {}
    gy = ul.get("gyro_0p8_4hz_rad_s") or {}
    name = os.path.basename(a["run"].rstrip("/"))
    cand = next((c for c in ("O10", "O0", "O4", "L3", "F") if f"_{c}_" in name or name.endswith(f"_{c}")), "?")
    tw = (m.get("trim_wander") or {}).get("pp_rad_s2")
    seen = " ; ".join(f"{fmt((tr_.get(ax) or {}).get('win4s_median'), 1)} / {fmt((tr_.get(ax) or {}).get('win4s_max'), 1)}" for ax in ("roll", "pitch"))
    stop = v.get("trip") or ("aborted" if v.get("aborted") else "none")
    if ours:
        er, ex, sec = ao.get("err_rms_deg") or {}, ao.get("err_max_deg") or {}, ao.get("seconds")
    else:
        e = v.get("att_err_mission_deg") or {}
        er, ex, sec = e.get("rms") or {}, e.get("max") or {}, (a.get("mission") or {}).get("t_end_s")
    db = ao.get("dob") or {}
    dmx = "-" if not db else f"{db['max'][0]:.1f} / {db['max'][1]:.1f} ({db['d_max'][0]:g} / {db['d_max'][1]:g})"
    dlim = "-" if not db else f"{100 * db['at_limit_frac'][0]:.0f} / {100 * db['at_limit_frac'][1]:.0f}"
    fl = "hover" if "hover" in name else ("VU1" if len(a["vehicle"]) == 1 else "VU")
    tk = (a.get("track") or {}).get(n, {}).get("spot_h") or {}
    tilt = ao.get("max_tilt_deg") if ours else (v.get("tilt_deg") or {}).get("max")
    return (f"| {name}" + (f" (UAV {n})" if len(a["vehicle"]) > 1 else "") + f" | {'SMC + DOB ' + cand if ours else 'PX4'} | {fl} | "
            f"{'-' if not tw else ' / '.join(f'{x:g}' for x in tw)} | {seen} | {stop} | {fmt(sec, 1)} | {fmt(er.get('roll'))} / {fmt(er.get('pitch'))} | "
            f"{fmt(ex.get('roll'), 1)} / {fmt(ex.get('pitch'), 1)} | {dmx} | {dlim} | "
            f"{fmt(100 * ao['torque_clip_frac'], 1) if ao.get('torque_clip_frac') is not None else '-'} | {fmt(gy.get('roll'), 3)} / {fmt(gy.get('pitch'), 3)} | "
            f"{fmt(tilt, 1)} | {fmt(tk.get('mean'))} / {fmt(tk.get('max'))} |")


# 이 SITL 에서 attitude run 의 통과 기준. 실기 시험 단계의 기준에서 두 한계만 넓혔다. noise 0.75 의 이 SITL 에서는
# PX4 자체 attitude loop 도 이미 실기 한계에 닿아 있기 때문이다 (A, B 묶음, 기체 24 대분의 SITL 결과):
#   gyro 0.8-4 Hz     실기 기준 0.08 rad/s. 여기서 PX4 attitude 가 0.04 ~ 0.08 (position PX4 PID / LQI / MPC) 이라 두 배인 0.16
#   시작 전 drift     실기 기준 0.1 m (넘기기 전 3 s 동안의 위치 오차 변화). 여기서 PX4 attitude 가 0.05 ~ 0.27 m 라 0.3
# 제안 기준이며 확정된 값은 아니다.
CRIT = {"att_rms_deg": 2.0, "att_max_deg": 10.0, "pitch_mean_deg": 1.0, "gyro_rad_s": 0.16, "torque_clip_pct": 1.0, "pre_go_change_m": 0.3}
CRIT_HEAD = ("| run | UAV | stop | attitude error rms roll / pitch [deg] (<= 2) | max [deg] (<= 10) | pitch mean [deg] (<= 1) | "
             "gyro 0.8-4 Hz roll / pitch [rad/s] (<= 0.16; real list 0.08) | torque limit ticks [%] (<= 1) | "
             "position error change in the 3 s before the start [m] (<= 0.3; real list 0.1) | fails |\n|" + "---|" * 10)


def crit_row(a: dict, n: str) -> str:
    v = a["vehicle"][n]
    ao = v.get("att_ours") or {}
    gy = ((v.get("ulog_ours") if ao else v.get("ulog")) or {}).get("gyro_0p8_4hz_rad_s") or {}
    if ao:
        er, ex, pm, clip = ao.get("err_rms_deg") or {}, ao.get("err_max_deg") or {}, (ao.get("err_mean_deg") or {}).get("pitch"), ao.get("torque_clip_frac")
    else:                                                    # PX4 가 attitude 를 날린 run: mission 동안 companion Theta_d 기준 오차
        e = v.get("att_err_mission_deg") or {}
        er, ex, pm, clip = e.get("rms") or {}, e.get("max") or {}, None, None
    pre = (v.get("pre_go_3s") or {}).get("err_change_m")
    stop = v.get("trip") or ("aborted" if v.get("aborted") else ("not started" if v.get("started") is False else "none"))
    bad = []
    def chk(name, val, lim):                                 # noqa: E306
        if val is not None and val > lim:
            bad.append(name)
    if stop != "none":
        bad.append("stop")
    chk("rms", max(er.get("roll", 0.0), er.get("pitch", 0.0)) if er else None, CRIT["att_rms_deg"])
    chk("max", max(ex.get("roll", 0.0), ex.get("pitch", 0.0)) if ex else None, CRIT["att_max_deg"])
    chk("pitch mean", abs(pm) if pm is not None else None, CRIT["pitch_mean_deg"])
    chk("gyro", max(gy.get("roll", 0.0), gy.get("pitch", 0.0)) if gy else None, CRIT["gyro_rad_s"])
    chk("torque limit", 100.0 * clip if clip is not None else None, CRIT["torque_clip_pct"])
    chk("pre-start drift", pre, CRIT["pre_go_change_m"])
    return (f"| {os.path.basename(a['run'].rstrip('/'))} | {n} | {stop} | {fmt(er.get('roll'))} / {fmt(er.get('pitch'))} | "
            f"{fmt(ex.get('roll'), 1)} / {fmt(ex.get('pitch'), 1)} | {fmt(pm, 2, plus=True) if pm is not None else '-'} | "
            f"{fmt(gy.get('roll'), 3)} / {fmt(gy.get('pitch'), 3)} | {fmt(100.0 * clip, 1) if clip is not None else '-'} | {fmt(pre)} | "
            f"{', '.join(bad) if bad else 'none'} |")


VEH_HEAD = ("| run | UAV | distance to its place: mean / RMS / 95 % / max [m] | in the attack: mean / max | outside: mean / max | "
            "to the reference: mean / 95 % / max [m] | height error max [m] | EKF - GNSS mean / max [m] | yaw EKF - GSF median [deg] | "
            "tilt 95 % / max [deg] | stop |\n|" + "---|" * 11)


def veh_rows(a: dict) -> list:
    """기체별 줄, 이어서 세 대를 합친 줄의 추종 표."""
    name = os.path.basename(a["run"].rstrip("/"))
    out = []
    for n in sorted(a["track"]):
        t, v = a["track"][n], a["vehicle"][n]
        ia, oa = t.get("spot_h_attack") or {}, t.get("spot_h_outside") or {}
        u = v.get("ulog") or {}
        eg, yw = u.get("ekf_minus_gps") or {}, u.get("yaw_ekf_minus_gsf_deg") or {}
        td = v.get("tilt_deg") or {}
        stop = v.get("trip") or ("aborted" if v.get("aborted") else "none")
        out.append(f"| {name} | {n} | {fmt(t['spot_h']['mean'], 3)} / {fmt(t['spot_h']['rms'], 3)} / {fmt(t['spot_h']['p95'], 3)} / {fmt(t['spot_h']['max'], 3)} | "
                   f"{fmt(ia.get('mean'), 3)} / {fmt(ia.get('max'), 3)} | {fmt(oa.get('mean'), 3)} / {fmt(oa.get('max'), 3)} | "
                   f"{fmt(t['ref_h']['mean'], 3)} / {fmt(t['ref_h']['p95'], 3)} / {fmt(t['ref_h']['max'], 3)} | {fmt(t['height']['max'], 3)} | "
                   f"{fmt(eg.get('mean'))} / {fmt(eg.get('max'))} | {fmt(yw.get('median'), 1, plus=True)} | {fmt(td.get('p95'), 1)} / {fmt(td.get('max'), 1)} | {stop} |")
    ta = a["track_all"]
    ia, oa = ta.get("spot_h_attack") or {}, ta.get("spot_h_outside") or {}
    out.append(f"| {name} | all | {fmt(ta['spot_h']['mean'], 3)} / {fmt(ta['spot_h']['rms'], 3)} / {fmt(ta['spot_h']['p95'], 3)} / {fmt(ta['spot_h']['max'], 3)} | "
               f"{fmt(ia.get('mean'), 3)} / {fmt(ia.get('max'), 3)} | {fmt(oa.get('mean'), 3)} / {fmt(oa.get('max'), 3)} | "
               f"{fmt(ta['ref_h']['mean'], 3)} / {fmt(ta['ref_h']['p95'], 3)} / {fmt(ta['ref_h']['max'], 3)} | – | – | – | – | – |")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w1", nargs="+", default=None, metavar="RUN")
    ap.add_argument("--runs", nargs="+", default=None, metavar="RUN", help="이 run 폴더만 (기본: analysis.json 이 있는 모든 run)")
    ap.add_argument("--ct", nargs="+", default=None, metavar="RUN", help="link delay 를 넣은 attitude SMC + DOB run 의 튜닝 표")
    ap.add_argument("--trim", nargs="+", default=None, metavar="RUN", help="trim torque 흔들림 run 의 표 (attitude PX4 또는 자체 SMC + DOB)")
    ap.add_argument("--criteria", nargs="+", default=None, metavar="RUN", help="run 의 기체마다 SITL 통과 기준 (CRIT) 판정")
    ap.add_argument("--vehicles", nargs="+", default=None, metavar="RUN", help="기체별 추종 표 (세 대를 합친 줄 포함)")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)
    if a.w1:
        print(w1_table(a.w1))
        return 0
    if a.vehicles:
        rows = [VEH_HEAD]
        for r in a.vehicles:
            rows += veh_rows(load(r))
        txt = "\n".join(rows)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        print(txt)
        return 0
    if a.criteria:
        rows = [CRIT_HEAD]
        for r in a.criteria:
            d = load(r)
            rows += [crit_row(d, n) for n in sorted(d["vehicle"])]
        txt = "\n".join(rows)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        print(txt)
        return 0
    if a.trim:
        rows = [TRIM_HEAD]
        for r in a.trim:
            d = load(r)
            rows += [trim_row(d, n) for n in sorted(d["vehicle"])]
        txt = "\n".join(rows)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        print(txt)
        return 0
    if a.ct:
        rows = [CT_HEAD]
        for r in a.ct:
            d = load(r)
            rows += [ct_row(d, n) for n in sorted(d["vehicle"])]
        txt = "\n".join(rows)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        print(txt)
        return 0
    runs = a.runs or sorted(os.path.dirname(f) for f in glob.glob(os.path.join(BASE, "*", "analysis.json")))
    lines = [RUN_HEAD] + [run_row(load(r)) for r in runs]
    txt = "\n".join(lines)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
