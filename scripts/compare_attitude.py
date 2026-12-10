#!/usr/bin/env python3
"""attitude 제어기 비교를 표준 비교 그림 형식으로 그린다(numpy plant).

시나리오마다 position loop 는 고정하고 attitude 제어기만 바꾼다:
    ① 공격 없음                  position LQI
    ② 자기 기준 최악 공격 γ      position H∞   (acceleration command 에 w = L_K e, attack/worst_case.py)
attitude 제어기마다 그림 한 장(px4 = PX4 자체 attitude PID 의 numpy 모사, wiring att; lqr | lqi | sdre |
sdre_lqi = 자체 제어기, wiring C). 두 블록이 두 시나리오이고, 블록마다 왼쪽에 3D 경로, 오른쪽에 위치 오차 |e| 와
그 아래 attitude 오차를 둔다. 표준 비교 그림에 attitude 패널 하나를 더한 꼴이다.
attitude 오차 = 기체 자세와 역산 명령 Theta_d 사이의 roll/pitch 거리(로그 열 th*, thdraw*). PX4 를 포함해 모든
제어기에 같은 양이다. metrics 의 rms_att_deg 는 자체 제어기만 추종하는 필터된 기준 z1 에 대해 잰 값이라 표에 따로 적는다.

    python3 scripts/compare_attitude.py                                   # px4 lqr lqi sdre, position 50 Hz
    python3 scripts/compare_attitude.py --pos-hz 100 --att-controllers lqi
    python3 scripts/compare_attitude.py --sensor-noise real
출력: results/compare_att/<traj>_<clean|noise>_pos<hz>/  fig_<att>.png, table.md, table.csv, runs/.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from common.logging import read_log  # noqa: E402
from compare_attack import TNAME, attack_ratio, classify, err_stats, load, window  # noqa: E402

ANAME = {"px4": "PX4 PID", "lqr": "LQR", "lqi": "LQI", "sdre": "SDRE", "sdre_lqi": "SDRE-LQI", "baseline_pd": "PD"}
ARGS_FILE = "compare_args.json"
SAVED = ("att_controllers", "gamma", "traj", "duration", "window", "pos_hz", "sensor_noise", "sensor_noise_scale", "profile")
# (key, position 제어기, attack 여부). hinf_none 은 ② 줄의 회색 기준선으로만 쓴다
RUNS = (("lqi_none", "lqi", False), ("hinf_none", "hinf", False), ("hinf_atk", "hinf", True))


def command(a, att, pos, attacked, out):
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--mode", "numpy", "--profile", a.profile,
           "--controller", pos, "--att-controller", att, "--traj", a.traj, "--duration", f"{a.duration:g}", "--out", out]
    if att == "px4":                                          # PX4 가 attitude 를 맡으므로 자체 토크는 명령이 아니다
        cmd += ["--wiring", "att"]
    if a.pos_hz:
        cmd += ["--pos-hz", str(a.pos_hz)]
    if a.sensor_noise:
        cmd += ["--sensor-noise", a.sensor_noise]
    if a.sensor_noise_scale is not None:
        cmd += ["--sensor-noise-scale", f"{a.sensor_noise_scale:g}"]
    if attacked:
        t0, t1 = a.window
        cmd += ["--attack", "opt", "--set", "attack.gain=1.0", "--set", "attack.opt.scale=1.0",
                "--set", "attack.opt.source=own", "--set", f"attack.opt.gamma={a.gamma:g}",
                "--set", f"attack.window.t0={t0:g}", "--set", f"attack.window.t1={t1:g}"]
    return cmd


def run_all(a, out_dir):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    for c in a.att_controllers:
        f = os.path.join(out_dir, f"fig_{c}.png")
        if os.path.exists(f):
            os.remove(f)
    with open(os.path.join(out_dir, ARGS_FILE), "w", encoding="utf-8") as f:
        json.dump({k: getattr(a, k) for k in SAVED}, f, ensure_ascii=False, indent=1)
    jobs = [(c, k, pos, atk) for c in a.att_controllers for k, pos, atk in RUNS]

    def one(job):
        c, k, pos, atk = job
        d = os.path.join(out_dir, "runs", f"{c}_{k}")
        with open(d + ".log", "w", encoding="utf-8") as f:
            rc = subprocess.run(command(a, c, pos, atk, d), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        return c, k, classify(rc, d + ".log")

    status = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for c, k, st in ex.map(one, jobs):
            status[(c, k)] = st
            print(f"[compare_attitude] {c:8s} {k:9s} {st}")
    with open(os.path.join(out_dir, "runs", "status.json"), "w", encoding="utf-8") as f:
        json.dump({f"{c}|{k}": v for (c, k), v in status.items()}, f, indent=1)
    return status


def load_att(d):
    """compare_attack.load 에 attitude 신호를 더한다. e_cmd = 역산 명령까지의 roll/pitch 오차 [deg]."""
    R = load(d)
    L = read_log(os.path.join(d, "run.csv"))
    th = np.c_[L["th1"], L["th2"]].astype(float)
    cmd = np.c_[L["thdraw1"], L["thdraw2"]].astype(float)
    R["e_cmd"] = np.degrees(np.linalg.norm(th - cmd, axis=1))
    R["tilt"] = np.degrees(np.arccos(np.clip(np.cos(th[:, 0]) * np.cos(th[:, 1]), -1.0, 1.0)))
    return R


def att_stats(R):
    k = (R["t"] >= R["settle"]) & np.isfinite(R["e_cmd"])
    if not k.any():
        return float("nan"), float("nan")
    return float(np.sqrt(np.mean(R["e_cmd"][k] ** 2))), float(np.max(R["e_cmd"][k]))


def load_ok(out_dir, ctrls, status):
    return {(c, k): load_att(os.path.join(out_dir, "runs", f"{c}_{k}"))
            for c in ctrls for k, _, _ in RUNS if status.get((c, k)) in ("ok", "diverged")}


def rows_of(a):
    return [("lqi_none", None, "① 공격 없음 · 위치 LQI"),
            ("hinf_atk", "hinf_none", f"② 최악 공격  공격 γ {a.gamma:g} · 위치 H∞  (w = L_K e, 자기 기준)")]


def plot(a, out_dir, ctrls, status):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from plot_track import BAND, GRID, INK, INK2, SURF, _style
    _style(plt)
    ATK_LINE, ATK_BAND, BASE = "#eb6834", "#f6e3d9", "#bdbab3"
    R = load_ok(out_dir, ctrls, status)
    clean = [k for k, Rr in R.items() if not Rr["diverged"]] or list(R)
    rows = rows_of(a)
    ylim_p, ylim_a = {}, {}
    for key, _, _ in rows:
        vp = [float(np.nanmax(err_stats(R[(c, key)])[0])) for c in ctrls if (c, key) in clean]
        va = [float(np.nanmax(R[(c, key)]["e_cmd"][R[(c, key)]["t"] >= R[(c, key)]["settle"]])) for c in ctrls if (c, key) in clean]
        ylim_p[key] = 1.45 * max(vp) if vp else 1.0
        ylim_a[key] = 1.45 * max(va) if va else 1.0
    E = np.concatenate([np.r_[R[k]["p"][:, 1], R[k]["r"][:, 1]] for k in clean])
    N = np.concatenate([np.r_[R[k]["p"][:, 0], R[k]["r"][:, 0]] for k in clean])
    U = np.concatenate([np.r_[-R[k]["p"][:, 2], -R[k]["r"][:, 2]] for k in clean])
    cE, cN, cU = (E.max() + E.min()) / 2, (N.max() + N.min()) / 2, (U.max() + U.min()) / 2
    h = max(np.ptp(E), np.ptp(N)) / 2 * 1.08
    hz = max(np.ptp(U) / 2 * 1.3, 0.35 * h)
    noise = (f" · 센서 잡음 {a.sensor_noise}" + (f" ×{a.sensor_noise_scale:g}" if a.sensor_noise_scale not in (None, 1.0) else "")
             if a.sensor_noise else "")
    files = []
    for c in ctrls:
        if (c, "lqi_none") not in R:
            continue
        fig = plt.figure(figsize=(12.5, 6.0 * len(rows)), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0.01, 1, 1 - 0.06 * 2 / len(rows)), h_pad=0.08)
        gs = fig.add_gridspec(2 * len(rows), 3, width_ratios=[1.0, 0.13, 1.3])   # 시나리오마다 3D | |e| 와 그 아래 attitude 오차
        summ = []
        for r, (key, base_key, title) in enumerate(rows):
            a3 = fig.add_subplot(gs[2 * r:2 * r + 2, 0], projection="3d")
            ae = fig.add_subplot(gs[2 * r, 2])
            aa = fig.add_subplot(gs[2 * r + 1, 2])
            ae.set_title(title, loc="left", fontsize=11.5)
            aa.set_title("자세 오차: 롤·피치가 역산 명령 Θ_d 에서 벗어난 크기", loc="left", fontsize=10.5, fontweight="normal")
            if (c, key) not in R:
                for ax_ in (a3, ae, aa):
                    ax_.set_axis_off()
                ae.text(0.5, 0.5, f"실행 안 됨: {status.get((c, key))}", ha="center", va="center", fontsize=13,
                        color=INK, transform=ae.transAxes)
                summ.append(f"{'②' if base_key else '①'} {status.get((c, key))}")
                continue
            Rr = R[(c, key)]
            t = Rr["t"]
            pE, pN, pU = Rr["p"][:, 1], Rr["p"][:, 0], -Rr["p"][:, 2]
            a3.plot(Rr["r"][:, 1], Rr["r"][:, 0], -Rr["r"][:, 2], color=INK2, lw=0.9, ls=(0, (4, 3)), label="기준")
            aw = window(Rr)
            on = (t >= aw[0]) & (t <= aw[1]) if aw else np.zeros_like(t, bool)
            off = np.where(on, np.nan, 1.0)
            a3.plot(pE * off, pN * off, pU * off, color=INK, lw=1.2, label="실제")
            if on.any():
                onm = np.where(on, 1.0, np.nan)
                a3.plot(pE * onm, pN * onm, pU * onm, color=ATK_LINE, lw=1.4, label="실제 (공격 중)")
            a3.set_xlim(cE - h, cE + h); a3.set_ylim(cN - h, cN + h); a3.set_zlim(cU - hz, cU + hz)
            a3.set_box_aspect((1, 1, hz / h), zoom=0.8)          # 패널 두 줄에 걸치므로 라벨이 안에 들어오게 줄인다
            a3.set_xlabel("동 E [m]", labelpad=1); a3.set_ylabel("북 N [m]", labelpad=1); a3.set_zlabel("고도 [m]", labelpad=1)
            a3.view_init(elev=30, azim=-60); a3.tick_params(labelsize=7.5, pad=0)
            a3.zaxis.set_major_locator(MaxNLocator(3)); a3.xaxis.set_major_locator(MaxNLocator(5))
            a3.yaxis.set_major_locator(MaxNLocator(5))
            for ax_ in (a3.xaxis, a3.yaxis, a3.zaxis):
                ax_.pane.set_facecolor(SURF); ax_.pane.set_edgecolor(GRID); ax_._axinfo["grid"]["color"] = GRID
            a3.legend(loc="upper left", fontsize=8, handlelength=1.6)
            n, rms, mx = err_stats(Rr)
            arms, amx = att_stats(Rr)
            base = R.get((c, base_key)) if base_key else None
            for ax_ in (ae, aa):
                if Rr["settle"] > 0:
                    ax_.axvspan(t[0], Rr["settle"], color=BAND, lw=0, zorder=0)
                if aw:
                    ax_.axvspan(aw[0], aw[1], color=ATK_BAND, lw=0, zorder=0)
                ax_.set_xlim(0, a.duration)
                ax_.grid(True, axis="y"); ax_.spines[["top", "right"]].set_visible(False)
            if base is not None:
                ae.plot(base["t"], err_stats(base)[0], color=BASE, lw=1.1, label=f"공격 없음 (RMS {err_stats(base)[1]:.3f})")
                aa.plot(base["t"], base["e_cmd"], color=BASE, lw=1.1, label=f"공격 없음 (RMS {att_stats(base)[0]:.3f}°)")
            ae.plot(t, n, color=INK, lw=1.3, label="|e| (참값)")
            div = f" · 발산 t = {Rr['t_end']:.1f} s" if Rr["diverged"] else ""
            ae.axhline(rms, color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"RMS {rms:.3f} m · 최대 {mx:.3f} m{div}")
            ae.set_ylim(0, ylim_p[key]); ae.set_ylabel("|e| [m]"); ae.legend(loc="upper right", fontsize=8.5)
            aa.plot(t, Rr["e_cmd"], color=INK, lw=1.0, label="|Θ − Θ_d|")
            aa.axhline(arms, color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"RMS {arms:.3f}° · 최대 {amx:.3f}°")
            aa.set_ylim(0, ylim_a[key]); aa.set_ylabel("자세 오차 [deg]"); aa.legend(loc="upper right", fontsize=8.5)
            aa.set_xlabel("t [s]"); ae.tick_params(labelbottom=False)
            summ.append(f"{'②' if base_key else '①'} 위치 {rms:.3f} m, 자세 {arms:.3f}°{' (발산)' if Rr['diverged'] else ''}")
        cfg0 = R[(c, "lqi_none")]["cfg"]
        rate = cfg0["position"]["rate_hz"]
        att_s = "PX4 자세 PID(numpy 흉내)" if c == "px4" else f"자세 {ANAME.get(c, c)} (배선 C, 100 Hz)"
        top = 1 - 0.008 * 2 / len(rows)
        fig.text(0.01, top, f"{att_s} · {TNAME.get(a.traj, a.traj)} {a.duration:g} s{noise}",
                 ha="left", va="top", fontsize=15, fontweight="bold")
        t0, t1 = a.window
        fig.text(0.01, top - 0.022 * 2 / len(rows), "참값 RMS  " + "  ·  ".join(summ)
                 + f"      위치 {rate} Hz · 자세 100 Hz · 공격 {t0:g}–{t1:g} s (주황) · 회색 띠: 처음 {R[(c, 'lqi_none')]['settle']:g} s",
                 ha="left", va="top", fontsize=9.5, color=INK2)
        f = os.path.join(out_dir, f"fig_{c}.png")
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)
    return files


def table(a, out_dir, ctrls, status):
    R = load_ok(out_dir, ctrls, status)
    head = ["자세 제어기", "① 위치 RMS (최대) [m]", "① 자세 RMS (최대) [deg]", "② 위치 RMS (최대) [공격 몫] [m]",
            "② 자세 RMS (최대) [deg]", "② 공격/피드백", "기준 추종 rms_att ① / ② [deg]", "최대 기울기 ②"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = []
    for c in ctrls:
        row = {"att_controller": c}
        cells = [ANAME.get(c, c)]
        for key, tag in (("lqi_none", "s1"), ("hinf_atk", "s2")):
            if (c, key) not in R:
                st = status.get((c, key))
                row[f"{tag}_status"] = st
                cells += [f"실행 안 됨: {st}", "—"]
                continue
            Rr = R[(c, key)]
            _, rms, mx = err_stats(Rr)
            arms, amx = att_stats(Rr)
            row.update({f"{tag}_status": "diverged" if Rr["diverged"] else "ok", f"{tag}_pos_rms": rms, f"{tag}_pos_max": mx,
                        f"{tag}_att_rms": arms, f"{tag}_att_max": amx, f"{tag}_rms_att_ref": Rr["m"].get("rms_att_deg"),
                        f"{tag}_tilt_max": float(np.nanmax(Rr["tilt"]))})
            part = ""
            if key == "hinf_atk" and (c, "hinf_none") in R:
                rms0 = err_stats(R[(c, "hinf_none")])[1]
                row["s2_attack_part"] = float(np.sqrt(max(rms ** 2 - rms0 ** 2, 0.0)))
                row["s2_pos_rms_none"] = rms0
                part = f" [{row['s2_attack_part']:.3f}]"
            cells += [f"{rms:.3f} ({mx:.3f}){part}" + (" 발산" if Rr["diverged"] else ""), f"{arms:.3f} ({amx:.3f})"]
        if (c, "hinf_atk") in R:
            rw, ratio = attack_ratio(R[(c, "hinf_atk")])
            row.update({"s2_w_rms": rw, "s2_w_over_ufb": ratio})
            cells.append(f"{100 * ratio:.0f} %")
        else:
            cells.append("—")
        f3 = lambda v: "—" if v is None else f"{v:.3f}"  # noqa: E731
        cells.append(f"{f3(row.get('s1_rms_att_ref'))} / {f3(row.get('s2_rms_att_ref'))}")
        cells.append(f"{row['s2_tilt_max']:.1f}°" if "s2_tilt_max" in row else "—")
        lines.append("| " + " | ".join(cells) + " |")
        rows.append(row)
    ok = [r for r in rows if r.get("s2_status") == "ok" and r.get("s1_status") == "ok"]
    best = min(ok, key=lambda r: (round(r["s2_pos_rms"], 4), r["s1_pos_rms"]))["att_controller"] if ok else None
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "att_controller", k))
    with open(os.path.join(out_dir, "table.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    md = "\n".join(lines) + "\n"
    note = ("\n① 공격 없음, 위치 LQI.  ② 자기 기준 최악 공격(공격 γ %g), 위치 H∞.  위치: 참값 RMS·최대 (t ≥ settle), 공격 몫 = √(RMS² − RMS_없음²) "
            "(같은 자세 제어기, 위치 H∞, 공격 없음 대비).  자세: 롤·피치가 역산 명령 Θ_d 에서 벗어난 크기(모든 제어기에 같은 기준).  "
            "기준 추종 rms_att 는 실행 지표 그대로(필터된 기준 z₁ 대비. PX4 PID 는 z₁ 을 따르지 않으므로 참고만).  "
            "가장 좋은 것(② 위치 RMS 기준): %s\n" % (a.gamma, ANAME.get(best, best)))
    with open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8") as f:
        f.write(md + note)
    with open(os.path.join(out_dir, "best.json"), "w", encoding="utf-8") as f:
        json.dump({"best": best}, f)
    return md + note


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--att-controllers", nargs="+", default=["px4", "lqr", "lqi", "sdre"],
                    choices=("px4", "lqr", "lqi", "sdre", "sdre_lqi", "baseline_pd"))
    ap.add_argument("--gamma", type=float, default=2.0, help="시나리오 ② 의 attack gamma (position H-inf 기준 자기 최악 attack)")
    ap.add_argument("--traj", default="figure8")
    ap.add_argument("--duration", type=float, default=36.0)
    ap.add_argument("--window", nargs=2, type=float, default=[8.0, 30.0], metavar=("T0", "T1"))
    ap.add_argument("--pos-hz", type=int, choices=(50, 100), help="position 주기 (생략 = profile, 50). attitude 는 100 Hz 그대로")
    ap.add_argument("--sensor-noise", choices=("off", "pegasus", "real"), help="생략 = profile 의 vehicle sensor 블록")
    ap.add_argument("--sensor-noise-scale", type=float)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"))
    ap.add_argument("--name", help="results/compare_att 아래 폴더 이름 (기본 <traj>_<clean|noise>_pos<hz>)")
    ap.add_argument("--out", help="출력 폴더 (--name 보다 우선)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--plot-only", action="store_true", help="compare_args.json 에 저장된 설정으로 그림만 다시 그린다")
    a = ap.parse_args(argv)
    if a.sensor_noise_scale is not None and not a.sensor_noise:
        ap.error("--sensor-noise-scale needs --sensor-noise off|pegasus|real")
    a.profile = os.path.abspath(a.profile)
    noise = "clean" if not a.sensor_noise else a.sensor_noise + (f"x{a.sensor_noise_scale:g}" if a.sensor_noise_scale is not None else "")
    name = a.name or f"{a.traj}_{noise}_pos{a.pos_hz or 50}"
    out_dir = os.path.abspath(a.out or os.path.join(ROOT, "results", "compare_att", name))
    if a.plot_only:
        saved = json.load(open(os.path.join(out_dir, ARGS_FILE)))
        for k in SAVED:
            setattr(a, k, saved.get(k))
        st = json.load(open(os.path.join(out_dir, "runs", "status.json")))
        status = {tuple(k.split("|")): v for k, v in st.items()}
    else:
        status = run_all(a, out_dir)
    ctrls = [c for c in a.att_controllers if status.get((c, "lqi_none")) in ("ok", "diverged")]
    left = [c for c in a.att_controllers if c not in ctrls]
    for c in left:
        print(f"[compare_attitude] {c}: no-attack run {status.get((c, 'lqi_none'))} -> left out (see runs/{c}_lqi_none.log)")
    if not ctrls:
        return 1
    for f in plot(a, out_dir, ctrls, status):
        print(f"[compare_attitude] wrote {f}")
    print(table(a, out_dir, ctrls, status))
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
