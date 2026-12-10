#!/usr/bin/env python3
"""표준 attack 비교: position 제어기마다 그림 한 장 + 표 하나.

    python3 scripts/compare_attack.py                                   # lqr lqi hinf, gamma 2.0 1.6, figure8 36 s
    python3 scripts/compare_attack.py --sensor-noise real               # 같은 비교, 실기 추정 잡음 포함
    python3 scripts/compare_attack.py --controllers lqr lqi --name test # 일부 제어기만, 출력 폴더 따로
    python3 scripts/compare_attack.py --plot-only --name figure8_clean_px4   # 끝난 run 으로 그림만 다시

줄(고정 형식): (1) 공격 없음, (2) gammas[0] 의 자기 기준 최악 attack, (3) gammas[1] 의 자기 기준 최악 attack.
  자기 기준 최악 attack = attack.opt.source 'own', attack.gain 1 인 w = L_K e. 같은 게임 규칙에서 그 제어기를 가장
  해치는 attack 이다(attack/worst_case.py). gamma 가 작을수록 강하다. gamma 가 제어기의 폐루프 L2 이득 이하이면
  유계인 최악 attack 이 없으므로 그 줄은 빼지 않고 'unbounded' 로 표시한다.
제어기별 그림: 왼쪽은 참 위치의 3D 경로(attack 구간 주황), 오른쪽은 참 위치의 |e|(t) 와 RMS/최대
(t >= sim.settle_s), 공격 없는 |e| 는 회색, attack 구간은 음영. 한 묶음의 모든 제어기가 축 범위를 공유한다.
발산한 run 은 정지 시각을 적고 공유 축 범위 계산에서 뺀다.
표(table.md, table.csv): 참값 RMS 와 최대, 공격 없음 대비 변화, 구간 안 attack 크기 rms|w|/rms|u_fb|, run 이 실제로
쓴 K 의 폐루프 L2 이득(run 때 runs/<controller>_info.json 에 저장).
run 설정은 compare_args.json 에 저장한다. --plot-only 는 그 저장된 설정(라벨, 줄, 제어기)으로 다시 그린다.
run 은 main.py 의 numpy 전용 subprocess 다(평소처럼 nice / 단일 스레드 BLAS 접두어를 붙여 돌린다).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from common.logging import read_log  # noqa: E402

CNAME = {"lqr": "LQR", "lqi": "LQI", "hinf": "H∞", "baseline_pd": "PD"}
TNAME = {"figure8": "8자", "circle": "원", "hover": "호버", "lawnmower": "ㄹ자", "waypoint": "경유점"}
ARGS_FILE = "compare_args.json"
SAVED = ("controllers", "gammas", "traj", "duration", "window", "sensor_noise", "sensor_noise_scale", "att_controller",
         "wiring", "profile", "wind", "wind_dir", "wind_window")


def scenarios(gammas):
    return [("none", None)] + [(f"g{g:g}", g) for g in gammas]


def eff_wiring(a):
    return a.wiring or ("att" if a.att_controller == "px4" else None)


def command(a, ctrl, gamma, out):
    cmd = [sys.executable, os.path.join(ROOT, "main.py"), "--mode", "numpy", "--profile", a.profile,
           "--controller", ctrl, "--att-controller", a.att_controller, "--traj", a.traj,
           "--duration", f"{a.duration:g}", "--out", out]
    if eff_wiring(a):
        cmd += ["--wiring", eff_wiring(a)]
    if a.sensor_noise:
        cmd += ["--sensor-noise", a.sensor_noise]
    if a.sensor_noise_scale is not None:
        cmd += ["--sensor-noise-scale", f"{a.sensor_noise_scale:g}"]
    if a.wind:                                                # 모든 줄에 같은 바람 (numpy plant wind, plant/wind.py)
        wd = math.radians(a.wind_dir)
        mean = [round(a.wind * math.cos(wd), 6), round(a.wind * math.sin(wd), 6), 0.0]
        cmd += ["--set", "sim.wind.enable=true", "--set", f"sim.wind.mean_ned=[{mean[0]}, {mean[1]}, 0.0]",
                "--set", "sim.wind.sigma=[0.0, 0.0, 0.0]"]
        if a.wind_window:
            cmd += ["--set", f"sim.wind.t0={a.wind_window[0]:g}", "--set", f"sim.wind.t1={a.wind_window[1]:g}"]
    if gamma is not None:
        t0, t1 = a.window
        cmd += ["--attack", "opt", "--set", "attack.gain=1.0", "--set", "attack.opt.scale=1.0",
                "--set", "attack.opt.source=own", "--set", f"attack.opt.gamma={gamma:g}",
                "--set", f"attack.window.t0={t0:g}", "--set", f"attack.window.t1={t1:g}"]
    return cmd


def classify(rc, log_path):
    """ok | diverged | unbounded (gamma 가 L2 이득 이하) | refused | stub | error"""
    if rc == 0:
        return "ok"
    if rc == 3:
        return "diverged"
    if rc == 4:
        return "stub"
    if rc == 2:
        try:
            txt = open(log_path, encoding="utf-8").read()
        except OSError:
            txt = ""
        return "unbounded" if "no bounded worst attack" in txt else "refused"
    return "error"


def controller_info(a, ctrl, run_dir):
    """run 이 실제로 쓴 K 의 L2 이득과 설계 meta(그 run 의 config 가 가리키는 gains file). run 옆에 저장한다."""
    from attack.worst_case import game_rules, l2_gain
    from controllers.models import gains_file, load_gains
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config_resolved.yaml"))) or {}
    blk = (cfg.get("position") or {}).get(ctrl) or {}
    info = {"controller": ctrl, "l2_gain": None, "design_gamma": None, "K_row0": None}
    if "gains_file" in blk:
        dt = 1.0 / float(cfg["position"]["rate_hz"])
        g = load_gains(gains_file(blk["gains_file"], dt), dt)
        K = np.asarray(g["K"], float)
        _, Qd, Rd, Td = game_rules(cfg)
        info.update(l2_gain=l2_gain(K, dt, Qd, Rd, Td), K_row0=[float(x) for x in K[0]],
                    design_gamma=(g.get("meta") or {}).get("gamma"))
    return info


def run_all(a, out_dir):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    os.makedirs(os.path.join(out_dir, "runs"), exist_ok=True)
    for c in a.controllers:                                   # 이번에 실패한 제어기의 예전 그림이 남지 않게 지운다
        f = os.path.join(out_dir, f"fig_{c}.png")
        if os.path.exists(f):
            os.remove(f)
    with open(os.path.join(out_dir, ARGS_FILE), "w", encoding="utf-8") as f:
        json.dump({k: getattr(a, k) for k in SAVED}, f, ensure_ascii=False, indent=1)
    jobs = [(c, s, g) for c in a.controllers for s, g in scenarios(a.gammas)]

    def one(job):
        c, s, g = job
        d = os.path.join(out_dir, "runs", f"{c}_{s}")
        with open(d + ".log", "w", encoding="utf-8") as f:
            rc = subprocess.run(command(a, c, g, d), cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        return c, s, classify(rc, d + ".log")

    status = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for c, s, st in ex.map(one, jobs):
            status[(c, s)] = st
            print(f"[compare_attack] {c:5s} {s:6s} {st}")
    for c in a.controllers:
        if status.get((c, "none")) in ("ok", "diverged"):
            info = controller_info(a, c, os.path.join(out_dir, "runs", f"{c}_none"))
            with open(os.path.join(out_dir, "runs", f"{c}_info.json"), "w", encoding="utf-8") as f:
                json.dump(info, f, indent=1)
    with open(os.path.join(out_dir, "runs", "status.json"), "w", encoding="utf-8") as f:
        json.dump({f"{c}|{s}": v for (c, s), v in status.items()}, f, indent=1)
    return status


def load(d):
    """참 위치(gt_*)로 run dict 를 만든다. 추정 잡음이 있으면 제어기는 추정값만 본다."""
    L = read_log(os.path.join(d, "run.csv"))
    m = json.load(open(os.path.join(d, "metrics.json"))) if os.path.exists(os.path.join(d, "metrics.json")) else {}
    cfg = yaml.safe_load(open(os.path.join(d, "config_resolved.yaml"))) or {}
    g3 = lambda p: np.c_[L[p + "_x"], L[p + "_y"], L[p + "_z"]].astype(float)  # noqa: E731
    return {"dir": d, "t": np.asarray(L["t"], float), "p": g3("gt"), "r": g3("ref"), "w": g3("atk"), "u": g3("ufb"),
            "m": m, "cfg": cfg, "settle": float(m.get("settle_s", (cfg.get("sim") or {}).get("settle_s", 0.0))),
            "diverged": bool(m.get("diverged", False)), "t_end": float(m.get("t_end", float("nan")))}


def err_stats(R):
    n = np.linalg.norm(R["p"] - R["r"], axis=1)
    k = R["t"] >= R["settle"]
    if not k.any():                                           # settle 구간 전에 멈췄으면 잴 것이 없다
        return n, float("nan"), float("nan")
    return n, float(np.sqrt(np.mean(n[k] ** 2))), float(np.max(n[k]))


def window(R):
    on = np.linalg.norm(R["w"], axis=1) > 0
    return (float(R["t"][on][0]), float(R["t"][on][-1])) if on.any() else None


def attack_ratio(R):
    on = np.linalg.norm(R["w"], axis=1) > 0
    if not on.any():
        return 0.0, 0.0
    rw = float(np.sqrt(np.mean(np.sum(R["w"][on] ** 2, axis=1))))
    ru = float(np.sqrt(np.mean(np.sum(R["u"][on] ** 2, axis=1))))
    return rw, (rw / ru if ru > 0 else float("nan"))


def read_info(out_dir, c):
    p = os.path.join(out_dir, "runs", f"{c}_info.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def plot(a, out_dir, ctrls, status):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from plot_track import BAND, GRID, INK, INK2, SURF, _style
    _style(plt)
    ATK_LINE, ATK_BAND, BASE = "#eb6834", "#f6e3d9", "#bdbab3"
    WIND_LINE = "#2f74c0"
    ww = (a.wind_window or [0.0, a.duration]) if getattr(a, "wind", None) else None
    sc = scenarios(a.gammas)
    have = {(c, s): status.get((c, s)) in ("ok", "diverged") for c in ctrls for s, _ in sc}
    R = {k: load(os.path.join(out_dir, "runs", f"{k[0]}_{k[1]}")) for k, ok in have.items() if ok}
    clean = [k for k, Rr in R.items() if not Rr["diverged"]] or list(R)
    ylim = {}
    for s, _ in sc:
        vals = [float(np.nanmax(err_stats(R[(c, s)])[0])) for c in ctrls if (c, s) in clean]
        ylim[s] = 1.45 * max(vals) if vals else 1.0
    E = np.concatenate([np.r_[R[k]["p"][:, 1], R[k]["r"][:, 1]] for k in clean])
    N = np.concatenate([np.r_[R[k]["p"][:, 0], R[k]["r"][:, 0]] for k in clean])
    U = np.concatenate([np.r_[-R[k]["p"][:, 2], -R[k]["r"][:, 2]] for k in clean])
    cE, cN, cU = (E.max() + E.min()) / 2, (N.max() + N.min()) / 2, (U.max() + U.min()) / 2
    h = max(np.ptp(E), np.ptp(N)) / 2 * 1.08
    hz = max(np.ptp(U) / 2 * 1.3, 0.35 * h)
    titles = ["① 공격 없음"] + [f"{'②③④⑤'[i]} 최악 공격  공격 γ {g:g}  (w = L_K e, 자기 기준)"
                                for i, g in enumerate(a.gammas)]
    noise = (f" · 센서 잡음 {a.sensor_noise}" + (f" ×{a.sensor_noise_scale:g}" if a.sensor_noise_scale not in (None, 1.0) else "")
             if a.sensor_noise else "")
    files = []
    for c in ctrls:
        info = read_info(out_dir, c)
        fig = plt.figure(figsize=(12.5, 4.2 * len(sc)), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0.02, 1, 1 - 0.075 * 3 / len(sc)), h_pad=0.12)
        gs = fig.add_gridspec(len(sc), 3, width_ratios=[1.0, 0.06, 1.3])
        summ = []
        base = R[(c, "none")]
        base_n = err_stats(base)[0]
        for r, ((s, g), title) in enumerate(zip(sc, titles)):
            a3 = fig.add_subplot(gs[r, 0], projection="3d")
            ae = fig.add_subplot(gs[r, 2])
            ae.set_title(title, loc="left", fontsize=11.5)
            if (c, s) not in R:                               # 거부된 줄은 제어기를 빼지 않고 이유를 적는다
                why = status.get((c, s))
                txt = (f"최악 공격이 무한\n(공격 γ {g:g} ≤ 이 제어기의 L2 이득 {info.get('l2_gain', float('nan')):.3f})"
                       if why == "unbounded" else f"실행 안 됨: {why}")
                for ax_ in (a3, ae):
                    ax_.set_axis_off()
                ae.text(0.5, 0.5, txt, ha="center", va="center", fontsize=13, color=INK, transform=ae.transAxes)
                summ.append(f"γ {g:g} {'무한' if why == 'unbounded' else why}")
                continue
            Rr = R[(c, s)]
            t = Rr["t"]
            pE, pN, pU = Rr["p"][:, 1], Rr["p"][:, 0], -Rr["p"][:, 2]
            a3.plot(Rr["r"][:, 1], Rr["r"][:, 0], -Rr["r"][:, 2], color=INK2, lw=0.9, ls=(0, (4, 3)), label="기준")
            aw = window(Rr)
            on = (t >= aw[0]) & (t <= aw[1]) if aw else np.zeros_like(t, bool)
            off = np.where(on, np.nan, 1.0)
            if ww:                                            # 바람만 있는 구간은 파랑 (attack 구간은 주황)
                wo = (t >= ww[0]) & (t < ww[1]) & ~on
                off = np.where(wo, np.nan, off)
            a3.plot(pE * off, pN * off, pU * off, color=INK, lw=1.2, label="실제")
            if ww and wo.any():
                wm = np.where(wo, 1.0, np.nan)
                a3.plot(pE * wm, pN * wm, pU * wm, color=WIND_LINE, lw=1.4, label="실제 (바람 중)")
            if on.any():
                onm = np.where(on, 1.0, np.nan)
                a3.plot(pE * onm, pN * onm, pU * onm, color=ATK_LINE, lw=1.4, label="실제 (공격 중)")
            a3.set_xlim(cE - h, cE + h); a3.set_ylim(cN - h, cN + h); a3.set_zlim(cU - hz, cU + hz)
            a3.set_box_aspect((1, 1, hz / h))
            a3.set_xlabel("동 E [m]", labelpad=1); a3.set_ylabel("북 N [m]", labelpad=1); a3.set_zlabel("고도 [m]", labelpad=1)
            a3.view_init(elev=30, azim=-60); a3.tick_params(labelsize=7.5, pad=0)
            a3.zaxis.set_major_locator(MaxNLocator(3)); a3.xaxis.set_major_locator(MaxNLocator(5))
            a3.yaxis.set_major_locator(MaxNLocator(5))
            for ax_ in (a3.xaxis, a3.yaxis, a3.zaxis):
                ax_.pane.set_facecolor(SURF); ax_.pane.set_edgecolor(GRID); ax_._axinfo["grid"]["color"] = GRID
            a3.legend(loc="upper left", fontsize=8, handlelength=1.6)
            n, rms, mx = err_stats(Rr)
            if Rr["settle"] > 0:
                ae.axvspan(t[0], Rr["settle"], color=BAND, lw=0, zorder=0)
            if aw:
                ae.axvspan(aw[0], aw[1], color=ATK_BAND, lw=0, zorder=0)
            if ww:
                ae.axvspan(ww[0], ww[1], facecolor="none", edgecolor=WIND_LINE, hatch="///", lw=0, alpha=0.45, zorder=0)
            if s != "none":
                ae.plot(base["t"], base_n, color=BASE, lw=1.1, label=f"공격 없음 (RMS {err_stats(base)[1]:.3f})")
            ae.plot(t, n, color=INK, lw=1.3, label="|e| (참값)")
            div = f" · 발산 t = {Rr['t_end']:.1f} s" if Rr["diverged"] else ""
            ae.axhline(rms, color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"RMS {rms:.3f} m · 최대 {mx:.3f} m{div}")
            ae.set_ylim(0, ylim[s]); ae.set_xlim(0, a.duration); ae.set_xlabel("t [s]"); ae.set_ylabel("|e| [m]")
            ae.grid(True, axis="y"); ae.spines[["top", "right"]].set_visible(False)
            ae.legend(loc="upper right", fontsize=8.5)
            summ.append(f"{'없음' if g is None else f'γ {g:g}'} {rms:.3f}{' (발산)' if Rr['diverged'] else ''}")
        cfg0 = base["cfg"]
        dg = info.get("design_gamma")
        cname = CNAME.get(c, c) + (f" (설계 γ {float(dg):g})" if c == "hinf" and dg is not None else "")
        att = cfg0.get("att_controller") or "lqr"
        if cfg0.get("wiring") in ("px4", "A", "att"):         # PX4 가 attitude 를 맡는 배선 (자체 제어기는 계산만 한다)
            att = "px4"
        att_s = "PX4 자세 PID(numpy 흉내)" if att == "px4" else f"자세 {CNAME.get(att, att)}"
        rate = cfg0["position"]["rate_hz"]
        top = 1 - 0.012 * 3 / len(sc)
        fig.text(0.01, top, f"{cname} 위치 제어기 · {TNAME.get(a.traj, a.traj)} {a.duration:g} s{noise}",
                 ha="left", va="top", fontsize=15, fontweight="bold")
        t0, t1 = a.window
        wtxt = ""
        if ww:
            dirs = {0: "북", 90: "동", 180: "남", 270: "서"}
            wtxt = (f" · 바람 {a.wind:g} m/s {dirs.get(int(a.wind_dir) % 360, f'{a.wind_dir:g}°')}쪽으로 "
                    f"{ww[0]:g}–{ww[1]:g} s (파랑 빗금, 모든 단)")
        fig.text(0.01, top - 0.03 * 3 / len(sc), "참값 RMS [m]  " + "  ·  ".join(summ)
                 + f"      위치 {rate} Hz · {att_s} · 공격 {t0:g}–{t1:g} s (주황){wtxt} · 회색 띠: 처음 {base['settle']:g} s",
                 ha="left", va="top", fontsize=9.5, color=INK2)
        f = os.path.join(out_dir, f"fig_{c}.png")
        fig.savefig(f, dpi=130)
        plt.close(fig)
        files.append(f)
    return files


def table(a, out_dir, ctrls, status):
    sc = scenarios(a.gammas)
    rows, lines = [], []
    head = ["제어기", "없음 RMS (최대)"] + [f"γ {g:g} RMS (최대) [공격 몫]" for _, g in sc[1:]] + \
           [f"γ {g:g} 공격/피드백" for _, g in sc[1:]] + ["L2 이득 (한계 γ)"]
    lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in ctrls:
        info = read_info(out_dir, c)
        base = load(os.path.join(out_dir, "runs", f"{c}_none"))
        _, rms0, _ = err_stats(base)
        row = {"controller": c, "l2_gain": info.get("l2_gain"), "design_gamma": info.get("design_gamma")}
        cells = [CNAME.get(c, c), f"{rms0:.3f} ({err_stats(base)[2]:.3f})" + (" 발산" if base["diverged"] else "")]
        ratio_cells = []
        for s, g in sc[1:]:
            st = status.get((c, s))
            if st not in ("ok", "diverged"):
                row.update({f"{s}_status": st})
                cells.append("무한 (γ ≤ L2 이득)" if st == "unbounded" else f"실행 안 됨: {st}")
                ratio_cells.append("—")
                continue
            R = load(os.path.join(out_dir, "runs", f"{c}_{s}"))
            _, rms, mx = err_stats(R)
            rw, ratio = attack_ratio(R)
            part = float(np.sqrt(max(rms ** 2 - rms0 ** 2, 0.0)))   # 공격 없음 바닥값을 넘는 attack 몫
            row.update({f"{s}_status": st, f"{s}_rms": rms, f"{s}_max": mx, f"{s}_delta": rms - rms0,
                        f"{s}_attack_part": part, f"{s}_w_rms": rw, f"{s}_w_over_ufb": ratio, f"{s}_t_end": R["t_end"]})
            cells.append(f"{rms:.3f} ({mx:.3f}) [{part:.3f}]" + (f" 발산 t={R['t_end']:.1f}s" if R["diverged"] else ""))
            ratio_cells.append(f"{100 * ratio:.0f} %")
        l2 = info.get("l2_gain")
        cells += ratio_cells + [f"{l2:.3f}" if l2 is not None else "—"]
        lines.append("| " + " | ".join(cells) + " |")
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "controller", k))
    with open(os.path.join(out_dir, "table.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    md = "\n".join(lines) + "\n"
    note = ("\n참값 RMS·최대 [m] (t ≥ settle). 공격 몫 = √(RMS² − RMS_없음²): 잡음·추종 바닥을 뺀, 공격 때문에 생긴 오차 "
            "(잡음이 있으면 단순 차이보다 이게 맞다. table.csv 에는 단순 차이 delta 도 있다). 공격/피드백 = 공격 구간의 rms|w| / rms|u_fb|. "
            "L2 이득 = 이 실행이 쓴 K 의 폐루프 L2 이득. 이보다 작은 공격 γ 에서는 그 제어기의 최악 공격이 무한히 커진다.\n")
    with open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8") as f:
        f.write(md + note)
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", nargs="+", default=["lqr", "lqi", "hinf"])
    ap.add_argument("--gammas", nargs="+", type=float, default=[2.0, 1.6])
    ap.add_argument("--traj", default="figure8")
    ap.add_argument("--duration", type=float, default=36.0)
    ap.add_argument("--window", nargs=2, type=float, default=[8.0, 30.0], metavar=("T0", "T1"))
    ap.add_argument("--sensor-noise", choices=("off", "pegasus", "real"), help="생략 = profile 의 vehicle sensor 블록")
    ap.add_argument("--sensor-noise-scale", type=float, help="--sensor-noise 의 모든 sigma 에 곱한다 (0.5 = 절반)")
    ap.add_argument("--att-controller", default="px4", choices=("px4", "baseline_pd", "lqr", "lqi", "hinf"))
    ap.add_argument("--wiring", help="기본: --att-controller px4 면 att, 아니면 profile 의 wiring")
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_default.yaml"))
    ap.add_argument("--name", help="results/compare 아래 폴더 이름 (기본 <traj>_<clean|noise[x<scale>]>_<att controller>, "
                                  "예: figure8_realx0.5_px4)")
    ap.add_argument("--out", help="출력 폴더 (--name 보다 우선)")
    ap.add_argument("--wind", type=float, help="모든 run 에 넣는 일정한 풍속 [m/s] (numpy plant wind). 생략 = 바람 없음")
    ap.add_argument("--wind-dir", type=float, default=90.0, help="바람이 불어 가는 방향, north 기준 deg (90 = east)")
    ap.add_argument("--wind-window", nargs=2, type=float, metavar=("T0", "T1"), help="T0 <= t < T1 [s] 에만 바람")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--plot-only", action="store_true", help="compare_args.json 에 저장된 설정으로 그림만 다시 그린다")
    a = ap.parse_args(argv)
    if a.sensor_noise_scale is not None and not a.sensor_noise:   # main.py 는 noise profile 없이 scale 만 주면 거부한다
        ap.error("--sensor-noise-scale needs --sensor-noise off|pegasus|real")
    if a.sensor_noise and a.sensor_noise_scale is None:    # profile 기본 scale 을 명시한다. 폴더 이름에 들어가므로
        from common.params import sensor_noise_default_scale                   # --plot-only 에도 필요하다 (config/sensor_noise.yaml default_scale)
        a.sensor_noise_scale = sensor_noise_default_scale(a.sensor_noise)
    scale = f"x{a.sensor_noise_scale:g}" if a.sensor_noise and a.sensor_noise_scale not in (None, 1.0) else ""
    name = a.name or f"{a.traj}_{(a.sensor_noise or 'clean') + scale}_{a.att_controller}"
    out_dir = a.out or os.path.join(ROOT, "results", "compare", name)
    if a.plot_only:
        p = os.path.join(out_dir, ARGS_FILE)
        if not os.path.exists(p):
            print(f"[compare_attack] {p} missing: run without --plot-only first")
            return 2
        saved = json.load(open(p, encoding="utf-8"))
        for k in SAVED:                                       # 라벨과 줄은 이번 명령줄이 아니라 저장된 run 설정에서 온다
            setattr(a, k, saved.get(k))
        sp = os.path.join(out_dir, "runs", "status.json")
        st = json.load(open(sp)) if os.path.exists(sp) else {}
        status = {tuple(k.split("|")): v for k, v in st.items()}
    else:
        status = run_all(a, out_dir)
    ctrls = [c for c in a.controllers if status.get((c, "none")) in ("ok", "diverged")]
    failed = False
    for c in a.controllers:
        bad = {s: status.get((c, s), "missing") for s, _ in scenarios(a.gammas)
               if status.get((c, s)) not in ("ok", "diverged", "unbounded")}
        if bad:
            failed = True
            print(f"[compare_attack] {c}: {bad} (see runs/{c}_*.log)" + ("" if c in ctrls else " -> left out"))
    if not ctrls:
        print("[compare_attack] nothing to plot")
        return 1
    try:
        files = plot(a, out_dir, ctrls, status)
    except ImportError as e:                       # matplotlib 또는 scripts/plot_track.py 가 없다
        files = []
        print(f"[compare_attack] figures skipped: {e}")
    print(table(a, out_dir, ctrls, status))
    for f in files:
        print(f"[compare_attack] wrote {f}")
    print(f"[compare_attack] wrote {os.path.join(out_dir, 'table.md')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
