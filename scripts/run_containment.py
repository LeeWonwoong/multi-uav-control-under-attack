#!/usr/bin/env python3
"""다중 UAV containment run 과 그 그림 (numpy plant).

같은 그래프, leader, 시작점으로 두 시나리오를 난다 (sim/multi_runner.py):
    ① none   공격 없음
    ② atk    공격받는 UAV 마다 attack 가격 gamma 의 자기 기준 최악 attack w_i = L (x_i - r_i) 를 넣는다
             (attack/worst_case.py, profile opt / source own). 대상은 --attack-uavs, 구간은 --window.
             --attack-profile sine 이면 대신 config/attack.yaml 의 개루프 사인을 넣는다. 사인은 오차와 무관하므로
             한 UAV 의 attack 이 그 기체를 듣는 UAV 로 번지는 모습이 보인다
그림 한 장에 시나리오마다 블록 하나: 왼쪽은 몇 시각의 leader 사각형과 3D 경로, 가운데는 같은 경로를 leader 와 함께
움직이는 좌표에서 위에서 본 것, 오른쪽은 시간에 따른 각 UAV 의 containment 오차 |p_i - r_i| 와 그 아래 leader
convex hull 까지 거리.

    python3 scripts/run_containment.py                          # 두 시나리오, position H-inf + attitude SDRE
    python3 scripts/run_containment.py --scenarios none --duration 20
    python3 scripts/run_containment.py --attack-uavs 1 --attack-profile sine --name sine_uav1
    python3 scripts/run_containment.py --neighbor-ff command --name ff_command
    python3 scripts/run_containment.py --attack-uavs 1 --attack-profile sine --neighbor-trust 0.5 --name sine_uav1_trust05
    python3 scripts/run_containment.py --plot-only              # results/containment/default 를 다시 그린다
출력: results/containment/<name>/  fig.png, table.md, table.csv, <scenario>/{multi.npz, metrics.json, uav<i>/...}.
controllers/containment.py 가 구현되지 않았으면 exit 4, 설정 오류면 2, run 이 발산하면 3.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

ARGS_FILE = "run_args.json"
SAVED = ("scenarios", "gamma", "window", "duration", "controller", "att_controller", "pos_hz", "attack_uavs", "attack_profile",
         "neighbor_ff", "neighbor_trust", "sensor_noise", "sensor_noise_scale", "profile", "set", "seed")
EXIT_OK, EXIT_REFUSED, EXIT_FAILED, EXIT_NOT_IMPLEMENTED = 0, 2, 3, 4
SNAME = {"none": "① 공격 없음", "atk": "② 최악 공격"}


def sname(a, s: str) -> str:
    return "② 사인 공격" if s == "atk" and getattr(a, "attack_profile", "own") == "sine" else SNAME.get(s, s)
UAV_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")


def overrides(a, scenario: str) -> list:
    """시나리오 하나의 --set 식 (profile 위에 얹는다)."""
    s = list(a.set or [])
    if a.pos_hz:
        s.append(f"position.rate_hz={a.pos_hz}")
    if a.sensor_noise:
        s.append(f"sim.sensor_noise={a.sensor_noise}")
    if a.sensor_noise_scale is not None:
        s.append(f"sim.sensor_noise_scale={a.sensor_noise_scale:g}")
    if a.neighbor_ff:
        s.append(f"multi.neighbor_ff={a.neighbor_ff}")
    if getattr(a, "neighbor_trust", None) is not None:
        s.append(f"multi.neighbor_trust={a.neighbor_trust:g}")
    if a.attack_uavs and a.attack_uavs != "all":
        s.append(f"multi.attack_uavs=[{a.attack_uavs}]")
    if scenario == "atk":
        t0, t1 = a.window
        s += ["attack.enabled=true", f"attack.window.t0={t0:g}", f"attack.window.t1={t1:g}"]
        if getattr(a, "attack_profile", "own") == "sine":
            s.append("attack.profile=sine")                  # 이득과 진폭은 config/attack.yaml 값
        else:
            s += ["attack.profile=opt", "attack.gain=1.0", "attack.opt.scale=1.0", "attack.opt.source=own",
                  f"attack.opt.gamma={a.gamma:g}"]
    else:
        s.append("attack.enabled=false")
    return s


def compose(a, scenario: str) -> dict:
    from common.params import load_profile
    cfg = load_profile(a.profile, overrides(a, scenario))
    if a.controller:
        cfg["controller"] = a.controller
    if a.att_controller:
        cfg["att_controller"] = a.att_controller
    if (cfg.get("sim") or {}).get("sensor_noise") is False:      # YAML 은 따옴표 없는 off 를 False 로 읽는다
        cfg["sim"]["sensor_noise"] = "off"
    return cfg


def _one(job):
    """시나리오 하나를 별도 프로세스에서 돌린다. (scenario, status, detail) 을 돌려준다."""
    a_dict, scenario, out = job
    a = argparse.Namespace(**a_dict)
    try:
        from sim.multi_runner import run_multi
        res = run_multi(compose(a, scenario), out_dir=out, duration=a.duration, seed=a.seed)
    except NotImplementedError as e:
        return scenario, "stub", str(e)
    except (ValueError, FileNotFoundError) as e:
        return scenario, "refused", f"{type(e).__name__}: {e}"
    m = res.metrics
    return scenario, ("diverged" if m.get("diverged") else "ok"), m.get("diverge_reason", "")


def run_all(a, out_dir) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    for f in ("fig.png", "table.md", "table.csv"):
        if os.path.exists(os.path.join(out_dir, f)):
            os.remove(os.path.join(out_dir, f))
    with open(os.path.join(out_dir, ARGS_FILE), "w", encoding="utf-8") as f:
        json.dump({k: getattr(a, k) for k in SAVED}, f, ensure_ascii=False, indent=1)
    a_dict = {k: getattr(a, k) for k in SAVED}
    jobs = [(a_dict, s, os.path.join(out_dir, s)) for s in a.scenarios]
    status = {}
    if a.jobs > 1 and len(jobs) > 1:
        with cf.ProcessPoolExecutor(max_workers=min(a.jobs, len(jobs))) as ex:
            results = list(ex.map(_one, jobs))
    else:
        results = [_one(j) for j in jobs]
    for s, st, detail in results:
        status[s] = st
        print(f"[run_containment] {s:5s} {st}" + (f"  ({detail})" if detail else ""))
    with open(os.path.join(out_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump({"status": status, "detail": {s: d for s, _, d in results}}, f, ensure_ascii=False, indent=1)
    return status


def load(d: str) -> dict:
    """시나리오 하나의 multi.npz + metrics.json 에 그림과 표가 쓰는 시간별 신호를 더한다."""
    from sim.multi_runner import hull_distance
    z = np.load(os.path.join(d, "multi.npz"))
    R = {k: z[k] for k in z.files}
    R["m"] = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
    N = R["p"].shape[1]
    R["eps"] = np.linalg.norm(R["p"] - R["r"], axis=2)
    R["hull"] = np.stack([hull_distance(R["p"][:, i], R["lead"]) for i in range(N)], axis=1)
    R["centre"] = R["lead"].mean(axis=1) - R["offsets"].mean(axis=0)        # 공통 궤적 점
    R["settle"] = float(R["m"].get("settle_s", 0.0))
    on = R["on"].astype(bool).any(axis=1)
    R["window"] = (float(R["t"][on][0]), float(R["t"][on][-1])) if on.any() else None
    return R


def plot(a, out_dir, status) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from plot_track import BAND, GRID, INK, INK2, SURF, _style
    _style(plt)
    ATK_BAND = "#f6e3d9"
    runs = {s: load(os.path.join(out_dir, s)) for s in a.scenarios if status.get(s) in ("ok", "diverged")}
    if not runs:
        return None
    rows = [s for s in a.scenarios if s in runs]
    R0 = runs[rows[0]]
    N, F = R0["p"].shape[1], R0["lead"].shape[1]
    allp = np.concatenate([np.r_[R["p"].reshape(-1, 3), R["lead"].reshape(-1, 3)] for R in runs.values()])
    E, Nn, U = allp[:, 1], allp[:, 0], -allp[:, 2]
    cE, cN, cU = (E.max() + E.min()) / 2, (Nn.max() + Nn.min()) / 2, (U.max() + U.min()) / 2
    h = max(np.ptp(E), np.ptp(Nn)) / 2 * 1.06
    hz = max(np.ptp(U) / 2 * 1.2, 0.35 * h)
    rel = np.concatenate([np.r_[(R["p"] - R["centre"][:, None, :]).reshape(-1, 3), R["offsets"]] for R in runs.values()])
    hr = float(np.abs(rel[:, :2]).max()) * 1.10
    emax = max(float(np.nanmax(R["eps"])) for R in runs.values())
    fig = plt.figure(figsize=(14.0, 5.4 * len(rows)), layout="constrained")
    fh = 5.4 * len(rows)                                             # 그림 높이 [in]. 머리 크기를 inch 로 잡는다
    fig.get_layout_engine().set(rect=(0, 0.0, 1, 1 - 0.62 / fh), h_pad=0.10, w_pad=0.06)
    gs = fig.add_gridspec(2 * len(rows), 3, width_ratios=[1.0, 0.82, 1.12])
    summ = []
    for r, s in enumerate(rows):
        R = runs[s]
        t, p, lead = R["t"], R["p"], R["lead"]
        a3 = fig.add_subplot(gs[2 * r:2 * r + 2, 0], projection="3d")
        at = fig.add_subplot(gs[2 * r:2 * r + 2, 1])
        ae = fig.add_subplot(gs[2 * r, 2])
        ah = fig.add_subplot(gs[2 * r + 1, 2])
        m = R["m"]
        atk = m.get("attacked_uavs") or []
        who = "모든 기체" if len(atk) == N else "기체 " + ", ".join(str(x) for x in atk)
        title = sname(a, s)
        if s == "atk":
            title += (f"  {who}  (열린 루프 사인, config/attack.yaml)" if a.attack_profile == "sine"
                      else f"  공격 γ {a.gamma:g} · {who}  (w_i = L·(x_i − r_i), 자기 기준)")
        a3.set_title(title, loc="left", fontsize=11.5)
        # ---- 3D: 몇 시각의 leader 사각형, UAV 경로
        snaps = np.unique(np.r_[np.searchsorted(t, np.arange(0.0, t[-1], max(t[-1] / 5.0, 1e-9))), len(t) - 1])
        order = hull_order(R["offsets"])
        for k in snaps:
            q = lead[k][order + [order[0]]]
            a3.plot(q[:, 1], q[:, 0], -q[:, 2], color=INK2, lw=0.8, ls=(0, (4, 3)))
        a3.plot([], [], color=INK2, lw=0.8, ls=(0, (4, 3)), label="리더 사각형 (시각별)")
        for i in range(N):
            a3.plot(p[:, i, 1], p[:, i, 0], -p[:, i, 2], color=UAV_COLORS[i], lw=1.3, label=f"기체 {i + 1}")
            a3.scatter(p[0, i, 1], p[0, i, 0], -p[0, i, 2], color=UAV_COLORS[i], s=16, depthshade=False)
        a3.set_xlim(cE - h, cE + h); a3.set_ylim(cN - h, cN + h); a3.set_zlim(cU - hz, cU + hz)
        a3.set_box_aspect((1, 1, hz / h), zoom=0.82)
        a3.set_xlabel("동 E [m]", labelpad=1); a3.set_ylabel("북 N [m]", labelpad=1); a3.set_zlabel("고도 [m]", labelpad=1)
        a3.view_init(elev=30, azim=-60); a3.tick_params(labelsize=7.5, pad=0)
        a3.zaxis.set_major_locator(MaxNLocator(4)); a3.xaxis.set_major_locator(MaxNLocator(5))
        a3.yaxis.set_major_locator(MaxNLocator(5))
        for ax_ in (a3.xaxis, a3.yaxis, a3.zaxis):
            ax_.pane.set_facecolor(SURF); ax_.pane.set_edgecolor(GRID); ax_._axinfo["grid"]["color"] = GRID
        a3.legend(loc="upper left", fontsize=8, handlelength=1.6, ncols=2, columnspacing=1.0)
        # ---- leader 와 함께 움직이는 좌표의 평면도
        off = R["offsets"]
        q = off[order + [order[0]]]
        at.fill(q[:, 1], q[:, 0], color=BAND, lw=0, zorder=0)
        at.plot(q[:, 1], q[:, 0], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        for f in range(F):
            at.plot(off[f, 1], off[f, 0], marker="s", ms=5, color=INK2, zorder=3)
            d = off[f, :2] - off[:, :2].mean(axis=0)                 # 라벨은 모서리 바깥쪽에
            at.annotate(f"L{f + 1}", (off[f, 1], off[f, 0]), textcoords="offset points",
                        xytext=(13 * np.sign(d[1] or 1), 11 * np.sign(d[0] or 1)), ha="center", va="center",
                        fontsize=9, color=INK2)
        spots = R["W"] @ off
        relp = p - R["centre"][:, None, :]
        for i in range(N):
            at.plot(relp[:, i, 1], relp[:, i, 0], color=UAV_COLORS[i], lw=1.2, zorder=2)
            at.plot(relp[0, i, 1], relp[0, i, 0], marker="o", ms=4.5, color=UAV_COLORS[i], zorder=4)
            at.plot(spots[i, 1], spots[i, 0], marker="o", ms=10, mfc="none", mec=INK, mew=1.0, zorder=5)
            at.annotate(f"{i + 1}", (relp[0, i, 1], relp[0, i, 0]), textcoords="offset points", xytext=(-9, -3),
                        ha="center", va="center", fontsize=10, fontweight="bold", color=INK)
        at.plot([], [], marker="o", ms=10, mfc="none", mec=INK, mew=1.0, ls="none", label="설 자리 W·x₀")
        at.plot([], [], marker="o", ms=4.5, color=INK2, ls="none", label="출발점 (숫자: 기체)")
        at.set_xlim(-hr, hr); at.set_ylim(-hr, hr); at.set_aspect("equal")
        at.set_xlabel("리더 중심에서 동쪽 [m]"); at.set_ylabel("리더 중심에서 북쪽 [m]")
        at.set_title("위에서 본 그림 (리더와 같이 움직이는 좌표)", loc="left", fontsize=10.5, fontweight="normal")
        at.grid(True); at.spines[["top", "right"]].set_visible(False)
        at.legend(loc="upper right", fontsize=8, handlelength=1.2)
        # ---- 시간에 따른 오차
        k = t >= R["settle"]
        if not k.any():                                              # run 이 settle_s 보다 짧은 경우
            k = np.ones_like(k)
        for ax_ in (ae, ah):
            if R["settle"] > 0:
                ax_.axvspan(t[0], R["settle"], color=BAND, lw=0, zorder=0)
            if R["window"]:
                ax_.axvspan(R["window"][0], R["window"][1], color=ATK_BAND, lw=0, zorder=0, alpha=0.75)
            ax_.set_xlim(0, t[-1]); ax_.set_yscale("log")
            ax_.grid(True, axis="y"); ax_.spines[["top", "right"]].set_visible(False)
        for i in range(N):
            rms = float(np.sqrt(np.mean(R["eps"][k, i] ** 2)))
            ae.plot(t, np.maximum(R["eps"][:, i], 1e-4), color=UAV_COLORS[i], lw=1.2,
                    label=f"기체 {i + 1} · RMS {1e3 * rms:.1f} mm")
            ah.plot(t, np.maximum(R["hull"][:, i], 1e-4), color=UAV_COLORS[i], lw=1.2,
                    label=f"기체 {i + 1} · 최대 {1e3 * float(R['hull'][k, i].max()):.1f} mm")
        ae.set_ylim(1e-4, 2.0 * emax); ah.set_ylim(1e-4, 2.0 * emax)
        ae.set_ylabel("|p_i − r_i| [m]"); ah.set_ylabel("껍질까지 거리 [m]"); ah.set_xlabel("t [s]")
        ae.set_title("containment 오차: 이웃 평균 r_i 에서 벗어난 거리", loc="left", fontsize=10.5, fontweight="normal")
        ah.set_title("리더들의 볼록 껍질까지의 거리 (안에 있으면 0, 그림에서는 맨 아래)", loc="left", fontsize=10.5,
                     fontweight="normal")
        ae.tick_params(labelbottom=False)
        ae.legend(loc="upper right", fontsize=8, ncols=2, columnspacing=1.0, handlelength=1.4)
        ah.legend(loc="upper right", fontsize=8, ncols=2, columnspacing=1.0, handlelength=1.4)
        div = " (발산)" if m.get("diverged") else ""
        arr = m.get("t_arrive_s")
        summ.append(f"{sname(a, s)[0]} |ε| RMS {1e3 * m['eps_rms_all_m']:.1f} mm · 도착 "
                    + (f"{arr:.1f} s" if arr is not None else "안 함") + f" · 최소 간격 {m['min_spacing_m']:.2f} m{div}")
    m0 = R0["m"]
    top = 1 - 0.06 / fh
    noise = f" · 센서 잡음 {a.sensor_noise}" if a.sensor_noise else ""
    beta = float(m0.get("neighbor_trust", 1.0))
    trust = f" · 이웃 신뢰 β {beta:g}" if beta < 1.0 else ""
    fig.text(0.01, top, f"containment · 기체 {N} 대, 가상 리더 {F} 개 · 위치 {cname(m0['controller'])} · 자세 {aname(m0['att_controller'])}"
             f" · 나선 {m0['duration']:g} s{trust}{noise}", ha="left", va="top", fontsize=15, fontweight="bold")
    fig.text(0.01, top - 0.30 / fh, "참값  " + "   ·   ".join(summ)
             + f"      위치 {m0['pos_hz']} Hz · 자세 {m0['att_hz']} Hz · 회색 띠: 처음 {R0['settle']:g} s (지표에서 뺌) · 주황 띠: 공격",
             ha="left", va="top", fontsize=9.5, color=INK2)
    f = os.path.join(out_dir, "fig.png")
    fig.savefig(f, dpi=130)
    plt.close(fig)
    return f


def hull_order(offsets) -> list:
    """수평 convex polygon 을 한 바퀴 도는 순서의 leader 번호 (그리기용)."""
    off = np.asarray(offsets, float)
    c = off[:, :2].mean(axis=0)
    return [int(i) for i in np.argsort(np.arctan2(off[:, 1] - c[1], off[:, 0] - c[0]))]


def cname(c):
    return {"lqr": "LQR", "lqi": "LQI", "hinf": "H∞", "mpc": "게임 MPC", "smc": "SMC+DOB", "adp": "ADP", "baseline_pd": "PD"}.get(c, c)


def aname(c):
    return {"px4": "PX4 PID", "lqr": "LQR", "lqi": "LQI", "sdre": "SDRE", "sdre_lqi": "SDRE-LQI", "smc": "SMC+DOB", "adp": "ADP", "baseline_pd": "PD"}.get(c, c)


def table(a, out_dir, status) -> str:
    runs = {s: load(os.path.join(out_dir, s)) for s in a.scenarios if status.get(s) in ("ok", "diverged")}
    if not runs:
        return ""
    N = next(iter(runs.values()))["p"].shape[1]
    head = ["기체", "듣는 수 c"]
    for s in runs:
        head += [f"{SNAME[s][0]} |ε| RMS (최대) [mm]", f"{SNAME[s][0]} 자리 오차 RMS [mm]", f"{SNAME[s][0]} 껍질 거리 최대 [mm]"]
    if "atk" in runs:
        head.append("② 공격 RMS [m/s²]")
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rows = []
    for i in range(N):
        row = {"uav": i + 1}
        cells = [f"{i + 1}", f"{next(iter(runs.values()))['c'][i]:g}"]
        for s, R in runs.items():
            m = R["m"]
            row.update({f"{s}_eps_rms": m["eps_rms_m"][i], f"{s}_eps_max": m["eps_max_m"][i],
                        f"{s}_place_rms": m["place_rms_m"][i], f"{s}_hull_max": m["hull_max_m"][i]})
            cells += [f"{1e3 * m['eps_rms_m'][i]:.1f} ({1e3 * m['eps_max_m'][i]:.1f})", f"{1e3 * m['place_rms_m'][i]:.1f}",
                      f"{1e3 * m['hull_max_m'][i]:.1f}"]
        if "atk" in runs:
            R = runs["atk"]
            k = R["t"] >= R["settle"]
            k = k if k.any() else np.ones_like(k)
            row["atk_w_rms"] = float(np.sqrt(np.mean(np.sum(R["w"][k, i] ** 2, axis=1))))
            cells.append(f"{row['atk_w_rms']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "uav", k))
    with open(os.path.join(out_dir, "table.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    note = ["", "참값 위치, t ≥ %g s.  |ε| = |p_i − r_i| (이웃 평균 기준에서 벗어난 거리, 논문 e_i 의 1/c_i).  자리 오차 = |p_i − (W·x₀)_i| "
            "(오차가 모두 0 일 때 설 자리까지의 거리).  껍질 거리 = 리더들의 볼록 껍질까지의 거리(안이면 0)." % next(iter(runs.values()))["settle"]]
    beta = float(next(iter(runs.values()))["m"].get("neighbor_trust", 1.0))
    if beta < 1.0:
        note.append(f"이웃 신뢰 β = {beta:g} (multi.neighbor_trust): 이웃 가중치의 {1 - beta:g} 를 그 이웃이 설 자리(리더)로 옮긴 그래프. "
                    "설 자리 W·x₀ 와 c 는 β = 1 일 때와 같다.")
    for s, R in runs.items():
        m = R["m"]
        arr = m.get("t_arrive_s")
        note.append(f"{sname(a, s)}: 전체 |ε| RMS {1e3 * m['eps_rms_all_m']:.1f} mm, 자리 오차 RMS {1e3 * m['place_rms_all_m']:.1f} mm, "
                    f"모든 기체가 자리 10 cm 안에 든 시각 " + (f"{arr:.2f} s" if arr is not None else "없음")
                    + f", 최소 간격 {m['min_spacing_m']:.2f} m (기체 {m['min_spacing_pair'][0]}–{m['min_spacing_pair'][1]}, "
                    f"t = {m['min_spacing_t']:.1f} s)" + (", 발산" if m.get("diverged") else ""))
    md = "\n".join(lines) + "\n" + "\n".join(note) + "\n"
    with open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenarios", nargs="+", default=["none", "atk"], choices=("none", "atk"))
    ap.add_argument("--gamma", type=float, default=2.0, help="시나리오 atk 의 attack 가격 gamma (자기 기준 최악 attack)")
    ap.add_argument("--window", nargs=2, type=float, default=[0.0, 45.0], metavar=("T0", "T1"),
                    help="attack 구간 [s]. 기본값은 접근 구간을 포함한 run 전체 (논문과 같다)")
    ap.add_argument("--duration", type=float, default=45.0)
    ap.add_argument("--controller", choices=("lqr", "lqi", "hinf", "mpc", "smc", "adp", "baseline_pd"), help="position 제어기 (기본: profile, hinf)")
    ap.add_argument("--att-controller", choices=("lqr", "lqi", "sdre", "sdre_lqi", "smc", "adp", "baseline_pd"),
                    help="attitude 제어기 (기본: profile, sdre)")
    ap.add_argument("--pos-hz", type=int, choices=(50, 100))
    ap.add_argument("--attack-uavs", default="all", help="all | 쉼표로 구분한 UAV 번호, 예: 1 또는 1,4")
    ap.add_argument("--attack-profile", choices=("own", "sine"), default="own",
                    help="own: --gamma 에서 UAV 마다 자기 기준 최악 attack L (x_i - r_i). sine: config/attack.yaml 의 개루프 사인")
    ap.add_argument("--neighbor-ff", choices=("reference", "command", "none"), help="UAV 가 자기 가속도로 broadcast 하는 값 (기본: config/multi.yaml)")
    ap.add_argument("--neighbor-trust", type=float, metavar="BETA",
                    help="multi.neighbor_trust, 범위 [0, 1]: 이웃의 실제 위치를 믿는 정도 (기본: config/multi.yaml, 1)")
    ap.add_argument("--sensor-noise", choices=("off", "pegasus", "real"))
    ap.add_argument("--sensor-noise-scale", type=float)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="점 표기 덮어쓰기, 값은 YAML")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_multi.yaml"))
    ap.add_argument("--name", default="default", help="results/containment 아래 폴더 이름")
    ap.add_argument("--out", help="출력 폴더 (--name 보다 우선)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--plot-only", action="store_true", help="run_args.json 에 저장된 설정으로 그림만 다시 그린다")
    a = ap.parse_args(argv)
    if a.sensor_noise_scale is not None and not a.sensor_noise:
        ap.error("--sensor-noise-scale needs --sensor-noise off|pegasus|real")
    a.profile = os.path.abspath(a.profile)
    out_dir = os.path.abspath(a.out or os.path.join(ROOT, "results", "containment", a.name))
    if a.plot_only:
        saved = json.load(open(os.path.join(out_dir, ARGS_FILE), encoding="utf-8"))
        for k in SAVED:
            setattr(a, k, saved.get(k, getattr(a, k, None)))
        status = json.load(open(os.path.join(out_dir, "status.json"), encoding="utf-8"))["status"]
    else:
        status = run_all(a, out_dir)
    if any(v == "stub" for v in status.values()):
        print("[run_containment] controller not implemented yet: controllers/containment.py", file=sys.stderr)
        return EXIT_NOT_IMPLEMENTED
    if any(v == "refused" for v in status.values()):
        return EXIT_REFUSED
    f = plot(a, out_dir, status)
    if f:
        print(f"[run_containment] wrote {f}")
    print(table(a, out_dir, status))
    return EXIT_FAILED if any(v == "diverged" for v in status.values()) else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
