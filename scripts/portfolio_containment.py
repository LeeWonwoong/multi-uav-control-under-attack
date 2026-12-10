#!/usr/bin/env python3
"""포트폴리오 그림: FDI attack 을 받으며 containment 를 하는 UAV 4 대, 제어기 조합 여섯 개 (numpy plant).

    보안 제어기   H∞ · 게임 MPC · SMC+DOB          (위치 루프.  자세: SDRE · SDRE · SMC+DOB)
    비교군       LQR · LQI · ADP(참고 구현 이식)     (자세: SDRE · SDRE · ADP)

조합마다 시나리오 두 개: none(공격 없음), atk(config/attack.yaml 의 개루프 multi-sine 을 --window 안에서 모든 UAV 의
acceleration command 에 더한다. UAV 마다 위상이 다르다: --phase). H∞ 와 게임 MPC 는 atk0 도 난다(t = 0 부터 attack 이
켜져 있어서 MPC 의 속도 제한이 작동하는 접근 구간에도 attack 이 걸린다).

    python3 scripts/portfolio_containment.py                 # 모든 run + 그림, 출력 results/portfolio/helix
    python3 scripts/portfolio_containment.py --plot-only     # 저장된 run 으로 그림만 다시
출력: fig0_environment.png, fig1_mission3d.png, fig2_footprint.png, fig3_error_time.png, fig4_rms_bars.png, fig5_dob.png, fig6_mpc.png,
fig7_adp.png, fig8_structure.png, page.png / page.pdf (같은 패널로 만든 A4 한 장), table.md, table.csv,
summary.json, runs/<set>/<scenario>/. run 이 발산했거나 없으면 exit 3.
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

# key, position 제어기, attitude 제어기, 라벨, 묶음
CASES = (("lqr", "lqr", "sdre", "LQR", "base"), ("lqi", "lqi", "sdre", "LQI", "base"), ("adp", "adp", "adp", "ADP", "base"),
         ("hinf", "hinf", "sdre", "H∞", "sec"), ("mpc", "mpc", "sdre", "게임 MPC", "sec"), ("smc", "smc", "smc", "SMC+DOB", "sec"))
ANAME = {"sdre": "SDRE", "lqr": "LQR", "smc": "SMC+DOB", "adp": "ADP", "px4": "PX4"}
MODE = {"numpy": "numpy 시뮬레이션(쿼드로터 4대, 플랜트 1 kHz, 위치 50 Hz · 자세 100 Hz), 참값 위치 기준",
        "isaac": "Isaac Sim 4.5 + Pegasus + PX4 SITL 4대(위치 제어기가 가속 명령을 내고 자세는 PX4), PX4 추정 위치 기준",
        "isaac_C": "Isaac Sim 4.5 + Pegasus + PX4 SITL 4대(위치·자세 제어기 모두 companion, PX4 는 mixer 만), PX4 추정 위치 기준"}
VARIANT = {"isaac": "위치 제어기 판 (자세는 PX4)", "isaac_C": "위치 + 자세 제어기 판", "numpy": ""}


def mode_key(a) -> str:
    """numpy | isaac (wiring A: attitude 는 PX4) | isaac_C (wiring C: 자체 attitude 제어기가 난다)."""
    if getattr(a, "mode", "numpy") != "isaac":
        return "numpy"
    return "isaac_C" if str(getattr(a, "wiring", "A")).upper() in ("C", "D") else "isaac"


def att_of(a, att):
    """실제로 난 attitude 제어기. Isaac wiring A run 에서는 모든 조합의 attitude 를 PX4 가 맡는다."""
    return "px4" if mode_key(a) == "isaac" else att

NOTE = {"lqr": "공격 모델 없음", "lqi": "공격 모델 없음 + 적분", "adp": "H∞ 게임을 비행 중 학습 (참고 코드)",
        "hinf": "최악 공격을 가정한 게임 (γ = 2)", "mpc": "같은 게임 + 속도·가속 제약", "smc": "공격을 추정해서 지움"}
L2 = {"lqr": 1.533, "lqi": 1.586, "hinf": 1.398, "mpc": 1.398}      # 단일 루프의 폐루프 L2 이득 w -> z
UAV_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
SEC, BASE = "#2a78d6", "#8f8e89"
EXTRA = (("hinf", "atk0"), ("mpc", "atk0"))
# leader 공통 궤적: 이름 -> (덮어쓰기, 비행 시간 [s], attack 구간 [s], 라벨)
TRAJ = {"helix": ([], 45.0, (15.0, 35.0), "나선"),
        "lawnmower": (["trajectory.pattern=lawnmower", "trajectory.lawnmower.legs=4", "trajectory.lawnmower.leg=8.0",
                       "trajectory.lawnmower.spacing=3.0", "trajectory.lawnmower.speed=0.9"], 52.0, (15.0, 42.0), "ㄹ자"),
        "waypoint": (["trajectory.pattern=waypoint", "trajectory.waypoint.points=[[0,0],[8,0],[8,8],[0,8],[0,0]]",
                      "trajectory.waypoint.speed=0.9"], 44.0, (14.0, 36.0), "사각 웨이포인트")}


def overrides(a, scenario):
    s = list(TRAJ[a.traj][0]) + list(a.set or [])
    if scenario == "none":
        return s + ["attack.enabled=false"]
    t0, t1 = (0.0, a.duration) if scenario == "atk0" else a.window
    s += ["attack.enabled=true", "attack.profile=sine", f"attack.window.t0={t0:g}", f"attack.window.t1={t1:g}"]
    if a.phase and a.phase != "same":
        s.append(f"multi.attack_phase_deg=[{a.phase}]")
    return s


def _one(job):
    a_dict, key, pos, att, scenario, out = job
    try:
        os.nice(19)
    except OSError:
        pass
    a = argparse.Namespace(**a_dict)
    try:
        from common.params import load_profile
        from sim.multi_runner import run_multi
        cfg = load_profile(a.profile, overrides(a, scenario))
        cfg["controller"], cfg["att_controller"] = pos, att
        m = run_multi(cfg, out_dir=out, duration=a.duration, seed=a.seed).metrics
    except (ValueError, FileNotFoundError, NotImplementedError) as e:
        return key, scenario, "refused", f"{type(e).__name__}: {e}"
    return key, scenario, ("diverged" if m.get("diverged") else "ok"), m.get("diverge_reason", "")


def run_all(a, out_dir):
    a_dict = {k: getattr(a, k) for k in ("profile", "set", "window", "duration", "seed", "phase", "traj")}
    jobs = [(a_dict, k, p, at, s, os.path.join(out_dir, "runs", k, s)) for k, p, at, _, _ in CASES for s in ("none", "atk")]
    jobs += [(a_dict, k, p, at, s, os.path.join(out_dir, "runs", k, s)) for k, p, at, _, _ in CASES for kk, s in EXTRA if kk == k]
    with cf.ProcessPoolExecutor(max_workers=min(a.jobs, len(jobs))) as ex:
        results = list(ex.map(_one, jobs))
    status = {f"{k}/{s}": st for k, s, st, _ in results}
    for k, s, st, d in results:
        print(f"[portfolio] {k:5s} {s:5s} {st}" + (f"  ({d})" if d else ""))
    with open(os.path.join(out_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump({"status": status, "args": a_dict}, f, ensure_ascii=False, indent=1)
    return status


def load(out_dir, key, scenario):
    d = os.path.join(out_dir, "runs", key, scenario)
    if not os.path.exists(os.path.join(d, "multi.npz")):
        return None
    z = np.load(os.path.join(d, "multi.npz"))
    R = {k: z[k] for k in z.files}
    R["m"] = json.load(open(os.path.join(d, "metrics.json"), encoding="utf-8"))
    R["eps"] = np.linalg.norm(R["p"] - R["r"], axis=2)
    R["spot"] = np.einsum("nf,tfk->tnk", R["W"], R["lead"])
    R["place"] = np.linalg.norm(R["p"] - R["spot"], axis=2)
    R["centre"] = R["lead"].mean(axis=1) - R["offsets"].mean(axis=0)
    return R


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def summarize(a, runs):
    """표와 페이지에 쓰는 숫자 (구간 = attack 구간, 공격 없는 run 도 같은 구간)."""
    t0, t1 = a.window
    out = {}
    for key, pos, att, label, group in CASES:
        Rn, Ra = runs.get((key, "none")), runs.get((key, "atk"))
        if Rn is None or Ra is None:
            continue
        kn, ka = (Rn["t"] >= t0) & (Rn["t"] <= t1), (Ra["t"] >= t0) & (Ra["t"] <= t1)
        ap = Rn["t"] <= 12.0
        row = {"label": label, "group": group, "pos": pos, "att": att,
               "eps_none_mm": 1e3 * rms(Rn["eps"][kn]), "eps_atk_mm": 1e3 * rms(Ra["eps"][ka]),
               "eps_atk_max_mm": 1e3 * float(Ra["eps"][ka].max()),
               "place_none_mm": 1e3 * rms(Rn["place"][kn]), "place_atk_mm": 1e3 * rms(Ra["place"][ka]),
               "hull_atk_max_mm": 1e3 * float(Ra["m"].get("hull_max_all_m", float("nan"))),
               "ufb_atk": rms(np.linalg.norm(Ra["ufb"][ka], axis=2)), "w_rms": rms(np.linalg.norm(Ra["w"][ka], axis=2)),
               "att_none_deg": float(np.mean(Rn["m"].get("rms_att_deg") or [np.nan])),
               "att_atk_deg": float(np.mean(Ra["m"].get("rms_att_deg") or [np.nan])),
               "t_arrive_s": Rn["m"].get("t_arrive_s"), "min_spacing_m": min(Rn["m"]["min_spacing_m"], Ra["m"]["min_spacing_m"]),
               "v_peak_none": float(np.abs(Rn["v"][ap][:, :, :2]).max()), "l2": L2.get(key),
               "diverged": bool(Rn["m"].get("diverged") or Ra["m"].get("diverged"))}
        row["share_mm"] = float(np.sqrt(max(row["eps_atk_mm"] ** 2 - row["eps_none_mm"] ** 2, 0.0)))
        R0 = runs.get((key, "atk0"))
        if R0 is not None:
            row["v_peak_atk0"] = float(np.abs(R0["v"][R0["t"] <= 12.0][:, :, :2]).max())
        if key == "smc":
            err = Ra["w"][ka] - Ra["dhat"][ka]
            row["dob_err_ratio"] = rms(err[:, :, :2]) / max(rms(Ra["w"][ka][:, :, :2]), 1e-12)
        if key == "adp":
            row["W_end"] = [float(x) for x in Ra["cw"][-1].mean(axis=0)]
        out[key] = row
    return out


def write_table(a, out_dir, S):
    head = ["제어기 (위치 / 자세)", "구분", "공격 없음 |ε| RMS [mm]", "공격 중 |ε| RMS [mm]", "공격 중 최대 [mm]", "공격 몫 [mm]",
            "자리 오차 RMS [mm]", "자세 오차 RMS [deg]", "되먹임 RMS [m/s²]", "L2 이득", "비고"]
    rows = []
    for key, pos, att, label, group in CASES:
        r = S.get(key)
        if r is None:
            continue
        rows.append([f"{label} / {ANAME[att_of(a, att)]}", "보안 제어기" if group == "sec" else "비교군", f"{r['eps_none_mm']:.1f}",
                     f"{r['eps_atk_mm']:.1f}", f"{r['eps_atk_max_mm']:.1f}", f"{r['share_mm']:.1f}", f"{r['place_atk_mm']:.1f}",
                     f"{r['att_atk_deg']:.2f}", f"{r['ufb_atk']:.2f}", "—" if r["l2"] is None else f"{r['l2']:.3f}", NOTE[key]])
    with open(os.path.join(out_dir, "table.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([head] + rows)
    t0, t1 = a.window
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", f"{MODE[getattr(a, 'mode', 'numpy')]}.  네 기체 전체, t = {t0:g}–{t1:g} s (공격 구간; 공격 없는 비행도 같은 구간).  |ε| = |p_i − r_i| (이웃·리더 평균 기준에서 벗어난 거리).  "
           "공격 몫 = √(공격 중² − 공격 없음²).  자리 오차 = 오차가 모두 0 일 때 설 자리까지의 거리.  L2 이득 = 단일 기체 닫힌 루프의 공격 → 비용 출력 이득(작을수록 좋다, 선형 제어기만).  "
           f"공격: 모든 기체의 가속 명령에 다주파 사인(최대 1.2 m/s², RMS {next(iter(S.values()))['w_rms']:.2f} m/s²)."]
    with open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1, default=float)


# ---------------------------------------------------------------- 패널 (받은 axes 에 그린다)
def _hull_order(off):
    c = off[:, :2].mean(axis=0)
    return [int(i) for i in np.argsort(np.arctan2(off[:, 1] - c[1], off[:, 0] - c[0]))]


def p_mission3d(ax, R, a, P, fs=8.0):
    t, p, lead = R["t"], R["p"], R["lead"]
    N = p.shape[1]
    t0, t1 = a.window
    order = _hull_order(R["offsets"])
    for T in np.arange(0.0, t[-1] + 1e-9, 9.0):
        k = int(np.searchsorted(t, T))
        q = lead[min(k, len(t) - 1)][order + [order[0]]]
        ax.plot(q[:, 1], q[:, 0], -q[:, 2], color=P["INK2"], lw=0.7, ls=(0, (4, 3)))
    ax.plot([], [], color=P["INK2"], lw=0.7, ls=(0, (4, 3)), label="리더 4대의 사각형 (9 s 마다)")
    ka = (t >= t0) & (t <= t1)
    for i in range(N):
        E, Nn, U = p[:, i, 1], p[:, i, 0], -p[:, i, 2]
        ax.plot(E, Nn, U, color=UAV_COLORS[i], lw=0.8, alpha=0.55)
        ax.plot(E[ka], Nn[ka], U[ka], color=UAV_COLORS[i], lw=1.9, label=f"기체 {i + 1}")
        ax.scatter(E[0], Nn[0], U[0], color=UAV_COLORS[i], s=14, depthshade=False)
        ax.text(E[0], Nn[0], U[0] + 0.25, f"{i + 1}", color=P["INK"], fontsize=fs - 0.5, ha="center")
    allp = np.r_[p.reshape(-1, 3), lead.reshape(-1, 3)]
    E, Nn, U = allp[:, 1], allp[:, 0], -allp[:, 2]
    cE, cN, cU = (E.max() + E.min()) / 2, (Nn.max() + Nn.min()) / 2, (U.max() + U.min()) / 2
    h = max(np.ptp(E), np.ptp(Nn)) / 2 * 1.04
    hz = max(np.ptp(U) / 2 * 1.15, 0.35 * h)
    ax.set_xlim(cE - h, cE + h); ax.set_ylim(cN - h, cN + h); ax.set_zlim(cU - hz, cU + hz)
    ax.set_box_aspect((1, 1, hz / h), zoom=1.0)
    ax.set_xlabel("동 [m]", labelpad=-4, fontsize=fs); ax.set_ylabel("북 [m]", labelpad=-4, fontsize=fs)
    ax.set_zlabel("고도 [m]", labelpad=-6, fontsize=fs)
    ax.view_init(elev=27, azim=-58); ax.tick_params(labelsize=fs - 1.5, pad=-2)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(P["SURF"]); axis.pane.set_edgecolor(P["GRID"]); axis._axinfo["grid"]["color"] = P["GRID"]
        axis._axinfo["grid"]["linewidth"] = 0.5
    ax.legend(loc="upper left", fontsize=fs - 1, handlelength=1.6, borderaxespad=0.6, labelspacing=0.25)


def p_environment(ax, R, a, P, fs=9.0):
    """임무 구성 평면도: 시작점, leader 사각형과 그 경로, 각 기체가 설 자리, 누가 누구를 듣는지
    (화살표 j -> i: 기체 i 가 j 의 위치를 쓴다)."""
    from matplotlib.patches import FancyArrowPatch
    t, lead, off, W = R["t"], R["lead"], R["offsets"], R["W"]
    order = _hull_order(off)
    c = R["centre"]
    ax.plot(c[:, 1], c[:, 0], color=P["INK2"], lw=1.0, label="리더 중심의 경로")
    for k, lab in ((0, "t = 0"), (len(t) - 1, f"t = {t[-1]:.0f} s")):
        q = lead[k][order + [order[0]]]
        ax.fill(q[:, 1], q[:, 0], color=P["BAND"], lw=0, zorder=0)
        ax.plot(q[:, 1], q[:, 0], color=P["INK2"], lw=0.8, ls=(0, (4, 3)))
        ax.text(q[:, 1].mean(), q[:, 0].max() + 0.25, f"리더 사각형 ({lab})", ha="center", va="bottom", fontsize=fs - 1.5, color=P["INK2"])
    spot0 = W @ lead[0]
    for f in range(lead.shape[1]):
        ax.plot(lead[0, f, 1], lead[0, f, 0], marker="s", ms=5, mfc=P["SURF"], mec=P["INK"], mew=1.0, ls="none")
        o = off[f, :2] / max(np.linalg.norm(off[f, :2]), 1e-9)
        ax.text(lead[0, f, 1] + 0.45 * o[1], lead[0, f, 0] + 0.45 * o[0], f"L{f + 1}", ha="center", va="center", fontsize=fs - 1, color=P["INK"])
    N = R["p"].shape[1]
    for i in range(N):
        s0 = R["p"][0, i]
        ka = t <= 9.0                                     # 접근 구간만 (그 뒤로는 경로가 서로 겹친다)
        ax.plot(R["p"][ka, i, 1], R["p"][ka, i, 0], color=UAV_COLORS[i], lw=1.2, alpha=0.8)
        ax.plot(s0[1], s0[0], marker="o", ms=7, color=UAV_COLORS[i], ls="none")
        right = any(j != i and 0.0 < s0[1] - R["p"][0, j, 1] < 4.5 and abs(s0[0] - R["p"][0, j, 0]) < 1.2 for j in range(N))
        ax.text(s0[1] + (0.35 if right else -0.35), s0[0] - 0.1, f"기체 {i + 1} 출발 (고도 {-s0[2]:.1f} m)",
                ha="left" if right else "right", va="center", fontsize=fs - 1, color=P["INK"])
        ax.plot(spot0[i, 1], spot0[i, 0], marker="+", ms=8, mew=1.3, color=UAV_COLORS[i], ls="none")
    A = np.zeros((N, N))
    for i in range(N):                                    # 기본 순환 그래프: 기체 i 가 기체 i + 1 을 듣는다
        A[i, (i + 1) % N] = 1.0
    for i in range(N):
        for j in range(N):
            if A[i, j] > 0:
                ax.add_patch(FancyArrowPatch((spot0[j, 1], spot0[j, 0]), (spot0[i, 1], spot0[i, 0]), arrowstyle="-|>",
                                             mutation_scale=7, lw=0.9, color=P["INK"], shrinkA=5, shrinkB=5, zorder=4))
    ax.plot([], [], marker="+", ms=8, mew=1.3, color=P["INK"], ls="none", label="각 기체가 설 자리")
    ax.plot([], [], marker="s", ms=5, mfc=P["SURF"], mec=P["INK"], ls="none", label="가상 리더")
    ax.plot([], [], marker=r"$\rightarrow$", ms=9, color=P["INK"], ls="none", label="이웃의 위치를 듣는 방향")
    ax.set_aspect("equal"); ax.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("동 [m]", fontsize=fs); ax.set_ylabel("북 [m]", fontsize=fs); ax.tick_params(labelsize=fs - 1.5, length=2)
    ax.margins(0.10)
    x0, x1 = ax.get_xlim()
    ax.set_xlim(x0 - 0.42 * (x1 - x0), x1)               # 왼쪽에 시작점 라벨 자리를 둔다
    ax.plot([], [], color=UAV_COLORS[0], lw=1.2, alpha=0.8, label="기체의 접근 경로 (처음 9 s)")
    ax.legend(loc="upper left", fontsize=fs - 1.5, handlelength=1.4, labelspacing=0.3)


def p_footprint(ax, R, a, P, title, fs=7.5, lim=None):
    t0, t1 = a.window
    k = (R["t"] >= t0) & (R["t"] <= t1)
    rel = R["p"][k] - R["centre"][k][:, None, :]
    off = R["offsets"]
    order = _hull_order(off)
    q = off[order + [order[0]]]
    ax.fill(q[:, 1], q[:, 0], color=P["BAND"], lw=0, zorder=0)
    ax.plot(q[:, 1], q[:, 0], color=P["INK2"], lw=0.7, ls=(0, (4, 3)), zorder=1)
    spot = R["W"] @ off
    for i in range(rel.shape[1]):
        ax.plot(rel[:, i, 1], rel[:, i, 0], color=UAV_COLORS[i], lw=0.7, zorder=2)
        ax.plot(spot[i, 1], spot[i, 0], marker="+", color=P["INK"], ms=5, mew=0.8, zorder=3)
    lim = lim or 2.6
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=fs + 0.5, pad=3)
    ax.tick_params(labelsize=fs - 1.5, length=2)


def p_error(ax, R, a, P, title, ymax, fs=7.5, value=None):
    t, eps = R["t"], 100.0 * R["eps"]
    t0, t1 = a.window
    ax.axvspan(t0, t1, color=P["ATK"], lw=0, zorder=0)
    for i in range(eps.shape[1]):
        ax.plot(t, eps[:, i], color=UAV_COLORS[i], lw=0.75)
    ax.set_xlim(min(10.0, t0 - 4.0), t[-1]); ax.set_ylim(0, ymax)
    ax.set_title(title, loc="left", fontsize=fs + 0.5, pad=3)
    if value is not None:
        ax.text(0.985, 0.93, f"RMS {value / 10:.1f} cm", transform=ax.transAxes, ha="right", va="top", fontsize=fs, color=P["INK"])
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1.5, length=2)


def p_bars(ax, S, P, fs=8.0):
    keys = [k for k, *_ in CASES if k in S]
    y, yy = [], 0.0
    for k in keys:
        if S[k]["group"] == "sec" and y and S[keys[len(y) - 1]]["group"] == "base":
            yy += 0.55
        y.append(yy); yy += 1.0
    y = np.array(y)
    v = np.array([S[k]["eps_atk_mm"] / 10.0 for k in keys])
    n0 = np.array([S[k]["eps_none_mm"] / 10.0 for k in keys])
    col = [SEC if S[k]["group"] == "sec" else BASE for k in keys]
    ax.barh(y, v, height=0.62, color=col, zorder=2)
    ax.plot(n0, y, ls="none", marker="|", ms=9, mew=1.4, color=P["INK"], zorder=3)
    for yi, vi in zip(y, v):
        ax.text(vi + v.max() * 0.015, yi, f"{vi:.1f}", va="center", ha="left", fontsize=fs, color=P["INK"])
    ax.set_yticks(y); ax.set_yticklabels([S[k]["label"] for k in keys], fontsize=fs)
    ax.invert_yaxis(); ax.set_xlim(0, v.max() * 1.16)
    ax.set_xlabel("공격 중 containment 오차 |ε| RMS [cm]", fontsize=fs)
    ax.grid(True, axis="x"); ax.set_axisbelow(True); ax.tick_params(labelsize=fs - 0.5, length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ib, isec = [i for i, k in enumerate(keys) if S[k]["group"] == "base"], [i for i, k in enumerate(keys) if S[k]["group"] == "sec"]
    tr = ax.get_yaxis_transform()
    if ib:
        ax.text(1.0, y[ib[0]] - 0.42, "비교군", transform=tr, ha="right", va="bottom", fontsize=fs - 0.5, color=P["INK2"])
    if isec:
        ax.text(1.0, y[isec[0]] - 0.42, "보안 제어기", transform=tr, ha="right", va="bottom", fontsize=fs - 0.5, color=SEC)
    ax.plot([], [], ls="none", marker="|", ms=8, mew=1.4, color=P["INK"], label="공격 없을 때")
    ax.legend(loc="lower right", fontsize=fs - 0.5, handletextpad=0.2, borderaxespad=0.1)


def p_dob(ax, R, a, P, fs=8.0, uav=0, axis=1):
    t0, t1 = a.window
    k = (R["t"] >= t0 - 1.0) & (R["t"] <= min(t0 + 11.0, t1))
    ax.axvspan(t0, min(t0 + 11.0, t1), color=P["ATK"], lw=0, zorder=0)
    ax.plot(R["t"][k], R["w"][k, uav, axis], color=P["INK"], lw=1.1, label="실제 공격 w")
    ax.plot(R["t"][k], R["dhat"][k, uav, axis], color=SEC, lw=1.3, label="DOB 추정 d̂")
    ax.set_xlim(t0 - 1.0, min(t0 + 11.0, t1)); ax.set_ylabel("m/s²", fontsize=fs); ax.set_xlabel("시간 [s]", fontsize=fs)
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1, length=2)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=fs - 0.3, ncol=2, handlelength=1.4, columnspacing=1.2, borderaxespad=0.15)


def p_mpc(ax, runs, P, vmax, fs=8.0):
    for key, col, lab in (("hinf", BASE, "H∞"), ("mpc", SEC, "게임 MPC")):
        for sc, ls, lw in (("none", "-", 1.3), ("atk0", (0, (3, 2)), 1.0)):
            R = runs.get((key, sc))
            if R is None:
                continue
            k = R["t"] <= 12.0
            ax.plot(R["t"][k], np.abs(R["v"][k][:, :, :2]).max(axis=(1, 2)), color=col, lw=lw, ls=ls,
                    label=f"{lab}" + (" (공격 중)" if sc == "atk0" else ""))
    ax.axhline(vmax, color=P["INK"], lw=0.8, ls=(0, (1, 2)))
    ax.text(11.85, vmax + 0.07, f"한계 {vmax:g} m/s", ha="right", va="bottom", fontsize=fs - 0.3, color=P["INK"])
    ax.set_xlim(0, 12.0); ax.set_ylim(0, None); ax.set_ylabel("속도 [m/s]", fontsize=fs); ax.set_xlabel("시간 [s]", fontsize=fs)
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1, length=2)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=fs - 0.3, ncol=2, handlelength=1.6, labelspacing=0.15,
              columnspacing=1.2, borderaxespad=0.15)


def p_adp(ax, R, P, fs=8.0, uav=0):
    Wstar = (1.8194, 2.1008, 2.3094)                      # gamma 2, Q = R = T = 1 에서의 해석해 W*
    t, W = R["t"], R["cw"][:, uav]
    shade = (P["INK"], "#6b6a66", "#a3a29d")
    for j in range(3):
        ax.plot(t, W[:, j], color=shade[j], lw=1.2)
        ax.plot([t[0], t[-1]], [Wstar[j]] * 2, color=shade[j], lw=0.7, ls=(0, (3, 2)))
        ax.text(t[-1] + 0.6, W[-1, j], f"W{'₁₂₃'[j]}", va="center", ha="left", fontsize=fs - 0.5, color=P["INK"])
    ax.plot([], [], color=P["INK2"], lw=0.7, ls=(0, (3, 2)), label="리카티 해 W*")
    ax.plot([], [], color=P["INK2"], lw=1.2, label="학습 중인 값")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=fs - 0.3, ncol=2, handlelength=1.6, columnspacing=1.2, borderaxespad=0.15)
    ax.set_xlim(0, t[-1] + 5.0); ax.set_xlabel("시간 [s]", fontsize=fs); ax.set_ylabel("가중치", fontsize=fs)
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1, length=2)


def p_structure(ax, P, fs=7.6, isaac=False):
    ax.set_xlim(0, 100); ax.set_ylim(0, 22); ax.axis("off")
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    def box(x, w, title, sub, accent=False, y=7.0, h=9.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.8", lw=0.9,
                                    ec=SEC if accent else P["INK2"], fc=P["SURF"]))
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=P["INK"])
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=fs - 1.3, color=P["INK2"])

    def arrow(x0, x1, y=11.5, **kw):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=0.9, color=P["INK2"], **kw))

    box(0.5, 13.5, "가상 리더 4대", "공통 궤적 + 사각형 배치")
    box(17.5, 16.0, "containment 기준", "r_i = 이웃·리더의 평균")
    box(37.0, 17.5, "위치 제어기", "H∞ · 게임 MPC · SMC+DOB\nLQR · LQI · ADP", accent=True)
    box(62.5, 12.0, "역산", "가속 → 추력·자세")
    box(78.0, 13.0, "자세 제어기", "PX4 (자세·각속도 루프)" if isaac else "SDRE · SMC+DOB\nLQR · ADP", accent=not isaac)
    arrow(14.0, 17.5); arrow(33.5, 37.0); arrow(54.5, 57.2); arrow(59.2, 62.5); arrow(74.5, 78.0); arrow(91.0, 96.5)
    ax.add_patch(__import__("matplotlib.patches", fromlist=["Circle"]).Circle((58.2, 11.5), 1.0, ec=P["INK"], fc=P["SURF"], lw=0.9))
    ax.text(58.2, 11.5, "+", ha="center", va="center", fontsize=fs, color=P["INK"])
    ax.add_patch(FancyArrowPatch((58.2, 19.5), (58.2, 12.6), arrowstyle="-|>", mutation_scale=7, lw=1.1, color=P["CRIT"]))
    ax.text(58.2, 20.0, "FDI 공격 w (가속 명령에 더해진다)", ha="center", va="bottom", fontsize=fs - 0.3, color=P["CRIT"], fontweight="bold")
    ax.text(98.6, 11.5, "기체\n×4", ha="center", va="center", fontsize=fs - 0.5, color=P["INK"])
    ax.add_patch(FancyArrowPatch((98.0, 8.6), (25.5, 6.8), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=P["INK2"],
                                 connectionstyle="bar,angle=0,fraction=-0.055"))
    ax.text(62.0, 1.3, "측정한 위치·속도·자세 (자기 것과 이웃 것).  제어기는 공격 w 를 직접 보지 못한다", ha="center", va="center",
            fontsize=fs - 1.0, color=P["INK2"])


# ---------------------------------------------------------------- 그림
def palette():
    from plot_track import BAND, GRID, INK, INK2, SURF
    return {"BAND": BAND, "GRID": GRID, "INK": INK, "INK2": INK2, "SURF": SURF, "ATK": "#f6e3d9", "CRIT": "#c5362c"}


def figures(a, out_dir, runs, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_track import _style
    _style(plt)
    P = palette()
    t0, t1 = a.window
    made = []

    def save(fig, name, **kw):
        path = os.path.join(out_dir, name)
        fig.savefig(path, dpi=300, **kw)
        plt.close(fig)
        made.append(path)

    hero = runs.get((a.hero, "atk"))
    ymax = 1.12 * 100.0 * max(float(R["eps"][(R["t"] >= t0 - 1.0)].max()) for (k, s), R in runs.items() if s == "atk")
    lim = 1.08 * max(float(np.abs((R["p"] - R["centre"][:, None, :])[(R["t"] >= t0) & (R["t"] <= t1)][:, :, :2]).max())
                     for (k, s), R in runs.items() if s == "atk")
    lim = max(lim, 2.3)
    hl = next(lb for k, _, _, lb, _ in CASES if k == a.hero)

    env = runs.get((a.hero, "none")) or hero
    if env is not None:                                                       # fig 0: 위에서 본 임무 구성
        fig, ax = plt.subplots(figsize=(7.4, 6.4), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.94))
        p_environment(ax, env, a, P, fs=9.5)
        fig.text(0.015, 0.972, f"비행 환경: 가상 리더 4대의 사각형이 {TRAJ[a.traj][3]} 궤적으로 움직이고, 네 기체가 그 안에 모인다",
                 fontsize=11, fontweight="bold", va="center")
        save(fig, "fig0_environment.png")
    if hero is not None:                                                      # fig 1: 3D 임무
        fig = plt.figure(figsize=(7.2, 5.6))
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.93], projection="3d")
        p_mission3d(ax, hero, a, P, fs=9.5)
        fig.text(0.02, 0.965, f"드론 4대 containment {TRAJ[a.traj][3]} 비행, FDI 공격 {t0:g}–{t1:g} s (굵은 선)  ·  위치 {hl} + 자세 "
                 f"{ANAME[att_of(a, next(at for k, _, at, _, _ in CASES if k == a.hero))]}" + ("  ·  Isaac Sim" if getattr(a, "mode", "") == "isaac" else ""),
                 fontsize=11, fontweight="bold", va="center")
        save(fig, "fig1_mission3d.png")

    for name, panel, sup in (("fig2_footprint.png", "foot", f"공격 중({t0:g}–{t1:g} s) 네 기체가 움직인 자리: 리더와 같이 움직이는 좌표에서 위에서 본 모습"),
                             ("fig3_error_time.png", "err", "containment 오차 |ε_i|(t): 기체가 이웃·리더 평균 기준에서 벗어난 거리")):
        fig, axs = plt.subplots(2, 3, figsize=(9.0, 6.0 if panel == "foot" else 4.6), sharex=True, sharey=True, layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.93))
        for (key, _, att, label, group), ax in zip(CASES, axs.ravel()):
            R = runs.get((key, "atk"))
            if R is None:
                ax.axis("off"); continue
            ttl = f"{label}  ({'보안 제어기' if group == 'sec' else '비교군'})"
            if panel == "foot":
                p_footprint(ax, R, a, P, ttl, fs=9.0, lim=lim)
            else:
                p_error(ax, R, a, P, ttl, ymax, fs=9.0, value=S[key]["eps_atk_mm"])
        if panel == "foot":
            for ax in axs[-1]:
                ax.set_xlabel("동 [m]")
            for ax in axs[:, 0]:
                ax.set_ylabel("북 [m]")
        else:
            for ax in axs[-1]:
                ax.set_xlabel("시간 [s]")
            for ax in axs[:, 0]:
                ax.set_ylabel("|ε| [cm]")
        fig.text(0.012, 0.972, sup, fontsize=11, fontweight="bold", va="center")
        fig.legend(handles=[plt.Line2D([], [], color=UAV_COLORS[i], lw=1.4, label=f"기체 {i + 1}") for i in range(4)],
                   loc="upper right", ncol=4, fontsize=8.5, bbox_to_anchor=(0.995, 0.945), handlelength=1.4, columnspacing=1.0)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")       # fig 4: 막대
    p_bars(ax, S, P, fs=9.5)
    ax.set_title("공격 중 containment 오차: 여섯 제어기", loc="left", fontsize=11, pad=8)
    save(fig, "fig4_rms_bars.png")

    R = runs.get(("smc", "atk"))
    if R is not None:                                                       # fig 5: DOB
        fig, ax = plt.subplots(figsize=(6.4, 3.1), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.90))
        p_dob(ax, R, a, P, fs=9.5)
        fig.text(0.015, 0.955, "DOB 가 추정한 공격과 실제 공격 (기체 1, 동쪽 축)", fontsize=11, fontweight="bold", va="center")
        save(fig, "fig5_dob.png")
    vmax = 2.0
    if runs.get(("mpc", "none")) is not None:                               # fig 6: MPC 속도 제한
        fig, ax = plt.subplots(figsize=(6.4, 3.4), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.90))
        p_mpc(ax, runs, P, vmax, fs=9.5)
        fig.text(0.015, 0.955, "자리로 다가가는 동안의 속도 (네 기체·수평 두 축의 최대): 게임 MPC 는 한계를 지킨다", fontsize=11, fontweight="bold", va="center")
        save(fig, "fig6_mpc.png")
    R = runs.get(("adp", "atk"))
    if R is not None:                                                       # fig 7: ADP 가중치
        fig, ax = plt.subplots(figsize=(6.4, 3.1), layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.90))
        p_adp(ax, R, P, fs=9.5)
        fig.text(0.015, 0.955, "ADP 크리틱 가중치 (기체 1): 리카티로 구한 H∞ 게임의 해로 모인다", fontsize=11, fontweight="bold", va="center")
        save(fig, "fig7_adp.png")
    fig = plt.figure(figsize=(9.0, 2.1))                                    # fig 8: 구조도
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    p_structure(ax, P, fs=9.0, isaac=getattr(a, "mode", "") == "isaac")
    save(fig, "fig8_structure.png")
    made.append(page(a, out_dir, runs, S, plt, P, ymax, vmax))
    return made


def page(a, out_dir, runs, S, plt, P, ymax, vmax):
    """같은 패널로 만든 A4 세로 한 장."""
    t0, t1 = a.window
    fig = plt.figure(figsize=(8.27, 11.69))
    X0, X1 = 0.055, 0.955
    best = min(S, key=lambda k: S[k]["eps_atk_mm"])
    hl = next(lb for k, _, _, lb, _ in CASES if k == a.hero)
    fig.text(X0, 0.970, "FDI 공격에 버티는 드론 4대 containment 제어" + ("  (Isaac Sim)" if getattr(a, "mode", "") == "isaac" else ""),
             fontsize=15.5, fontweight="bold", va="center")
    fig.text(X0, 0.951, "가속 명령에 들어오는 공격을 가정하고 보안 제어기 셋(H∞ · 게임 MPC · SMC+DOB)을 설계해,", fontsize=8.8, color=P["INK2"], va="center")
    fig.text(X0, 0.938, "비교군 셋(LQR · LQI · ADP)과 같은 임무·같은 공격으로 견주었다." + ("  Isaac Sim + PX4 SITL 에서 위치 루프를 바꿔 끼운 결과다."
             if getattr(a, "mode", "") == "isaac" else ""), fontsize=8.8, color=P["INK2"], va="center")

    def head(x, y, s):
        fig.text(x, y, s, fontsize=9.4, fontweight="bold", va="bottom", color=P["INK"])

    ax = fig.add_axes([X0, 0.838, X1 - X0, 0.088]); p_structure(ax, P, fs=7.4, isaac=getattr(a, "mode", "") == "isaac")
    head(X0, 0.815, f"① 임무: 리더 사각형 안에 모여 {TRAJ[a.traj][3]} 비행 (위치 {hl}, 굵은 선 = 공격 구간)")
    hero = runs.get((a.hero, "atk"))
    if hero is not None:
        ax = fig.add_axes([X0 - 0.045, 0.518, 0.555, 0.29], projection="3d"); p_mission3d(ax, hero, a, P, fs=7.4)
    head(0.565, 0.815, "② 공격 중 오차: 여섯 제어기")
    ax = fig.add_axes([0.655, 0.668, X1 - 0.655, 0.134]); p_bars(ax, S, P, fs=7.6)
    r_s, r_h, r_l = S.get("smc"), S.get("hinf"), S.get("lqr")
    lines = []
    if r_h and r_l:
        lines.append(f"H∞ {r_h['eps_atk_mm'] / 10:.1f} cm, LQR {r_l['eps_atk_mm'] / 10:.1f} cm: 최악 공격을 설계에 넣은 만큼 줄어든다.")
    if r_s and r_h:
        lines.append(f"SMC+DOB {r_s['eps_atk_mm'] / 10:.1f} cm: 공격을 추정해 지워 H∞ 의 {100 * r_s['eps_atk_mm'] / r_h['eps_atk_mm']:.0f} %.")
    if S.get("mpc") and S["mpc"].get("v_peak_atk0") is not None and r_h:
        lines.append(f"게임 MPC: 오차는 H∞ 와 같고, 접근 속도를 {r_h['v_peak_none']:.1f} → {S['mpc']['v_peak_none']:.1f} m/s 로 묶는다.")
    if S.get("adp"):
        lines.append(f"ADP {S['adp']['eps_atk_mm'] / 10:.1f} cm: 학습이 끝나면 H∞ 와 같은 이득이 된다.")
    lines.append(f"공격: 모든 기체에 다주파 사인(기체마다 위상이 다르다), 최대 1.2 m/s².")
    for j, s in enumerate(lines):
        fig.text(0.565, 0.626 - 0.0158 * j, "· " + s, fontsize=7.3, color=P["INK"], va="center")

    head(X0, 0.500, "③ 시간에 따른 containment 오차 |ε_i| [cm]  (가로축 시간 [s], 색 = 기체, 옅은 띠 = 공격 구간)")
    gx, gw, gh, gy = 0.012, (X1 - X0 - 2 * 0.012) / 3, 0.078, 0.027
    for j, (key, _, att, label, group) in enumerate(CASES):
        R = runs.get((key, "atk"))
        row, colu = divmod(j, 3)
        ax = fig.add_axes([X0 + colu * (gw + gx), 0.400 - row * (gh + gy), gw, gh])
        if R is None:
            ax.axis("off"); continue
        p_error(ax, R, a, P, f"{label}  ·  {'보안 제어기' if group == 'sec' else '비교군'}", ymax, fs=7.2, value=S[key]["eps_atk_mm"])
        if row == 0:
            ax.set_xticklabels([])
        if colu:
            ax.set_yticklabels([])
    yb, hb, wb = 0.158, 0.078, (X1 - X0 - 2 * 0.060) / 3
    xs = [X0 + j * (wb + 0.060) for j in range(3)]
    yh = yb + hb + 0.022
    head(xs[0] - 0.02, yh, "④ SMC+DOB: 공격을 추정한다")
    R = runs.get(("smc", "atk"))
    if R is not None:
        ax = fig.add_axes([xs[0], yb, wb, hb]); p_dob(ax, R, a, P, fs=6.8); ax.set_xlabel("")
    head(xs[1] - 0.02, yh, "⑤ 게임 MPC: 속도 한계를 지킨다")
    if runs.get(("mpc", "none")) is not None:
        ax = fig.add_axes([xs[1], yb, wb, hb]); p_mpc(ax, runs, P, vmax, fs=6.8); ax.set_xlabel("")
    head(xs[2] - 0.02, yh, "⑥ ADP: 같은 게임의 해로 수렴")
    R = runs.get(("adp", "atk"))
    if R is not None:
        ax = fig.add_axes([xs[2], yb, wb, hb]); p_adp(ax, R, P, fs=6.8); ax.set_xlabel("")

    cols = [("제어기 (위치 / 자세)", X0, "left"), ("구분", 0.285, "left"), ("공격 없음", 0.455, "right"), ("공격 중", 0.535, "right"),
            ("최대", 0.605, "right"), ("자세 오차", 0.690, "right"), ("특징", 0.715, "left")]
    y0 = 0.124
    for name, x, ha in cols:
        fig.text(x, y0, name, fontsize=7.3, fontweight="bold", ha=ha, va="center", color=P["INK2"])
    fig.add_artist(plt.Line2D([X0, X1], [y0 - 0.008, y0 - 0.008], color=P["GRID"], lw=0.8))
    for j, (key, _, att, label, group) in enumerate(CASES):
        r = S.get(key)
        if r is None:
            continue
        y = y0 - 0.0155 * (j + 1) - 0.002
        vals = [f"{label} / {ANAME[att_of(a, att)]}", "보안 제어기" if group == "sec" else "비교군", f"{r['eps_none_mm'] / 10:.2f} cm",
                f"{r['eps_atk_mm'] / 10:.1f} cm", f"{r['eps_atk_max_mm'] / 10:.1f} cm", f"{r['att_atk_deg']:.2f}°", NOTE[key]]
        for (name, x, ha), v in zip(cols, vals):
            fig.text(x, y, v, fontsize=7.3, ha=ha, va="center", color=SEC if (name == "구분" and group == "sec") else P["INK"],
                     fontweight="bold" if key == best and name == "공격 중" else "normal")
    fig.text(X0, 0.011, f"{MODE[getattr(a, 'mode', 'numpy')]}, 네 기체 전체의 RMS, t = {t0:g}–{t1:g} s.  "
             "|ε| = 기체가 이웃·리더 평균 기준에서 벗어난 거리.", fontsize=6.5, color=P["INK2"], va="center")
    path = os.path.join(out_dir, "page.png")
    fig.savefig(path, dpi=300)
    fig.savefig(os.path.join(out_dir, "page.pdf"))
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", default="helix", choices=sorted(TRAJ), help="leader 공통 궤적")
    ap.add_argument("--window", nargs=2, type=float, metavar=("T0", "T1"), help="attack 구간 [s] (기본: 궤적마다 정한 값)")
    ap.add_argument("--duration", type=float, help="기본: 궤적마다 정한 값")
    ap.add_argument("--phase", default="0,75,150,225", help="UAV 별 사인 attack 위상차 [deg], 또는 'same'")
    ap.add_argument("--hero", default="hinf", choices=[k for k, *_ in CASES], help="3D 임무 그림에 보일 조합")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="모든 run 에 주는 점 표기 덮어쓰기")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_multi.yaml"))
    ap.add_argument("--name", help="results/portfolio 아래 폴더 이름 (기본: 궤적 이름)")
    ap.add_argument("--out", help="출력 폴더 (--name 보다 우선)")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    a.window = list(a.window or TRAJ[a.traj][2])
    a.duration = float(a.duration or TRAJ[a.traj][1])
    a.mode = "numpy"
    out_dir = a.out or os.path.join(ROOT, "results", "portfolio", a.name or a.traj)
    os.makedirs(out_dir, exist_ok=True)
    if a.plot_only:
        saved = json.load(open(os.path.join(out_dir, "status.json"), encoding="utf-8"))
        status = saved["status"]
        a.window, a.duration, a.phase = saved["args"]["window"], saved["args"]["duration"], saved["args"].get("phase", "same")
        a.traj = saved["args"].get("traj", "helix")
        a.mode = saved["args"].get("mode", "numpy")
    else:
        status = run_all(a, out_dir)
    runs = {}
    for key, *_ in CASES:
        for sc in ("none", "atk", "atk0"):
            R = load(out_dir, key, sc)
            if R is not None and status.get(f"{key}/{sc}") in ("ok", "diverged"):
                runs[(key, sc)] = R
    S = summarize(a, runs)
    write_table(a, out_dir, S)
    made = figures(a, out_dir, runs, S)
    print(open(os.path.join(out_dir, "table.md"), encoding="utf-8").read())
    for p in made:
        print(f"[portfolio] {p}")
    bad = [k for k, v in status.items() if v != "ok"]
    if bad:
        print(f"[portfolio] not ok: {bad}", file=sys.stderr)
    return 3 if bad or len(S) < len(CASES) else 0


if __name__ == "__main__":
    sys.exit(main())
