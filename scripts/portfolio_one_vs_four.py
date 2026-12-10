#!/usr/bin/env python3
"""포트폴리오 실험 2: UAV 한 대 공격 대 네 대 모두 공격, helix 궤적, attack 세 종류.

UAV 4 대가 containment 임무를 난다(순환 그래프, virtual leader 4 개, config/multi.yaml). position 제어기마다 공격 없이
한 번, attack 종류마다 UAV 1 만 공격 / 네 대 모두 공격으로 난다. attack 은 attack 구간(helix 15-35 s, 대형이 갖춰진 뒤)
에만 켜지고, 모든 제어기와 공격받는 모든 UAV 에 같다:

    kind   scenarios      attack
    g20    g20_1 g20_4    gamma 2.0 H-inf 게임의 최악 attack:  w_i = L e_i,  e_i = [p_i - r_i; v_i - r_i_dot]
                          (attack.opt.source game, attack/worst_case.py. L 은 gamma-2 H-inf 설계의 L)
    g16    g16_1 g16_4    같은 게임을 gamma 1.6 으로 푼 것 (attacker 이득이 더 크다. 제어기는 설계 그대로)
    sine   s_1   s_4      config/attack.yaml 의 개루프 multi-sine (축당 최대 1.2 m/s^2), 모든 UAV 에 같은 신호
    (none)                공격 없음

세 종류를 쓰는 이유: w = L e 는 오차의 되먹임이라 대형이 갖춰진 뒤에는 추종 오차를 조금 키울 뿐이다(numpy,
gamma 2: 6 -> 8-10 mm). 그래서 더 강한 gamma 1.6 과, 오차와 무관한 개루프 사인 attack(크기는 과하지 않게)을 더했다.

지표 (구간 안, 공격 없는 run 도 같은 구간):
    |eps| RMS      UAV 와 기준 r_i(leader 와 듣는 이웃의 평균) 사이 거리, 네 대 전체
    ratio          attack 있을 때 |eps| RMS / 없을 때
    spot error     모든 오차가 0 일 때 UAV 가 설 자리까지 거리 (한 UAV 의 attack 이 그 기체를 듣는 UAV 로
                   번지는 정도)

    python3 scripts/portfolio_one_vs_four.py                       # numpy, 모든 종류, 출력 results/portfolio_1v4/helix/
    python3 scripts/portfolio_one_vs_four.py --kinds sine          # 일부 종류만
    python3 scripts/portfolio_one_vs_four.py --plot-only           # 그림만 다시
    python3 scripts/run_isaac_containment.py --experiment one_vs_four          # 같은 run 을 Isaac Sim 에서
    python3 scripts/portfolio_one_vs_four.py --plot-only --out results/portfolio_isaac/one_vs_four_helix
출력: <kind>/{fig1_mission3d, fig2_rms_bars, fig3_error_time, fig4_footprint, fig5_spread, fig6_attack}.png,
        <kind>/page.png, <kind>/page.pdf, <kind>/table.md, <kind>/table.csv, summary.json, status.json, runs/<set>/<scenario>/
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

from portfolio_containment import (ANAME, BASE, CASES, MODE, SEC, TRAJ, UAV_COLORS, VARIANT, att_of, load, mode_key,  # noqa: E402
                                   p_footprint, p_mission3d, p_structure, palette, rms)

GAME = ["attack.enabled=true", "attack.profile=opt", "attack.gain=1.0", "attack.opt.scale=1.0", "attack.opt.source=game"]
# 종류 -> (attack 덮어쓰기, 제목, 한 줄 설명)
KINDS = {"g20": (GAME + ["attack.opt.gamma=2.0"], "γ = 2 최악 공격", "H∞ 게임(γ = 2)의 최악 공격(w = L·e, 오차에 비례)"),
         "g16": (GAME + ["attack.opt.gamma=1.6"], "γ = 1.6 최악 공격", "γ = 1.6 으로 푼 게임의 최악 공격(w = L·e, 오차에 비례)"),
         "sine": (["attack.enabled=true", "attack.profile=sine"], "사인 FDI 공격", "다주파 사인 공격(축마다 최대 1.2 m/s², 모든 기체에 같은 신호)")}
SCOLOR = {"none": "#8f8e89", "1": "#2a78d6", "4": "#eb6834"}
SLABEL = {"none": "공격 없음", "1": "1대 공격 (기체 1)", "4": "4대 공격"}
NOTE = {"lqr": "공격 모델 없음", "lqi": "공격 모델 없음 + 적분", "adp": "H∞ 게임을 비행 중 학습 (참고 코드)",
        "hinf": "최악 공격을 가정한 게임 (γ = 2)", "mpc": "같은 게임 + 속도·가속 제약", "smc": "공격을 추정해서 지움"}
SHORT = {"mpc": "게임\nMPC", "smc": "SMC\n+DOB"}


def scen(kind: str, n: str) -> str:
    return "none" if n == "none" else {"g20": "g20_", "g16": "g16_", "sine": "s_"}[kind] + n


def scenarios(kinds) -> list:
    """비행 순서: 공격 없음 먼저, 다음은 종류마다 네 대 공격, 마지막에 한 대 공격."""
    return ["none"] + [scen(k, "4") for k in kinds] + [scen(k, "1") for k in kinds]


def overrides(a, scenario: str) -> list:
    """시나리오 하나의 --set 식 (profile 위에 얹는다). numpy run 과 Isaac 일괄 실행이 같이 쓴다."""
    s = list(TRAJ[a.traj][0]) + list(a.set or [])
    if scenario == "none":
        return s + ["attack.enabled=false"]
    kind = {"g20": "g20", "g16": "g16", "s": "sine"}[scenario.rsplit("_", 1)[0]]
    n = scenario.rsplit("_", 1)[1]
    t0, t1 = a.window
    s += list(KINDS[kind][0]) + [f"attack.window.t0={t0:g}", f"attack.window.t1={t1:g}"]
    if n == "1":
        s.append(f"multi.attack_uavs=[{int(a.uav)}]")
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


SAVED = ("profile", "set", "duration", "seed", "traj", "uav", "window", "kinds")


def run_all(a, out_dir):
    a_dict = {k: getattr(a, k) for k in SAVED}
    jobs = [(a_dict, k, p, at, s, os.path.join(out_dir, "runs", k, s)) for k, p, at, _, _ in CASES for s in scenarios(a.kinds)]
    with cf.ProcessPoolExecutor(max_workers=min(a.jobs, len(jobs))) as ex:
        results = list(ex.map(_one, jobs))
    status = {f"{k}/{s}": st for k, s, st, _ in results}
    for k, s, st, d in results:
        if st != "ok":
            print(f"[1v4] {k:5s} {s:6s} {st}" + (f"  ({d})" if d else ""))
    with open(os.path.join(out_dir, "status.json"), "w", encoding="utf-8") as f:
        json.dump({"status": status, "args": dict(a_dict, mode="numpy", experiment="one_vs_four")}, f, ensure_ascii=False, indent=1)
    return status


# ---------------------------------------------------------------- 숫자
def measures(R, a) -> dict:
    t, eps, place = R["t"], R["eps"], R["place"]
    t0, t1 = a.window
    k = (t >= t0) & (t <= t1)
    w = np.linalg.norm(R["w"], axis=2)
    hit = [i for i in range(w.shape[1]) if np.any(R["on"][:, i])]
    n = eps.shape[1]
    return {"eps_mm": 1e3 * rms(eps[k]), "eps_max_mm": 1e3 * float(eps[k].max()), "place_mm": 1e3 * rms(place[k]),
            "eps_uav_mm": [1e3 * rms(eps[k][:, i]) for i in range(n)], "place_uav_mm": [1e3 * rms(place[k][:, i]) for i in range(n)],
            "ufb": rms(np.linalg.norm(R["ufb"][k], axis=2)),
            "w_rms": rms(w[k][:, hit]) if hit else 0.0, "w_max": float(w[k][:, hit].max()) if hit else 0.0,
            "attacked": [i + 1 for i in hit], "diverged": bool(R["m"].get("diverged")),
            "att_deg": float(np.mean(R["m"].get("rms_att_deg") or [np.nan])),
            "min_spacing_m": float(R["m"].get("min_spacing_m", float("nan")))}


def summarize(a, runs, kind) -> dict:
    """attack 종류 하나의 {set: {label, group, none: {...}, 1: {...}, 4: {...}}} (세 run 이 모두 있는 조합만)."""
    out = {}
    for key, pos, att, label, group in CASES:
        got = {n: runs.get((key, scen(kind, n))) for n in ("none", "1", "4")}
        if any(v is None for v in got.values()):
            continue
        row = {"label": label, "group": group, "pos": pos, "att": att, **{n: measures(R, a) for n, R in got.items()}}
        for n in ("none", "1", "4"):
            row[n]["ratio"] = row[n]["eps_mm"] / max(row["none"]["eps_mm"], 1e-12)
        a1 = int(a.uav) - 1
        rest = [i for i in range(len(row["1"]["place_uav_mm"])) if i != a1]
        row["1"]["hit_eps_mm"] = row["1"]["eps_uav_mm"][a1]
        row["1"]["rest_place_mm"] = float(np.sqrt(np.mean([row["1"]["place_uav_mm"][i] ** 2 for i in rest])))
        row["none"]["rest_place_mm"] = float(np.sqrt(np.mean([row["none"]["place_uav_mm"][i] ** 2 for i in rest])))
        out[key] = row
    return out


def unit_of(S):
    """(단위 이름, mm 에서의 배율): 오차가 작으면 mm, 아니면 cm."""
    top = max([S[k][n]["eps_mm"] for k in S for n in ("none", "1", "4")] + [0.0])
    return ("mm", 1.0) if top < 60.0 else ("cm", 0.1)


def write_table(a, out_dir, S, kind):
    u, f = unit_of(S)
    head = ["제어기 (위치 / 자세)", "구분", f"|ε| RMS [{u}]: 공격 없음", "1대 공격", "4대 공격", "배율: 1대", "4대", f"최대 |ε| [{u}]: 4대",
            f"1대 공격: 기체 {a.uav} 의 |ε| [{u}]", f"나머지 세 대의 자리 오차 [{u}]", "공격 RMS [m/s²]: 4대", "공격 최대: 4대", "비고"]
    rows = []
    for key, pos, att, label, group in CASES:
        r = S.get(key)
        if r is None:
            continue
        rows.append([f"{label} / {ANAME[att_of(a, att)]}", "보안 제어기" if group == "sec" else "비교군"]
                    + [f"{f * r[n]['eps_mm']:.1f}" for n in ("none", "1", "4")] + [f"{r[n]['ratio']:.2f}" for n in ("1", "4")]
                    + [f"{f * r['4']['eps_max_mm']:.1f}", f"{f * r['1']['hit_eps_mm']:.1f}", f"{f * r['1']['rest_place_mm']:.1f}",
                       f"{r['4']['w_rms']:.3f}", f"{r['4']['w_max']:.3f}", NOTE[key]])
    with open(os.path.join(out_dir, "table.csv"), "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows([head] + rows)
    t0, t1 = a.window
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", f"{MODE[mode_key(a)]}.  공격: {KINDS[kind][2]}, 공격 구간 t = {t0:g}–{t1:g} s 에만, 모든 제어기에 같은 공격.  "
           f"1대 = 기체 {a.uav} 만, 4대 = 네 대 모두.  모든 값은 공격 구간의 값(공격 없는 비행도 같은 구간), |ε| 는 네 기체 전체의 RMS.  "
           f"배율 = 공격 중 RMS / 공격 없음 RMS.  자리 오차 = 오차가 모두 0 일 때 설 자리까지의 거리.  공격 RMS·최대는 공격받은 기체의 |w|."]
    with open(os.path.join(out_dir, "table.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")


# ---------------------------------------------------------------- 패널
def _rows(S):
    keys = [k for k, *_ in CASES if k in S]
    y, yy = [], 0.0
    for j, k in enumerate(keys):
        if j and S[k]["group"] == "sec" and S[keys[j - 1]]["group"] == "base":
            yy += 0.5
        y.append(yy); yy += 1.0
    return keys, np.array(y)


def p_group(ax, S, P, field, xlabel, fmt=".1f", fs=7.6, legend=True, scale=1.0):
    """제어기마다 막대 세 개(공격 없음, 한 대 공격, 네 대 공격). 값은 막대 끝에 적는다."""
    keys, y = _rows(S)
    h = 0.25
    vmax = max([scale * S[k][n][field] for k in keys for n in ("none", "1", "4")] + [1e-9])
    for j, n in enumerate(("none", "1", "4")):
        v = np.array([scale * S[k][n][field] for k in keys])
        ax.barh(y + (j - 1) * (h + 0.03), v, height=h, color=SCOLOR[n], zorder=2, label=SLABEL[n])
        for yi, vi in zip(y, v):
            ax.text(vi + vmax * 0.012, yi + (j - 1) * (h + 0.03), format(vi, fmt), va="center", ha="left", fontsize=fs - 1.2, color=P["INK"])
    ax.set_yticks(y); ax.set_yticklabels([S[k]["label"] for k in keys], fontsize=fs)
    ax.invert_yaxis(); ax.set_xlim(0, vmax * (1.5 if legend else 1.2))      # 짧은 막대 옆에 범례 자리를 둔다
    ax.set_xlabel(xlabel, fontsize=fs)
    ax.grid(True, axis="x"); ax.set_axisbelow(True); ax.tick_params(labelsize=fs - 0.5, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    tr = ax.get_yaxis_transform()
    ib = [i for i, k in enumerate(keys) if S[k]["group"] == "base"]
    isec = [i for i, k in enumerate(keys) if S[k]["group"] == "sec"]
    if ib:
        ax.text(1.0, y[ib[0]] - 0.52, "비교군", transform=tr, ha="right", va="bottom", fontsize=fs - 0.5, color=P["INK2"])
    if isec:
        ax.text(1.0, y[isec[0]] - 0.52, "보안 제어기", transform=tr, ha="right", va="bottom", fontsize=fs - 0.5, color=SEC)
    if legend:
        ax.legend(loc="lower right", fontsize=fs - 0.8, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.25)


def p_time(ax, runs, key, kind, a, P, title, ymax, f, fs=7.2):
    """매 순간 네 UAV 의 |eps_i| RMS, 세 시나리오, attack 구간 음영."""
    t0, t1 = a.window
    ax.axvspan(t0, t1, color=P["ATK"], lw=0, zorder=0)
    for n in ("none", "1", "4"):
        R = runs.get((key, scen(kind, n)))
        if R is None:
            continue
        ax.plot(R["t"], f * 1e3 * np.sqrt(np.mean(np.square(R["eps"]), axis=1)), color=SCOLOR[n], lw=0.9,
                zorder=3 if n != "none" else 2, label=SLABEL[n])
    ax.set_xlim(t0 - 3.0, min(t1 + 7.0, a.duration)); ax.set_ylim(0, ymax)
    ax.set_title(title, loc="left", fontsize=fs + 0.5, pad=3)
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1.5, length=2)


def p_spread(ax, S, P, f, u, fs=7.2):
    """한 대 공격: 제어기마다 각 UAV 가 자기 자리에서 얼마나 더 멀어졌는지 (attack 빼기 none, 구간 RMS)."""
    keys = [k for k, *_ in CASES if k in S]
    n = len(S[keys[0]]["1"]["place_uav_mm"])
    x = np.arange(len(keys), dtype=float)
    bw = 0.8 / n
    for i in range(n):
        d = np.array([f * (S[k]["1"]["place_uav_mm"][i] - S[k]["none"]["place_uav_mm"][i]) for k in keys])
        ax.bar(x + (i - (n - 1) / 2) * bw, d, width=bw * 0.86, color=UAV_COLORS[i], zorder=2, label=f"기체 {i + 1}")
    ax.axhline(0.0, color=P["INK2"], lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([SHORT.get(k, S[k]["label"]) for k in keys], fontsize=fs - 0.8)
    ax.set_ylabel(f"자리 오차 증가 [{u}]", fontsize=fs)
    ax.grid(True, axis="y"); ax.set_axisbelow(True); ax.tick_params(labelsize=fs - 1.0, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper right", fontsize=fs - 1.0, ncol=2, handlelength=0.9, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1,
              labelspacing=0.2)


def p_attack(ax, runs, kind, a, P, fs=7.2, sets=(("lqr", BASE), ("hinf", SEC), ("smc", "#1baf7a"))):
    """네 대 공격 시나리오에서 공격받는 UAV 의 |w| (되먹임 attack 은 만나는 오차에 비례한다)."""
    lab = {k: lb for k, _, _, lb, _ in CASES}
    t0, t1 = a.window
    ax.axvspan(t0, t1, color=P["ATK"], lw=0, zorder=0)
    for key, col in sets:
        R = runs.get((key, scen(kind, "4")))
        if R is None:
            continue
        ax.plot(R["t"], np.linalg.norm(R["w"][:, int(a.uav) - 1], axis=1), color=col, lw=0.9, label=lab[key])
        if kind == "sine":
            break                                                  # 제어기와 무관하게 같은 신호
    ax.set_xlim(t0 - 2.0, t1 + 2.0); ax.set_ylim(bottom=0)
    ax.set_ylabel("|w| [m/s²]", fontsize=fs)
    ax.grid(True, axis="y"); ax.tick_params(labelsize=fs - 1.0, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if kind != "sine":
        ax.legend(loc="upper right", fontsize=fs - 0.8, handlelength=1.2, borderaxespad=0.1, labelspacing=0.25)


def p_ratio(ax, S, P, fs=7.2):
    """attack 에 의한 오차 증폭 (RMS 있음 / 없음), 한 대와 네 대."""
    keys = [k for k, *_ in CASES if k in S]
    x = np.arange(len(keys), dtype=float)
    for j, n in enumerate(("1", "4")):
        v = np.array([S[k][n]["ratio"] for k in keys])
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.34, color=SCOLOR[n], zorder=2, label=SLABEL[n])
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi * 1.01, f"{vi:.2f}" if vi < 10 else f"{vi:.0f}", ha="center", va="bottom",
                    fontsize=fs - 2.0, color=P["INK"])
    ax.axhline(1.0, color=P["INK2"], lw=0.6, ls=(0, (1, 2)))
    ax.set_xticks(x); ax.set_xticklabels([SHORT.get(k, S[k]["label"]) for k in keys], fontsize=fs - 0.8)
    ax.set_ylabel("공격 중 / 공격 없음", fontsize=fs)
    top = max(S[k][n]["ratio"] for k in keys for n in ("1", "4"))
    ax.set_ylim(0, max(top * 1.3, 1.3))
    ax.grid(True, axis="y"); ax.set_axisbelow(True); ax.tick_params(labelsize=fs - 1.0, length=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper left", fontsize=fs - 1.0, ncol=2, handlelength=0.9, handletextpad=0.3, columnspacing=0.8, borderaxespad=0.1)


def _lim(R4, R1, a):
    """평면도 틀의 반폭: leader 사각형에 경로가 닿는 범위를 더한다."""
    t0, t1 = a.window
    far = 2.3
    for R in (R4, R1):
        if R is not None:
            k = (R["t"] >= t0) & (R["t"] <= t1)
            far = max(far, float(np.abs((R["p"][k] - R["centre"][k][:, None, :])[:, :, :2]).max()) + 0.2)
    return min(far, 6.0)


# ---------------------------------------------------------------- 그림
def figures(a, top_dir, runs, S, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_track import _style
    _style(plt)
    P = palette()
    made = []
    out_dir = os.path.join(top_dir, kind)
    os.makedirs(out_dir, exist_ok=True)
    isaac = getattr(a, "mode", "numpy") == "isaac"
    tag = f"  (Isaac Sim · {VARIANT[mode_key(a)]})" if isaac else ""
    lab = {k: lb for k, _, _, lb, _ in CASES}
    t0, t1 = a.window
    name = KINDS[kind][1]

    def save(fig, fname, **kw):
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=300, **kw)
        plt.close(fig)
        made.append(path)

    R4, R1 = runs.get((a.hero, scen(kind, "4"))), runs.get((a.hero, scen(kind, "1")))
    if R4 is not None:
        fig = plt.figure(figsize=(7.2, 5.6))
        ax = fig.add_axes([0.0, 0.0, 1.0, 0.93], projection="3d")
        p_mission3d(ax, R4, a, P, fs=9.0)
        fig.text(0.02, 0.965, f"드론 4대 containment {TRAJ[a.traj][3]} 비행, {name} {t0:g}–{t1:g} s (굵은 선){tag}  ·  위치 {lab[a.hero]}, 4대 공격",
                 fontsize=10.0, fontweight="bold", va="center")
        save(fig, "fig1_mission3d.png")
    if not S:
        return made
    u, f = unit_of(S)
    sel = [R for (k, s), R in runs.items() if s in ("none", scen(kind, "1"), scen(kind, "4")) and k in S]
    ymax = 1.15 * f * 1e3 * max(float(np.sqrt(np.mean(np.square(R["eps"][(R["t"] >= t0) & (R["t"] <= t1)]), axis=1)).max()) for R in sel)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    p_group(ax, S, P, "eps_mm", f"공격 구간의 containment 오차 |ε| RMS [{u}]", fs=9.0, scale=f)
    fig.suptitle(f"{name}: 1대 공격과 4대 공격{tag}", x=0.02, ha="left", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "fig2_rms_bars.png")

    fig, axs = plt.subplots(2, 3, figsize=(9.6, 5.0), sharex=True, sharey=True)
    for ax, (key, _, _, label, group) in zip(axs.ravel(), CASES):
        p_time(ax, runs, key, kind, a, P, f"{label}  ·  {'보안 제어기' if group == 'sec' else '비교군'}", ymax, f, fs=8.6)
    hd, lb = axs[0, 0].get_legend_handles_labels()
    fig.legend(hd, lb, loc="upper right", bbox_to_anchor=(0.995, 0.995), ncol=3, fontsize=8.0, handlelength=1.4, frameon=False)
    for ax in axs[1]:
        ax.set_xlabel("시간 [s]", fontsize=8.6)
    for ax in axs[:, 0]:
        ax.set_ylabel(f"|ε| [{u}]", fontsize=8.6)
    fig.suptitle(f"{name}: 네 기체 containment 오차의 RMS (옅은 띠 = 공격 구간){tag}", x=0.02, ha="left", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); save(fig, "fig3_error_time.png")

    if R4 is not None and R1 is not None:
        lim = _lim(R4, R1, a)
        fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.0))
        p_footprint(axs[0], R1, a, P, f"1대 공격 (기체 {a.uav})", fs=9.0, lim=lim)
        p_footprint(axs[1], R4, a, P, "4대 공격", fs=9.0, lim=lim)
        for ax in axs:
            ax.set_xlabel("동 [m]", fontsize=9.0)
        axs[0].set_ylabel("북 [m]", fontsize=9.0)
        fig.suptitle(f"{name}: 리더와 함께 움직이는 틀에서 위에서 본 경로 (위치 {lab[a.hero]}, + = 설 자리){tag}", x=0.02, ha="left", fontsize=10.5,
                     fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "fig4_footprint.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    p_spread(ax, S, P, f, u, fs=9.0)
    fig.suptitle(f"{name}: 기체 {a.uav} 한 대만 공격할 때, 기체별 자리 오차 증가{tag}", x=0.02, ha="left", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "fig5_spread.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    p_attack(ax, runs, kind, a, P, fs=9.0); ax.set_xlabel("시간 [s]", fontsize=9.0)
    fig.suptitle(f"{name}: 기체 {a.uav} 에 들어간 공격의 크기 |w|{tag}", x=0.02, ha="left", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94)); save(fig, "fig6_attack.png")
    made.append(page(a, out_dir, runs, S, kind, plt, P, ymax, u, f))
    return made


def page(a, out_dir, runs, S, kind, plt, P, ymax, u, f):
    """A4 세로 한 장."""
    isaac = getattr(a, "mode", "numpy") == "isaac"
    lab = {k: lb for k, _, _, lb, _ in CASES}
    t0, t1 = a.window
    name = KINDS[kind][1]
    fig = plt.figure(figsize=(8.27, 11.69))
    X0, X1 = 0.055, 0.955
    fig.text(X0, 0.970, f"{name}: 1대가 당할 때와 4대가 모두 당할 때" + ("  (Isaac Sim)" if isaac else ""),
             fontsize=15.0, fontweight="bold", va="center")
    fig.text(X0, 0.951, f"가속 명령에 {KINDS[kind][2]}을 공격 구간({t0:g}–{t1:g} s)에 넣었다. 여섯 제어기에 같은 공격을 넣고,",
             fontsize=8.6, color=P["INK2"], va="center")
    fig.text(X0, 0.938, f"기체 {a.uav} 한 대만 공격할 때와 네 대를 모두 공격할 때의 containment 오차를 견주었다."
             + ({"isaac": "  Isaac Sim: 위치 제어기만 바꿔 끼웠고 자세는 PX4 가 맡았다.",
                 "isaac_C": "  Isaac Sim: 위치·자세 제어기 모두 companion 에서 돈다(PX4 는 mixer 만)."}.get(mode_key(a), "")),
             fontsize=8.6, color=P["INK2"], va="center")
    if isaac:
        fig.text(X1, 0.972, VARIANT[mode_key(a)], fontsize=9.6, fontweight="bold", color=SEC, ha="right", va="center")

    def head(x, y, s):
        fig.text(x, y, s, fontsize=9.4, fontweight="bold", va="bottom", color=P["INK"])

    ax = fig.add_axes([X0, 0.838, X1 - X0, 0.088]); p_structure(ax, P, fs=7.4, isaac=mode_key(a) == "isaac")
    head(X0, 0.815, f"① 임무 (위치 {lab[a.hero]}, 4대 공격, 굵은 선 = 공격 구간)")
    R4, R1 = runs.get((a.hero, scen(kind, "4"))), runs.get((a.hero, scen(kind, "1")))
    if R4 is not None:
        ax = fig.add_axes([X0 - 0.045, 0.518, 0.555, 0.29], projection="3d"); p_mission3d(ax, R4, a, P, fs=7.4)
    head(0.565, 0.815, f"② 공격 구간의 오차 |ε| RMS [{u}]")
    ax = fig.add_axes([0.655, 0.640, X1 - 0.655, 0.165])
    p_group(ax, S, P, "eps_mm", f"containment 오차 |ε| RMS [{u}]", fs=7.2, scale=f)
    g = lambda k, n, fld="eps_mm": S[k][n][fld]                                  # noqa: E731
    lines = []
    if "lqr" in S and "hinf" in S:
        lines.append(f"4대 공격: LQR {f * g('lqr', 'none'):.1f} → {f * g('lqr', '4'):.1f} {u}, H∞ {f * g('hinf', 'none'):.1f} → {f * g('hinf', '4'):.1f} {u}.")
    if "smc" in S:
        lines.append(f"SMC+DOB {f * g('smc', 'none'):.1f} → {f * g('smc', '4'):.1f} {u}: 공격을 추정해 지운다.")
    if "hinf" in S:
        lines.append(f"1대 공격 (H∞): 네 대 평균 {f * g('hinf', '1'):.1f} {u}, 기체 {a.uav} 은 {f * g('hinf', '1', 'hit_eps_mm'):.1f} {u}.")
        lines.append(f"공격받지 않은 세 대의 자리 오차: {f * g('hinf', 'none', 'rest_place_mm'):.1f} → {f * g('hinf', '1', 'rest_place_mm'):.1f} {u} (이웃을 따라가므로).")
    wm = max(S[k]["4"]["w_max"] for k in S)
    lines.append(f"공격 크기: 최대 {wm:.2f} m/s²." + ("  오차에 비례하는 공격이라 대형이 선 뒤에는 작다." if kind != "sine" else ""))
    for j, s in enumerate(lines):
        fig.text(0.565, 0.596 - 0.0158 * j, "· " + s, fontsize=7.2, color=P["INK"], va="center")

    head(X0, 0.500, f"③ 네 기체 containment 오차의 RMS [{u}]  (가로축 시간 [s], 옅은 띠 = 공격 구간)")
    gx, gw, gh, gy = 0.012, (X1 - X0 - 2 * 0.012) / 3, 0.078, 0.027
    first = None
    for j, (key, _, att, label, group) in enumerate(CASES):
        row, colu = divmod(j, 3)
        ax = fig.add_axes([X0 + colu * (gw + gx), 0.400 - row * (gh + gy), gw, gh])
        p_time(ax, runs, key, kind, a, P, f"{label}  ·  {'보안 제어기' if group == 'sec' else '비교군'}", ymax, f, fs=7.2)
        first = first or ax
        if row == 0:
            ax.set_xticklabels([])
        if colu:
            ax.set_yticklabels([])
    hd, lb = first.get_legend_handles_labels()
    fig.legend(hd, lb, loc="center right", bbox_to_anchor=(X1 + 0.004, 0.5085), ncol=3, fontsize=6.8, handlelength=1.4, columnspacing=1.2,
               frameon=False, borderaxespad=0.0)

    yb, hb = 0.160, 0.092
    yh = yb + hb + 0.016
    if R4 is not None and R1 is not None:
        lim = _lim(R4, R1, a)
        head(X0, yh, f"④ 위에서 본 대형 (위치 {lab[a.hero]})")
        w2 = hb * 11.69 / 8.27
        for j, (R, ttl) in enumerate(((R1, "1대 공격"), (R4, "4대 공격"))):
            ax = fig.add_axes([X0 + 0.012 + j * (w2 + 0.035), yb, w2, hb]); p_footprint(ax, R, a, P, ttl, fs=6.6, lim=lim)
            if j:
                ax.set_yticklabels([])
    xr = 0.400
    wr = (X1 - xr - 0.065) / 2
    head(xr - 0.02, yh, "⑤ 1대 공격이 이웃으로 번지는 양")
    ax = fig.add_axes([xr + 0.012, yb, wr, hb - 0.012]); p_spread(ax, S, P, f, u, fs=6.4)
    if kind == "sine":
        head(xr + wr + 0.055, yh, "⑥ 들어간 공격 |w|")
        ax = fig.add_axes([xr + wr + 0.077, yb, wr - 0.012, hb - 0.012]); p_attack(ax, runs, kind, a, P, fs=6.4)
    else:
        head(xr + wr + 0.055, yh, "⑥ 오차를 키우는 배율")
        ax = fig.add_axes([xr + wr + 0.077, yb, wr - 0.012, hb - 0.012]); p_ratio(ax, S, P, fs=6.4)

    cols = [("제어기 (위치 / 자세)", X0, "left"), ("구분", 0.262, "left"), ("없음", 0.415, "right"), ("1대", 0.470, "right"),
            ("4대", 0.525, "right"), (f"기체 {a.uav}", 0.610, "right"), ("나머지", 0.680, "right"), ("특징", 0.705, "left")]
    y0 = 0.121
    fig.text(0.470, y0 + 0.012, f"|ε| RMS [{u}]", fontsize=7.0, ha="center", va="center", color=P["INK2"])
    fig.text(0.630, y0 + 0.012, f"1대 공격: |ε| · 자리 오차 [{u}]", fontsize=7.0, ha="center", va="center", color=P["INK2"])
    for nm, x, ha in cols:
        fig.text(x, y0, nm, fontsize=7.2, fontweight="bold", ha=ha, va="center", color=P["INK2"])
    fig.add_artist(plt.Line2D([X0, X1], [y0 - 0.008, y0 - 0.008], color=P["GRID"], lw=0.8))
    for j, (key, _, att, label, group) in enumerate(CASES):
        r = S.get(key)
        if r is None:
            continue
        y = y0 - 0.0148 * (j + 1) - 0.002
        vals = ([f"{label} / {ANAME[att_of(a, att)]}", "보안 제어기" if group == "sec" else "비교군"]
                + [f"{f * r[n]['eps_mm']:.1f}" for n in ("none", "1", "4")]
                + [f"{f * r['1']['hit_eps_mm']:.1f}", f"{f * r['1']['rest_place_mm']:.1f}", NOTE[key]])
        for (nm, x, ha), v in zip(cols, vals):
            fig.text(x, y, v, fontsize=7.2, ha=ha, va="center", color=SEC if (nm == "구분" and group == "sec") else P["INK"])
    fig.text(X0, 0.011, f"{MODE[mode_key(a)]}.  공격 구간 {t0:g}–{t1:g} s 의 값.  |ε| = 이웃·리더 평균 기준에서 벗어난 거리.",
             fontsize=6.4, color=P["INK2"], va="center")
    path = os.path.join(out_dir, "page.png")
    fig.savefig(path, dpi=300)
    fig.savefig(os.path.join(out_dir, "page.pdf"))
    plt.close(fig)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", default="helix", choices=sorted(TRAJ))
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), choices=list(KINDS), help="날리거나 그릴 attack 종류")
    ap.add_argument("--window", nargs=2, type=float, metavar=("T0", "T1"), help="attack 구간 [s] (기본: 궤적마다 정한 값)")
    ap.add_argument("--duration", type=float, help="기본: 궤적마다 정한 값")
    ap.add_argument("--uav", type=int, default=1, help="한 대 공격 시나리오에서 공격받는 UAV")
    ap.add_argument("--hero", default="hinf", choices=[k for k, *_ in CASES], help="3D 와 평면도 그림에 보일 조합")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="모든 run 에 주는 점 표기 덮어쓰기")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--profile", default=os.path.join(ROOT, "config", "profiles", "numpy_multi.yaml"))
    ap.add_argument("--name", help="results/portfolio_1v4 아래 폴더 이름 (기본: 궤적 이름)")
    ap.add_argument("--out", help="출력 폴더 (--name 보다 우선)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args(argv)
    a.duration = float(a.duration or TRAJ[a.traj][1])
    a.window = list(a.window or TRAJ[a.traj][2])
    a.mode = "numpy"
    out_dir = a.out or os.path.join(ROOT, "results", "portfolio_1v4", a.name or a.traj)
    os.makedirs(out_dir, exist_ok=True)
    if a.plot_only:
        saved = json.load(open(os.path.join(out_dir, "status.json"), encoding="utf-8"))
        status = saved["status"]
        for k in ("duration", "traj", "uav", "window"):
            if k in saved["args"]:
                setattr(a, k, saved["args"][k])
        a.mode = saved["args"].get("mode", "numpy")
        a.wiring = saved["args"].get("wiring", "A")
    else:
        status = run_all(a, out_dir)
    runs = {}
    for key, *_ in CASES:
        for sc in scenarios(a.kinds):
            R = load(out_dir, key, sc)
            if R is not None and status.get(f"{key}/{sc}") in ("ok", "diverged"):
                runs[(key, sc)] = R
    summary, made = {}, []
    for kind in a.kinds:
        S = summarize(a, runs, kind)
        if not S:
            print(f"[1v4] {kind}: no complete set yet")
            continue
        summary[kind] = S
        os.makedirs(os.path.join(out_dir, kind), exist_ok=True)
        write_table(a, os.path.join(out_dir, kind), S, kind)
        made += figures(a, out_dir, runs, S, kind)
        print(f"\n== {KINDS[kind][1]}\n" + open(os.path.join(out_dir, kind, "table.md"), encoding="utf-8").read())
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    for p in made:
        print(f"[1v4] {p}")
    bad = [k for k, v in status.items() if v != "ok"]
    if bad:
        print(f"[1v4] not ok: {bad}", file=sys.stderr)
    return 3 if bad or any(len(summary.get(k, {})) < len(CASES) for k in a.kinds) else 0


if __name__ == "__main__":
    sys.exit(main())
