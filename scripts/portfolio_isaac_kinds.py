#!/usr/bin/env python3
"""공격 종류별 Isaac 결과: 여섯 position 제어기에 gamma-2 최악 attack, gamma-1.6 최악 attack, 사인 attack 을
넣은 비교(--n 4 = 네 UAV 모두, --n 1 = UAV 1 만). scripts/run_isaac_containment.py --experiment one_vs_four 의
run 을 읽는다(portfolio_one_vs_four.py 의 numpy 폴더도 읽는다).

    python3 scripts/portfolio_isaac_kinds.py [--out results/portfolio_isaac/one_vs_four_helix] [--n 4|1]
<out>/ 에 쓰는 것: kinds_<n>uav.png (사인 attack 에서 hero 세트의 3D 경로 + 묶음 막대), kinds_<n>uav.md
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np  # noqa: E402

from portfolio_containment import ANAME, CASES, MODE, SEC, TRAJ, VARIANT, att_of, load, mode_key, p_mission3d, palette, rms  # noqa: E402
from portfolio_one_vs_four import KINDS, scen  # noqa: E402

KCOLOR = {"none": "#8f8e89", "g20": "#2a78d6", "g16": "#1baf7a", "sine": "#eb6834"}
KLABEL = {"none": "공격 없음", "g20": "γ = 2 최악 공격", "g16": "γ = 1.6 최악 공격", "sine": "사인 공격 (축당 최대 1.2 m/s²)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "portfolio_isaac", "one_vs_four_helix"))
    ap.add_argument("--n", default="4", choices=("4", "1"), help="4 = 네 UAV 모두 공격, 1 = UAV 1 만 공격")
    ap.add_argument("--hero", default="hinf")
    a = ap.parse_args(argv)
    saved = json.load(open(os.path.join(a.out, "status.json"), encoding="utf-8"))
    status, args = saved["status"], saved["args"]
    a.window, a.duration, a.traj, a.mode = args["window"], args["duration"], args.get("traj", "helix"), args.get("mode", "numpy")
    a.wiring = args.get("wiring", "A")
    t0, t1 = a.window
    kinds = ["none"] + [k for k in ("g20", "g16", "sine")]
    val, wmax = {}, {}
    runs = {}
    for key, *_ in CASES:
        for kind in kinds:
            sc = scen(kind, a.n) if kind != "none" else "none"
            if status.get(f"{key}/{sc}") != "ok":
                continue
            R = load(a.out, key, sc)
            if R is None:
                continue
            runs[(key, kind)] = R
            k = (R["t"] >= t0) & (R["t"] <= t1)
            val[(key, kind)] = 100.0 * rms(R["eps"][k])
            wmax[(key, kind)] = float(np.linalg.norm(R["w"][k], axis=2).max())
    kinds = [kd for kd in kinds if all((c[0], kd) in val for c in CASES)]       # 모든 세트가 날지 않은 공격 종류는 뺀다
    sets = [c for c in CASES if all((c[0], kd) in val for kd in kinds)]
    if not sets or len(kinds) < 2:
        print("no complete set yet"); return 3

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_track import _style
    _style(plt)
    P = palette()
    isaac = a.mode == "isaac"
    who = "네 대 모두 공격" if a.n == "4" else f"기체 {args.get('uav', 1)} 한 대만 공격"
    fig = plt.figure(figsize=(11.0, 5.6))
    fig.text(0.02, 0.955, f"드론 4대 containment, 공격 종류별 오차" + ("  (Isaac Sim + PX4 SITL)" if isaac else "  (numpy)"),
             fontsize=14.0, fontweight="bold", va="center")
    if isaac:
        fig.text(0.98, 0.955, VARIANT[mode_key(a)], fontsize=11.0, fontweight="bold", color=SEC, ha="right", va="center")
    fig.text(0.02, 0.915, f"{TRAJ[a.traj][3]} 비행, 공격 구간 {t0:g}–{t1:g} s, {who}.  여섯 제어기에 같은 공격"
             + {"isaac": ".  위치 제어기만 바꿔 끼웠고 자세는 PX4 가 맡았다.", "isaac_C": ".  위치·자세 제어기 모두 companion 에서 돈다."}.get(mode_key(a), "."),
             fontsize=9.0, color=P["INK2"], va="center")
    hero = runs.get((a.hero, "sine"))
    if hero is not None:
        ax = fig.add_axes([-0.01, 0.045, 0.50, 0.80], projection="3d")
        p_mission3d(ax, hero, a, P, fs=8.0)
        lab = {k: lb for k, _, _, lb, _ in CASES}
        fig.text(0.02, 0.868, f"위치 {lab[a.hero]}, 사인 공격 (굵은 선 = 공격 구간)", fontsize=9.0, fontweight="bold", va="center")
    ax = fig.add_axes([0.575, 0.11, 0.405, 0.73])
    y, yy = [], 0.0
    for j, c in enumerate(sets):
        if j and c[4] == "sec" and sets[j - 1][4] == "base":
            yy += 0.5
        y.append(yy); yy += 1.0
    y = np.array(y)
    h = 0.76 / len(kinds) - 0.02
    vmax = max(val[(c[0], kd)] for c in sets for kd in kinds)
    for j, kd in enumerate(kinds):
        v = np.array([val[(c[0], kd)] for c in sets])
        ax.barh(y + (j - (len(kinds) - 1) / 2) * (h + 0.02), v, height=h, color=KCOLOR[kd], zorder=2, label=KLABEL[kd])
        for yi, vi in zip(y, v):
            ax.text(vi + vmax * 0.012, yi + (j - (len(kinds) - 1) / 2) * (h + 0.02), f"{vi:.1f}", va="center", ha="left", fontsize=6.8, color=P["INK"])
    ax.set_yticks(y); ax.set_yticklabels([c[3] for c in sets], fontsize=9.0)
    ax.invert_yaxis(); ax.set_xlim(0, vmax * 1.45)
    ax.set_xlabel("공격 구간의 containment 오차 |ε| RMS [cm]", fontsize=9.0)
    ax.grid(True, axis="x"); ax.set_axisbelow(True); ax.tick_params(labelsize=8.5, length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    tr = ax.get_yaxis_transform()
    ib = [i for i, c in enumerate(sets) if c[4] == "base"]
    isec = [i for i, c in enumerate(sets) if c[4] == "sec"]
    if ib:
        ax.text(1.0, y[ib[0]] - 0.52, "비교군", transform=tr, ha="right", va="bottom", fontsize=8.5, color=P["INK2"])
    if isec:
        ax.text(1.0, y[isec[0]] - 0.52, "보안 제어기", transform=tr, ha="right", va="bottom", fontsize=8.5, color=SEC)
    ax.legend(loc="lower right", fontsize=8.0, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    fig.text(0.575, 0.868, "공격 종류별 오차 (네 기체 전체의 RMS)", fontsize=9.0, fontweight="bold", va="center")
    fig.text(0.02, 0.018, f"{MODE[mode_key(a)]}.  |ε| = 기체가 이웃·리더 평균 기준에서 벗어난 거리.", fontsize=6.8, color=P["INK2"], va="center")
    path = os.path.join(a.out, f"kinds_{a.n}uav.png")
    fig.savefig(path, dpi=300); plt.close(fig)

    short = {"g20": "γ 2", "g16": "γ 1.6", "sine": "사인"}
    head = (["제어기 (위치 / 자세)", "구분"] + [KLABEL[k] + " [cm]" for k in kinds] + ["배율: " + short[k] for k in kinds[1:]]
            + ["최대 |w| [m/s²]: " + short[k] for k in kinds[1:]])
    rows = []
    for key, pos, att, label, group in sets:
        n0 = val[(key, "none")]
        rows.append([f"{label} / {ANAME[att_of(a, att)]}", "보안 제어기" if group == "sec" else "비교군"] + [f"{val[(key, k)]:.1f}" for k in kinds]
                    + [f"{val[(key, k)] / n0:.2f}" for k in kinds[1:]] + [f"{wmax[(key, k)]:.2f}" for k in kinds[1:]])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", f"{MODE[mode_key(a)]}.  {TRAJ[a.traj][3]}, 공격 구간 t = {t0:g}–{t1:g} s 에만, {who}, 모든 제어기에 같은 공격.  값은 공격 구간의 네 기체 전체 |ε| RMS "
           f"(공격 없는 비행도 같은 구간), 배율 = 공격 없음 대비.  γ 최악 공격 w = L·e 는 오차에 비례한다(γ 2: H∞ 설계의 L, γ 1.6: 그 가격으로 푼 게임의 L; 제어기는 γ 2 설계 그대로)."]
    with open(os.path.join(a.out, f"kinds_{a.n}uav.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print("\n".join(md)); print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
