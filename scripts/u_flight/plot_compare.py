#!/usr/bin/env python3
"""U 경로 SITL run 들을 나란히 그린다. 꼴은 plot_run.py 와 같은 MATLAB 꼴.

  위    경로 frame 을 위에서 본 그림: 기체의 자리 (점선) 와 실제 비행 (실선)
  아래  기체별 자리까지 수평 거리 [m], attack 구간은 빨간 음영. 모든 열이 같은 축 크기를 쓴다

    python3 scripts/u_flight/plot_compare.py --bundle A            # 묶음 A 의 position 제어기들 (B, C 도 같다)
    python3 scripts/u_flight/plot_compare.py --ctrl mpc            # position 제어기 하나의 A, B, C
    python3 scripts/u_flight/plot_compare.py RUN RUN ... --titles "a" "b" ... -o out.png
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
from plot_paper import UAV_C, matlab_look  # noqa: E402
from plot_run import ATK_C, ATT_NAME, POS_NAME, load_run, save_fig, spans  # noqa: E402

BASE = os.path.join(ROOT, "results", "u_flight")
ORDER = ["px4", "lqi", "mpc", "smc"]


def find(prefix: str, match: str = "") -> str | None:
    """이름이 PREFIX (예: 'A-P2') 로 시작하고 합친 기록 (multi.npz) 이 있는 가장 최근 run 폴더. 이름에 MATCH 가 있어야 한다."""
    c = [d for d in glob.glob(os.path.join(BASE, prefix + "_*"))
         if os.path.exists(os.path.join(d, "multi.npz")) and match in os.path.basename(d)
         and not os.path.basename(d).endswith("_latekey")]       # attack key 가 0.5 ~ 1.5 s 늦게 눌린 run 은 뺀다
    if match:                                                    # 이름이 MATCH 로 끝나는 run 을 먼저 고른다. MATCH 뒤에 꼬리가
        c = [d for d in c if os.path.basename(d).endswith(match)] or c   # 붙은 run (..._n075_trim5, ..._n075_pl2) 은 변형 run
    return max(c, key=os.path.getmtime) if c else None


def compare(runs: list, titles: list, out: str, suptitle: str | None = None, ymax: float | None = None, pdf: bool = False) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    matlab_look(plt)
    D = [load_run(r) for r in runs]
    m = len(D)
    ym = ymax if ymax is not None else max(0.05, 1.12 * max(float(d["e"].max()) for d in D))
    lo = np.min([np.vstack([d["P"].reshape(-1, 3), d["S"].reshape(-1, 3)]).min(0) for d in D], axis=0)
    hi = np.max([np.vstack([d["P"].reshape(-1, 3), d["S"].reshape(-1, 3)]).max(0) for d in D], axis=0)
    fig = plt.figure(figsize=(3.1 * m + 0.6, 6.6))
    gs = fig.add_gridspec(2, m, height_ratios=[1.75, 1.0], hspace=0.22, wspace=0.10)
    for j, (d, ttl) in enumerate(zip(D, titles)):
        t, P, S, A, e, n = d["t"], d["P"], d["S"], d["A"], d["e"], d["n"]
        ax = fig.add_subplot(gs[0, j])
        for k in range(n):
            ax.plot(S[:, k, 1], S[:, k, 0], "--", color=UAV_C[k], lw=0.9, dashes=(4, 2.5))
            ax.plot(P[:, k, 1], P[:, k, 0], "-", color=UAV_C[k], lw=1.3)
            on = spans(A[:, k])
            for x0, x1 in on:                                   # attack 이 켜지고 꺼진 곳
                ax.plot(P[[x0, x1], k, 1], P[[x0, x1], k, 0], ls="", marker="x", ms=4.5, mew=1.1, color="#c0392b")
            ax.plot(P[0, k, 1], P[0, k, 0], "o", color=UAV_C[k], ms=4, mfc="w", mew=1.1)
            ax.plot(P[-1, k, 1], P[-1, k, 0], "s", color=UAV_C[k], ms=4)
        ax.set_aspect("equal")
        ax.set_xlim(lo[1] - 0.7, hi[1] + 0.7); ax.set_ylim(lo[0] - 0.7, hi[0] + 0.7)
        ax.grid(True, color="#e3e3e3", lw=0.5)
        ax.tick_params(labelsize=8, top=True, right=True)
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("right (m)")
        if j == 0:
            ax.set_ylabel("forward (m)")
        else:
            ax.set_yticklabels([])
        a2 = fig.add_subplot(gs[1, j])
        any_on = A.any(axis=1)
        for x0, x1 in spans(any_on):
            a2.axvspan(t[x0], t[x1], color=ATK_C, lw=0)
        for k in range(n):
            a2.plot(t, e[:, k], color=UAV_C[k], lw=1.0)
        a2.set_ylim(0, ym); a2.set_xlim(t[0], t[-1])
        a2.grid(True, color="#e3e3e3", lw=0.5)
        a2.tick_params(labelsize=8, top=True, right=True)
        a2.set_xlabel("mission time $t$ (s)")
        txt = f"mean {e.mean():.2f}  max {e.max():.2f} m"
        if any_on.any():
            txt += f"\nin the attack: mean {e[any_on].mean():.2f}  max {e[any_on].max():.2f} m"
        a2.text(0.03, 0.95, txt, transform=a2.transAxes, ha="left", va="top", fontsize=7.5, color="#262626", linespacing=1.35)
        if j == 0:
            a2.set_ylabel("distance to its place (m)")
        else:
            a2.set_yticklabels([])
    n = max(d["n"] for d in D)
    hs = [Line2D([], [], color=UAV_C[k], lw=1.3) for k in range(n)] + [Line2D([], [], color="#404040", lw=0.9, ls="--")]
    lb = [f"UAV {k + 1}" for k in range(n)] + ["reference (its place)"]
    if any(d["A"].any() for d in D):
        from matplotlib.patches import Patch
        hs += [Patch(color=ATK_C), Line2D([], [], color="#c0392b", marker="x", ls="")]
        lb += ["attack on", "attack switched on / off"]
    fig.legend(hs, lb, loc="lower center", ncol=len(hs), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.005))
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=0.965)
    fig.subplots_adjust(bottom=0.115)
    save_fig(fig, out, pdf)
    plt.close(fig)
    return out


BUNDLE = {"A": "no attack, PX4 attitude", "B": "sine attack on every vehicle (3/7 to 5/7 of the path), PX4 attitude",
          "C": "sine attack on every vehicle, attitude SMC + DOB, link delay on every vehicle"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--titles", nargs="*", default=None)
    ap.add_argument("--bundle", choices=("A", "B", "C"), default=None)
    ap.add_argument("--ctrl", choices=ORDER, default=None)
    ap.add_argument("--match", default="", help="이름에 이 글자가 든 run 폴더만 (예: _n05 = noise scale 0.5)")
    ap.add_argument("--suptitle", default=None)
    ap.add_argument("--ymax", type=float, default=None)
    ap.add_argument("--pdf", action="store_true", help="<name>.pdf 도 저장")
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)
    if a.bundle:
        pairs = [(find(f"{a.bundle}-P{k}", a.match), POS_NAME[c]) for k, c in enumerate(ORDER)]
        pairs = [(r, t) for r, t in pairs if r]
        runs, titles = [r for r, _ in pairs], [f"position {t}" for _, t in pairs]
        sup = a.suptitle or f"Bundle {a.bundle}: {BUNDLE[a.bundle]}"
        out = a.out or os.path.join(BASE, f"fig_bundle_{a.bundle}{a.match}.png")
    elif a.ctrl:
        k = ORDER.index(a.ctrl)
        pairs = [(find(f"{b}-P{k}", a.match), f"{b}: " + {"A": "no attack, PX4 attitude", "B": "attack, PX4 attitude",
                                                "C": "attack, attitude SMC + DOB, link delay"}[b]) for b in "ABC"]
        pairs = [(r, t) for r, t in pairs if r]
        runs, titles = [r for r, _ in pairs], [t for _, t in pairs]
        sup = a.suptitle or f"Position {POS_NAME[a.ctrl]}"
        out = a.out or os.path.join(BASE, f"fig_ctrl_{a.ctrl}{a.match}.png")
    else:
        runs = a.runs
        titles = a.titles or [os.path.basename(os.path.normpath(r)).split("_")[0] for r in runs]
        sup, out = a.suptitle, a.out or os.path.join(BASE, "fig_compare.png")
    if not runs:
        print("no runs found")
        return 1
    print(f"[plot_compare] saved {compare(runs, titles, out, sup, a.ymax, a.pdf)}  ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
