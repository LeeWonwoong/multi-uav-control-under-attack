#!/usr/bin/env python3
"""U 경로 SITL run 의 막대 그림: position 제어기 x 묶음.
묶음 A = attack 없음, B = sine attack, C = sine attack 에 attitude SMC + DOB 와 link delay.

    python3 scripts/u_flight/plot_bars.py --match _n075            # -> results/u_flight/fig_bars_n075.png

왼쪽    자리까지 거리 (세 대 합침): 막대 = 평균, 수염 = 95 %, 점 = 최대
오른쪽  대형 오차 (실제 상대 위치와 계획한 상대 위치의 거리): 표시 방법은 같다
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
from plot_compare import BASE, ORDER, POS_NAME, find  # noqa: E402
from plot_paper import matlab_look  # noqa: E402
from plot_run import save_fig  # noqa: E402

BUNDLES = (("A", "A: no attack, PX4 attitude", "#8a8f98"),
           ("B", "B: sine attack, PX4 attitude", "#d55e00"),
           ("C", "C: sine attack, attitude SMC + DOB with the link delay", "#0072b2"))   # Okabe-Ito orange / blue + grey


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--match", default="", help="이름에 이 글자가 든 run 폴더만 (예: _n075 = noise scale 0.75)")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--pdf", action="store_true", help="<name>.pdf 도 저장")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matlab_look(plt)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 3.9), sharey=False)
    w = 0.26
    for ax, (what, key) in zip(axs, (("distance to its place (m)", "track"), ("formation error (m)", "formation"))):
        top = 0.0
        for j, (b, label, col) in enumerate(BUNDLES):
            for k, c in enumerate(ORDER):
                run = find(f"{b}-P{k}", a.match)
                if run is None:
                    continue
                an = json.load(open(os.path.join(run, "analysis.json"), encoding="utf-8"))
                s = an["track_all"]["spot_h"] if key == "track" else an["formation"]["error"]
                x = k + (j - 1) * (w + 0.02)
                ax.bar(x, s["mean"], width=w, color=col, lw=0, label=label if k == (1 if b == "C" else 0) else None, zorder=3)
                ax.plot([x, x], [s["mean"], s["p95"]], color="#303030", lw=0.9, zorder=4)
                ax.plot([x - 0.05, x + 0.05], [s["p95"], s["p95"]], color="#303030", lw=0.9, zorder=4)
                ax.plot(x, s["max"], ls="", marker="o", ms=3.2, mfc="w", mec="#303030", mew=0.9, zorder=5)
                ax.text(x, s["mean"] / 2.0, f"{s['mean']:.2f}", ha="center", va="center", fontsize=7, color="w", rotation=90, zorder=6)
                top = max(top, s["max"])
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([POS_NAME[c] for c in ORDER])
        ax.set_xlabel("position controller")
        ax.set_ylabel(what)
        ax.set_ylim(0, 1.08 * top)
        ax.grid(True, axis="y", color="#e3e3e3", lw=0.5, zorder=0)
        ax.tick_params(top=True, right=True)
    from matplotlib.lines import Line2D
    hs, ls = axs[0].get_legend_handles_labels()
    order = sorted(range(len(ls)), key=lambda i: ls[i])
    hs = [hs[i] for i in order] + [Line2D([], [], color="#303030", lw=0.9, marker="_", ms=7), Line2D([], [], ls="", marker="o", ms=3.2, mfc="w", mec="#303030")]
    ls = [ls[i] for i in order] + ["95 %", "max"]
    fig.legend(hs, ls, loc="lower center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle("U flight, 3 vehicles: bar = mean over the mission and the three vehicles", fontsize=10)
    fig.subplots_adjust(wspace=0.22)
    out = a.out or os.path.join(BASE, f"fig_bars{a.match}.png")
    save_fig(fig, out, a.pdf)
    print(f"[plot_bars] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
