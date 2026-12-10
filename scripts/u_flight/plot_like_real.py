#!/usr/bin/env python3
"""U 경로 SITL run 을 실기 비행 그림과 같은 꼴로 그린다: reference = 회색 점선, 비행 = 점 (10 Hz), MATLAB 3D 상자.
run 마다 3D 패널 하나를 나란히 두어, noise 설정별 흔들림을 실기 비행 그림과 눈으로 견줄 수 있게 한다.

    python3 scripts/u_flight/plot_like_real.py RUN [RUN ...] --titles "..." "..." [--image real.png --image-title "..."] -o out.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
from plot_paper import UAV_C, matlab_look, style_3d  # noqa: E402
from plot_run import ATK_X, load_run, save_fig, spans  # noqa: E402

REF_C = "#7f7f7f"


def panel(ax, d: dict, title: str, view=(24.0, -122.0), every: int = 5, one_colour: bool = False, legend: bool = True):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    P, S, n = d["P"], d["S"], d["n"]
    for k in range(n):
        c = "#000000" if (one_colour or n == 1) else UAV_C[k]
        ax.plot(*S[:, k].T, "--", color=REF_C, lw=1.1, dashes=(5, 3))
        ax.plot(*P[::every, k].T, ls="", marker=".", ms=2.4, color=c)
        for x0, x1 in spans(d["A"][:, k]):                  # attack 이 켜지고 꺼진 곳
            ax.plot(*P[[x0, x1], k].T, ls="", marker="x", ms=6, mew=1.5, color=ATK_X, zorder=6)
    allp = np.vstack([P.reshape(-1, 3), S.reshape(-1, 3)])
    lo, hi = allp.min(0), allp.max(0)
    lo[2], hi[2] = max(0.0, lo[2] - 0.4), hi[2] + 0.4
    span = np.maximum(hi - lo, 1e-3)
    ax.set_xlim(lo[0] - 0.5, hi[0] + 0.5); ax.set_ylim(hi[1] + 0.5, lo[1] - 0.5); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((span[0] + 1.0, span[1] + 1.0, max(1.6 * span[2], 0.28 * max(span[0], span[1]))))
    ax.set_xlabel("forward (m)", labelpad=2); ax.set_ylabel("right (m)", labelpad=2); ax.set_zlabel("z (m)", labelpad=2)
    ax.view_init(elev=view[0], azim=view[1])
    for q in (ax.xaxis, ax.yaxis, ax.zaxis):
        q.set_major_locator(MaxNLocator(5))
    style_3d(ax)
    hs = [Line2D([], [], color=REF_C, lw=1.1, ls="--")] + [
        Line2D([], [], color="#000000" if (one_colour or n == 1) else UAV_C[k], marker=".", ls="", ms=6) for k in range(n)]
    names = ["reference"] + (["flight"] if n == 1 else [f"flight, UAV {k + 1}" for k in range(n)])
    if d["A"].any():
        hs.append(Line2D([], [], color=ATK_X, marker="x", mew=1.5, ls=""))
        names.append("attack on / off")
    if legend:
        ax.legend(hs, names, loc="upper left", fontsize=8)
    e = d["e"]
    ax.set_title(f"{title}\ndistance to the reference: mean {e.mean():.2f}, 95 % {np.percentile(e, 95):.2f}, max {e.max():.2f} m", fontsize=9.5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--titles", nargs="*", default=None)
    ap.add_argument("--image", default=None, help="첫 패널에 넣을 그림 (예: 실기 비행 그림)")
    ap.add_argument("--image-title", default="real flight")
    ap.add_argument("--view", type=float, nargs=2, default=(24.0, -122.0))
    ap.add_argument("--cols", type=int, default=0)
    ap.add_argument("--blank", type=int, nargs="*", default=[], help="비워 둘 칸 번호 (1 = 첫 칸). 예: 9 로 두면 "
                                                                    "C 묶음 (position PX4 없음) 이 A, B 아래에 줄이 맞는다")
    ap.add_argument("--legend-first", action="store_true", help="범례를 첫 패널에만 둔다")
    ap.add_argument("--pdf", action="store_true", help="<name>.pdf 도 저장")
    ap.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matlab_look(plt)
    D = [load_run(r) for r in a.runs]
    titles = a.titles or [d["name"] for d in D]
    m = len(D) + (1 if a.image else 0) + len(a.blank)
    cols = a.cols or m
    rows = int(np.ceil(m / cols))
    fig = plt.figure(figsize=(5.6 * cols, 4.6 * rows))
    j = 0
    if a.image:
        ax = fig.add_subplot(rows, cols, 1)
        ax.imshow(plt.imread(a.image))
        ax.set_axis_off()
        ax.set_title(a.image_title, fontsize=9.5)
        j = 1
    for i, (d, ttl) in enumerate(zip(D, titles)):
        while j + 1 in a.blank:
            j += 1
        ax = fig.add_subplot(rows, cols, j + 1, projection="3d")
        panel(ax, d, ttl, tuple(a.view), legend=(i == 0 or not a.legend_first))
        j += 1
    fig.subplots_adjust(wspace=0.02, hspace=0.12)
    save_fig(fig, a.out, a.pdf)
    print(f"[plot_like_real] saved {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
