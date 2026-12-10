#!/usr/bin/env python3
"""containment 비행의 논문 스타일 3D 그림(논문 Fig. 3 의 모양). follower 경로 p_i 와, --every 초마다 기체 삼각형
(p1-p2-p3, 진한 점선)과 그 중심을 그린다(빨간 선 = 중심의 경로). virtual leader 의 경로와 삼각형은 뒤에 아주 연한
회색으로 둔다.

    python3 scripts/plot_paper3d.py RUN [RUN ...] [--every 10] [--title "..."] [--out file.png]

RUN = multi.npz 가 든 폴더(run_containment.py / run_isaac_swarm.py / merge_swarm_runs.py). 축은 논문과 같다:
p_x = north, p_y = east, p_z = 높이. 세 축의 척도가 같아서 세로로 선 삼각형도 제 모양으로 보인다.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

FOLLOW = ("#0072bd", "#d95319", "#edb120", "#7e2f8e")        # 논문의 MATLAB 색: p1, p2, p3, (p4)
LEAD = ("#7e2f8e", "#77ac30", "#4dbeee", "#a2142f")          # p0^(1), p0^(2), p0^(3), (p0^(4))


def draw(ax, z, every: float, settle_title: str = ""):
    """leader 는 뒤에 아주 연한 회색으로, 기체 삼각형(한 시각의 p1-p2-p3)은 굵게 그린다."""
    t, p, L = z["t"], z["p"], z["lead"]
    X = lambda a: (a[..., 0], a[..., 1], -a[..., 2])          # noqa: E731  (N, E, up)
    n, f = p.shape[1], L.shape[1]
    for k in range(f):
        ax.plot(*X(L[:, k]), color="#cfcfcf", lw=0.9, label="가상 리더 $p_0^{(k)}$" if k == 0 else None)
    for i in range(n):
        ax.plot(*X(p[:, i]), color=FOLLOW[i % len(FOLLOW)], lw=1.4, label=f"$p_{i + 1}$")
    if n >= 3:                                                  # 기체 중심 = 대형이 가는 경로
        ax.plot(*X(p.mean(axis=1)), color="#d62728", lw=2.0, label="기체 삼각형의 중심")
    first, last_c = True, None
    for tk in np.arange(0.0, t[-1] + 1e-9, every):
        k = min(int(np.searchsorted(t, tk)), len(t) - 1)
        c = p[k].mean(axis=0)
        if last_c is not None and np.linalg.norm(c - last_c) < 0.5:     # 끝의 호버 구간에서 삼각형이 겹쳐 쌓이지 않게 한다
            continue
        last_c = c
        lt = np.vstack([L[k], L[k][:1]])
        ax.plot(*X(lt), color="#d9d9d9", lw=0.7, ls="--")
        if n >= 3:
            ft = np.vstack([p[k], p[k][:1]])
            ax.plot(*X(ft), color="#1a1a1a", lw=1.8, ls="--", label="기체 삼각형" if first else None)
            ax.scatter(*X(c[None, :]), color="#d62728", s=18, depthshade=False, zorder=6)
            first = False
        for i in range(n):
            ax.scatter(*X(p[k, i][None, :]), color=FOLLOW[i % len(FOLLOW)], s=22, depthshade=False, zorder=5)
    allp = np.concatenate([p.reshape(-1, 3), L.reshape(-1, 3)])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    zlo, zhi = min(0.0, -hi[2]), -lo[2]                     # 땅에서 위로 잰 높이 (D 는 아래 방향)
    zhi = max(zhi, zlo + 3.0)                               # 평평한 대형에도 읽을 수 있는 높이 축(최소 3 m)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(zlo, zhi)
    ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], zhi - zlo))
    ax.set_xlabel("$p_x$ = 북 (m)"); ax.set_ylabel("$p_y$ = 동 (m)"); ax.set_zlabel("$p_z$ = 높이 (m)")
    ax.view_init(elev=25, azim=-140)                      # 세로로 선 삼각형이 카메라를 향하게 한다
    if settle_title:
        ax.set_title(settle_title, fontsize=11)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--every", type=float, default=10.0, help="삼각형을 그리는 간격 [s]")
    ap.add_argument("--title", action="append", default=[])
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from plot_swarm_flight import _font
    _font()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = len(a.runs)
    fig = plt.figure(figsize=(7.5 * k, 6.2))
    for j, run in enumerate(a.runs):
        z = np.load(os.path.join(run, "multi.npz"))
        ax = fig.add_subplot(1, k, j + 1, projection="3d")
        draw(ax, z, a.every, a.title[j] if j < len(a.title) else "")
        if j == 0:
            ax.legend(loc="upper left", fontsize=9, ncol=2)
    fig.tight_layout()
    out = a.out or os.path.join(a.runs[0], "paper3d.png")
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
