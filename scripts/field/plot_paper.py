#!/usr/bin/env python3
"""논문 스타일 containment 그림 (Yang et al., IEEE T-Cyb 2025, Figs. 4 / 6 / 14 의 MATLAB 모양).

3D (왼쪽): UAV p_i 는 색 실선 (MATLAB 기본 색), virtual leader p_0^(j) 와 snapshot 시각마다의 leader 삼각형
(containment 영역)은 연한 회색 점선. UAV 사이 선은 기본으로 그리지 않는다 (--uav-links 면 같은 시각의 세 UAV 를
진한 검정 점선 삼각형으로 잇는다). 오른쪽: UAV 마다 containment 오차 |p_i - (W L)_i| [m], 공격 구간은 음영.
3D panel 의 공격 표시: 공격이 켜진 동안 난 구간 아래, box 바닥의 연한 빨간 사각형 (--attack-3d floor | box | none).

    --axes xyz  (기본) 실제 3D;   --axes xyt  p_x, p_y 를 시간축 위에 (어떤 경로도 겹치지 않게 그린다)
    --no-leaders  UAV 만 (예: VS 2 바퀴);   --frames N  leader 삼각형 수 (0 = 없음);   --t0 / --t1  시간 창을 자른다

    python3 scripts/field/plot_paper.py results/swarm_isaac/<run> --flight VC
    python3 scripts/field/plot_paper.py results/swarm_isaac/<run> --flight VS --no-leaders --frames 0
"""
import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UAV_C = ["#0072bd", "#d95319", "#edb120"]          # MATLAB 기본 색 순서
LEAD_C = "#9a9a9a"                                 # virtual leader: 연한 회색
HULL_C = "#b8b8b8"
LINK_C = "#1a1a1a"                                 # 세 UAV 를 잇는 삼각형: 진한 점선
ATK_C = "#fbdcdc"                                  # 공격: 오차 panel 과 같은 연한 빨강
ATK_EDGE = "#e7a6a6"


def matlab_look(plt):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "stixsans", "font.size": 9, "axes.linewidth": 0.6,
                         "xtick.direction": "in", "ytick.direction": "in", "legend.fancybox": False,
                         "legend.edgecolor": "#262626", "legend.framealpha": 1.0})


def style_3d(ax):
    for q in (ax.xaxis, ax.yaxis, ax.zaxis):
        q.pane.set_facecolor((1, 1, 1, 1))
        q.pane.set_edgecolor("#bfbfbf")
        q._axinfo["grid"].update(color="#e3e3e3", linewidth=0.5)
        q.line.set_color("#262626")
        q.line.set_linewidth(0.6)
    ax.tick_params(labelsize=8, pad=0)


def load_data(run: str, flight: str, field: bool = False, t0=None, t1=None) -> dict:
    """MATLAB 용으로 내보낸 run (scripts/field/export_matlab.py, 없으면 만든다)을 [t0, t1] 로 잘라 읽는다.
    반환 키: t, P / L / S (n_t, 3, 3, NED) = UAV / leader / 자리, A (n_t, 3) = 공격 켜짐, c0 = 시작 때 leader 무게중심."""
    from scipy.io import loadmat
    mat = os.path.join(run, "matlab_data.mat")
    if not os.path.isfile(mat):
        cmd = [sys.executable, os.path.join(ROOT, "scripts", "field", "export_matlab.py"), run, "--flight", flight]
        subprocess.run(cmd + ([] if field else ["--sitl"]), check=True, capture_output=True)
    m = loadmat(mat)
    t, P, L, S, A = m["t"].ravel(), m["p"], m["lead"], m["spot"], m["atk"] > 0.5
    c0 = L[0].mean(axis=0)                      # 원점: 비행 시작 때 leader 무게중심
    keep = (t >= (t0 if t0 is not None else -np.inf)) & (t <= (t1 if t1 is not None else np.inf))
    return {"t": t[keep], "P": P[keep], "L": L[keep], "S": S[keep], "A": A[keep], "c0": c0}


def attack_zone(ax, pts: np.ndarray, zlo: float, zhi: float, mode: str = "floor", pad: float = 0.35, view=(20.0, -58.0)):
    """공격이 켜진 동안 난 구간을 3D 에 표시한다 (오차 panel 음영과 짝). pts (m, 3) = 그 구간에 그린 점.
      floor  box 바닥 (z = zlo)의 연한 빨간 사각형
      box    그 구간을 감싸는 zlo .. zhi 의 연한 빨간 육면체. 보는 쪽 반대편 면은 비행선보다 먼저, 보는 쪽 면은
             나중에 아주 옅게 그려 선이 유리 상자 안에 있는 것처럼 보이게 한다. 모서리는 얇게
    반환: 바닥 네 꼭짓점 (mode 가 none 이거나 점이 없으면 None)."""
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    if mode == "none" or len(pts) == 0:
        return None
    (x0, y0), (x1, y1) = pts[:, :2].min(0) - pad, pts[:, :2].max(0) + pad
    floor = [(x0, y0, zlo), (x1, y0, zlo), (x1, y1, zlo), (x0, y1, zlo)]
    if mode == "floor":
        ax.add_collection3d(Poly3DCollection([floor], facecolor=ATK_C, edgecolor=ATK_EDGE, linewidths=0.7, alpha=0.9, zorder=1))
        return floor
    lid = [(x, y, zhi) for x, y, _ in floor]
    el, az = np.radians(view[0]), np.radians(view[1])
    cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])        # 보는 사람 쪽 방향
    faces = [(floor, (0, 0, -1)), (lid, (0, 0, 1))] + [
        ([floor[i], floor[(i + 1) % 4], lid[(i + 1) % 4], lid[i]], n) for i, n in enumerate(((0, -1, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0)))]
    back = [f for f, n in faces if np.dot(n, cam) <= 0.0]
    front = [f for f, n in faces if np.dot(n, cam) > 0.0]
    edges = lambda fs: [[f[i], f[(i + 1) % 4]] for f in fs for i in range(4)]             # noqa: E731
    ax.add_collection3d(Poly3DCollection(back, facecolor=ATK_C, edgecolor="none", alpha=0.55, zorder=1))
    ax.add_collection3d(Line3DCollection(edges(back), colors=ATK_EDGE, linewidths=0.6, alpha=0.75, zorder=1.5))
    ax.add_collection3d(Poly3DCollection(front, facecolor=ATK_C, edgecolor="none", alpha=0.10, zorder=7))
    ax.add_collection3d(Line3DCollection(edges(front), colors=ATK_EDGE, linewidths=0.8, alpha=0.95, zorder=8))
    return floor


def attack_arrow3d(ax, fl, z: float, view=(20.0, -58.0), lift: float = 0.18, text: str = "attack"):
    """3D panel 의 공격 구간 위에 양방향 화살표와 글자를 단다 (오차 panel 의 화살표와 짝).
    화살표는 보는 사람에게서 가장 먼 모서리를 따라 높이 z 에서 LIFT 만큼 위에 긋는다. 그 위에는 배경만 있어
    비행선과 겹치지 않는다. 글자는 화살표 가운데 위에 쓴다. fl = attack_zone() 이 돌려준 바닥 네 꼭짓점."""
    from matplotlib.patches import FancyArrowPatch
    from mpl_toolkits.mplot3d import proj3d

    class _Arrow3D(FancyArrowPatch):
        def __init__(self, p0, p1, **kw):
            super().__init__((0, 0), (0, 0), **kw)
            self._p = (p0, p1)

        def do_3d_projection(self, renderer=None):
            (xa, ya, za), (xb, yb, zb) = self._p
            xs, ys, zs = proj3d.proj_transform((xa, xb), (ya, yb), (za, zb), self.axes.M)
            self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
            return float(np.min(zs))

    el, az = np.radians(view[0]), np.radians(view[1])
    cam = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az)])
    c = [np.array(q[:2], float) for q in fl]
    i = int(np.argmin([np.dot(0.5 * (c[k] + c[(k + 1) % 4]), cam) for k in range(4)]))     # 보는 사람에게서 가장 먼 모서리
    a, b = c[i], c[(i + 1) % 4]
    if np.dot(b - a, [-np.sin(az), np.cos(az)]) < 0:            # 화면에서 a 가 왼쪽, b 가 오른쪽이 되게
        a, b = b, a
    za = z + lift
    ax.add_artist(_Arrow3D((a[0], a[1], za), (b[0], b[1], za), arrowstyle="<->", mutation_scale=9, lw=0.9, color="#262626",
                           shrinkA=0, shrinkB=0, zorder=9))
    m = 0.5 * (a + b)
    ax.text(m[0], m[1], za + 0.10, text, zdir=(b[0] - a[0], b[1] - a[1], 0.0), ha="center", va="bottom", fontsize=9,
            color="#262626", zorder=10)                       # 화살표 방향을 따라 쓴다


def error_panels(fig, cells, d: dict, ymax=None, err_overlay=None, legend: str = "auto", attack_label: str = "legend"):
    """오차 panel 세 개 ||p_i - (W L)_i|| 를 grid cell CELLS 에 위에서 아래로 그리고 axes 를 돌려준다.
    err_overlay: draw() 와 같다.
    legend: "auto"   err_overlay 가 있으면 맨 위 panel 위쪽, 없으면 오른쪽 위 작은 상자
            "inside" 맨 위 panel 안 오른쪽 위의 MATLAB 스타일 상자, 한 줄에 항목 하나
            "none"
    attack_label: "legend" 음영 구간을 legend 항목으로 넣는다. "arrow" 맨 위 panel 의 음영 구간 위에 양방향 화살표와
            글자를 쓰고 legend 항목은 넣지 않는다."""
    t, P, S, A = d["t"], d["P"], d["S"], d["A"]
    e = np.linalg.norm(P - S, axis=2)
    emax = max(float(c["e"].max()) for c in err_overlay) if err_overlay else float(e.max())
    ym = ymax if ymax is not None else max(0.05, 1.15 * emax)
    axs = []
    for k in range(3):
        a2 = fig.add_subplot(cells[k])
        axs.append(a2)
        dd = np.diff(np.r_[0, A[:, k].astype(int), 0]); s0, s1 = np.where(dd == 1)[0], np.where(dd == -1)[0] - 1
        for x0, x1 in zip(s0, s1):
            a2.axvspan(t[x0], t[x1], color=ATK_C, lw=0,
                       label="attack" if (k == 0 and x0 == s0[0] and attack_label == "legend") else None)
            if k == 0 and attack_label == "arrow":
                ya = 0.86 * ym
                a2.annotate("", xy=(t[x1], ya), xytext=(t[x0], ya), zorder=6,
                            arrowprops=dict(arrowstyle="<->", color="#262626", lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
                a2.text(0.5 * (t[x0] + t[x1]), ya + 0.012 * ym, "attack", ha="center", va="bottom", fontsize=8.5, color="#262626", zorder=6)
        if err_overlay:
            for c in err_overlay:
                kwl = {} if c.get("ls", "-") == "-" else {"dashes": c["ls"]}
                a2.plot(c["t"], c["e"][:, k], color=c["color"], lw=c.get("lw", 1.2), label=c["label"] if k == 0 else None, **kwl)
        else:
            a2.plot(t, e[:, k], color=UAV_C[k], lw=1.1)
        a2.set_ylim(0, ym); a2.set_xlim(t[0], t[-1])
        a2.set_ylabel(f"$\\|e_{k + 1}\\|$ (m)")
        a2.grid(True, color="#e3e3e3", lw=0.5)
        a2.tick_params(labelsize=8, top=True, right=True)
        has = bool(a2.get_legend_handles_labels()[0])
        if k == 0 and has and legend == "inside":
            a2.legend(loc="upper right", fontsize=7.5, handlelength=2.6, borderaxespad=0.5, labelspacing=0.3)
        elif k == 0 and has and legend == "auto" and err_overlay:
            n = len(a2.get_legend_handles_labels()[0])
            a2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3 if n > 4 else 2, fontsize=7.5, handlelength=3.4, columnspacing=1.2)
        elif k == 0 and has and legend == "auto":
            a2.legend(loc="upper right", fontsize=7)
        if k < 2:
            a2.set_xticklabels([])
    axs[-1].set_xlabel("$t$ (s)")
    return axs


def draw(fig, cell, d: dict, axes: str = "xyz", frames: int = 7, no_leaders: bool = False, no_err: bool = False,
         view=(20.0, -58.0), zscale: float = 1.0, title=None, attack_3d: str = "floor", ymax=None, legend: bool = True,
         uav_links: bool = False, err_overlay=None, attack_bold: bool = False, err_legend: str = "auto",
         attack_label: str = "legend"):
    """run 하나를 FIG 의 grid cell CELL 에 그린다: 3D panel (왼쪽)과 오차 panel 세 개 (오른쪽). 3D axes 를 돌려준다.
    err_overlay: [{"label", "t", "e" (n_t, 3), "color", "ls" (matplotlib dashes 또는 "-"), "lw"}, ...]. 주면 오차 panel 에
    이 run 의 오차 대신 이 곡선들을 그린다 (예: 한 묶음의 모든 제어기). legend 는 panel 위에 하나.
    attack_bold: 공격 중에 난 구간을 굵게 그린다. err_legend, attack_label: error_panels() 참고.
    attack_label 이 "arrow" 면 3D panel 의 공격 구간에도 legend 항목 대신 글자를 단다 (attack_arrow3d)."""
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    t, P, L, S, A, c0 = d["t"], d["P"], d["L"], d["S"], d["A"], d["c0"]
    if axes == "xyt":
        X = lambda B: np.stack([B[..., 0] - c0[0], B[..., 1] - c0[1], np.broadcast_to(t[:, None], B.shape[:2])], axis=-1)
        zl = "$t$ (s)"
    else:
        X = lambda B: np.stack([B[..., 0] - c0[0], B[..., 1] - c0[1], -B[..., 2]], axis=-1)
        zl = "$p_z$ (m)"
    Pp, Lp = X(P), X(L)
    e = np.linalg.norm(P - S, axis=2)
    if no_err:
        ax = fig.add_subplot(cell, projection="3d")
    else:
        gs = cell.subgridspec(3, 2, width_ratios=[1.7, 1.0], wspace=0.08, hspace=0.12)
        ax = fig.add_subplot(gs[:, 0], projection="3d")
    hs = []
    ax.computed_zorder = False                  # 공격 사각형, leader, UAV 순서로 그린다 (사각형이 선을 덮지 않게)
    if not no_leaders:
        for k in range(3):
            h, = ax.plot(*Lp[:, k].T, "--", color=LEAD_C, lw=0.9, dashes=(4, 3), zorder=2)
        hs.append((h, "virtual leaders"))
        for T in (np.linspace(t[0], t[-1], frames) if frames > 0 else []):
            q = int(np.argmin(np.abs(t - T)))
            ax.plot(*np.vstack([Lp[q], Lp[q][:1]]).T, "--", color=HULL_C, lw=0.7, dashes=(3, 3), zorder=2)
    for k in range(3):
        h, = ax.plot(*Pp[:, k].T, "-", color=UAV_C[k], lw=1.5, zorder=4)
        hs.insert(k, (h, f"UAV {k + 1}"))
        if attack_bold and A[:, k].any():
            ax.plot(*Pp[A[:, k], k].T, "-", color=UAV_C[k], lw=2.8, zorder=4.5, solid_capstyle="round")
    if uav_links and frames > 0:                # 같은 시각의 세 UAV 를 진한 검정 점선으로 잇는다
        for T in np.linspace(t[0], t[-1], frames):
            q = int(np.argmin(np.abs(t - T)))
            h, = ax.plot(*np.vstack([Pp[q], Pp[q][:1]]).T, "--", color=LINK_C, lw=1.1, dashes=(3, 2), zorder=5)
            ax.plot(*Pp[q].T, ls="", marker="o", ms=2.6, color=LINK_C, zorder=6)
        hs.insert(3, (h, "UAV formation"))
    pts = [Pp.reshape(-1, 3)] + ([] if no_leaders else [Lp.reshape(-1, 3)])
    allp = np.vstack(pts)
    lo, hi = allp.min(0), allp.max(0)
    span = np.maximum(hi - lo, 1e-3)
    on = A.any(axis=1)
    if attack_3d != "none" and on.any():
        if axes == "xyt":                       # 시간이 세로축이라 공격 창은 t_on .. t_off 사이의 판이다
            zlo_a, zhi_a, zone = float(t[on][0]), float(t[on][-1]), allp
            mode = "box"
        else:
            zone, mode = np.vstack([Pp[on].reshape(-1, 3), X(S)[on].reshape(-1, 3)]), attack_3d
            # floor: axes box 바닥, box: 공격 중에 난 높이를 감싸는 육면체
            zlo_a, zhi_a = (lo[2], hi[2]) if mode == "floor" else (max(lo[2], zone[:, 2].min() - 0.45), min(hi[2], zone[:, 2].max() + 0.45))
        fl = attack_zone(ax, zone, zlo_a, zhi_a, mode, pad=0.0 if axes == "xyt" else 0.35, view=view)
        lo[:2] = np.minimum(lo[:2], np.min(fl, axis=0)[:2]); hi[:2] = np.maximum(hi[:2], np.max(fl, axis=0)[:2])
        span = np.maximum(hi - lo, 1e-3)
        if attack_label == "arrow" and axes != "xyt":       # 공격 구간 위에 글자를 달고 legend 항목은 넣지 않는다
            attack_arrow3d(ax, fl, zhi_a if mode == "box" else zlo_a, view)
            hi[2] = max(hi[2], (zhi_a if mode == "box" else zlo_a) + 0.18 + 0.30)
            span = np.maximum(hi - lo, 1e-3)
        else:
            hs.append((Patch(facecolor=ATK_C, edgecolor=ATK_EDGE, lw=0.7), "attack"))
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    if axes == "xyt":
        ax.set_box_aspect((span[0], span[1], 1.15 * max(span[0], span[1])))
    else:
        ax.set_box_aspect((span[0], span[1], zscale * span[2]))
    ax.set_xlabel("$p_x$ (m)", labelpad=2); ax.set_ylabel("$p_y$ (m)", labelpad=2); ax.set_zlabel(zl, labelpad=2)
    ax.view_init(elev=view[0], azim=view[1])
    for q in (ax.xaxis, ax.yaxis, ax.zaxis):
        q.set_major_locator(MaxNLocator(5))
    style_3d(ax)
    if legend:
        ax.legend([h for h, _ in hs], [s for _, s in hs], loc="upper left", fontsize=8, handlelength=2.2)
    if title:
        ax.set_title(title, fontsize=10)
    if not no_err:
        error_panels(fig, [gs[k, 1] for k in range(3)], d, ymax, err_overlay, err_legend, attack_label)
    return ax


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--flight", required=True, help="비행 이름 (가중치 W 에만 쓴다): VC, VS, VL, HC, ...")
    ap.add_argument("--field", action="store_true", help="SITL 대신 실기 run (profile field_swarm3)")
    ap.add_argument("--axes", choices=("xyz", "xyt"), default="xyz")
    ap.add_argument("--frames", type=int, default=7, help="그릴 leader 삼각형 수 (0 = 없음)")
    ap.add_argument("--no-leaders", action="store_true", help="UAV 만 그린다")
    ap.add_argument("--no-err", action="store_true", help="3D 만 (오차 panel 없음)")
    ap.add_argument("--view", type=float, nargs=2, default=(20.0, -58.0), metavar=("ELEV", "AZIM"))
    ap.add_argument("--zscale", type=float, default=1.0, help="높이를 이 배율로 늘려 그린다 (xyz)")
    ap.add_argument("--t0", type=float, default=None, help="자르기: 이 임무 시각부터 [s]")
    ap.add_argument("--t1", type=float, default=None, help="자르기: 이 임무 시각까지 [s]")
    ap.add_argument("--attack-3d", choices=("floor", "box", "none"), default="floor",
                    help="3D panel 의 공격 표시: 바닥의 연한 빨간 사각형 (기본) | 바닥 + 옅은 벽 | 없음")
    ap.add_argument("--uav-links", action="store_true", help="snapshot 시각마다 세 UAV 를 잇는다 (진한 점선 삼각형)")
    ap.add_argument("--ymax", type=float, default=None, help="오차 축의 위 끝 [m] (그림끼리 눈금을 맞출 때)")
    ap.add_argument("--pdf", action="store_true", help="<name>.pdf 도 저장한다")
    ap.add_argument("--title", default=None)
    ap.add_argument("-o", "--out", default=None)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = load_data(a.run, a.flight, a.field, a.t0, a.t1)
    matlab_look(plt)
    fig = plt.figure(figsize=(6.4, 5.0) if a.no_err else (11.5, 5.0))
    draw(fig, fig.add_gridspec(1, 1)[0], d, a.axes, a.frames, a.no_leaders, a.no_err, tuple(a.view), a.zscale, a.title,
         a.attack_3d, a.ymax, uav_links=a.uav_links)
    out = a.out or os.path.join(a.run, f"paper_{a.axes}{'_uavs' if a.no_leaders else ''}.png")
    fig.savefig(out, dpi=250, bbox_inches="tight")
    if a.pdf:
        fig.savefig(os.path.splitext(out)[0] + ".pdf", bbox_inches="tight")
    print(f"[plot_paper] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
