#!/usr/bin/env python3
"""U 경로 SITL run 하나의 그림. 꼴은 scripts/field/plot_paper.py 와 같은 MATLAB 꼴.

  왼쪽    3D: 기체의 자리 (W x leaders, 점선) 와 실제 비행 (점, --style line 이면 실선), 경로 frame
          (x = 경로가 처음 나아가는 방향, y = 오른쪽, z = 높이, 원점 = mission 시작 때 leader 중심)
  오른쪽  기체별 자리까지 수평 거리 [m], attack 구간은 빨간 음영

    python3 scripts/u_flight/plot_run.py results/u_flight/A-P2_mpc_px4 [--title "..."] [-o out.png]
run 의 multi.npz 와 uav1/swarm.npz (scripts/run_isaac_swarm.py 출력) 를 읽는다. 위치는 실기 기록과 같이 PX4 추정값 (EKF) 이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
from plot_paper import UAV_C, matlab_look, style_3d  # noqa: E402

ATK_C = "#fbdcdc"            # attack 구간 음영 (plot_paper.py 와 같은 빨강)
ATK_X = "#c0392b"            # attack 켜짐 / 꺼짐 표시 (x 표)
REF_C = "#7f7f7f"            # reference: 실기 비행 그림과 같은 회색 점선
POS_NAME = {"px4": "PX4 PID", "lqi": "LQI", "mpc": "game MPC", "smc": "SMC + DOB", "hinf": "H-inf", "lqr": "LQR"}
ATT_NAME = {"px4": "PX4 PID", "smc": "SMC + DOB", "lqi": "LQI"}


def load_run(run: str) -> dict:
    """경로 frame 으로 옮긴 run. t, P / S (n_t, n, 3) = 비행 / 자리 (앞, 오른쪽, 높이) [m], A = attack 켜짐,
    e = 자리까지 수평 거리 [m], psi = 경로 heading [rad]."""
    z = np.load(os.path.join(run, "multi.npz"))
    W = np.load(os.path.join(run, "uav1", "swarm.npz"))["W"]
    t, p, lead = z["t"], z["p"], z["lead"]
    spot = np.einsum("ij,njk->nik", W, lead)
    c = lead.mean(axis=1)                                   # 경로 = leader 들의 평균 (대형 중심)
    far = np.where(np.linalg.norm(c[:, :2] - c[0, :2], axis=1) > 3.0)[0]
    psi = float(np.arctan2(*(c[far[0], :2] - c[0, :2])[::-1])) if len(far) else 0.0
    cs, sn = np.cos(psi), np.sin(psi)

    def frame(B):
        d = B - np.array([c[0, 0], c[0, 1], 0.0])
        return np.stack([cs * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + cs * d[..., 1], -d[..., 2]], axis=-1)
    met = {}
    try:
        met = json.load(open(os.path.join(run, "metrics.json"), encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"t": t, "P": frame(p), "S": frame(spot), "A": z["on"] > 0.5, "e": np.linalg.norm((p - spot)[..., :2], axis=2),
            "ez": np.abs((p - spot)[..., 2]), "psi": psi, "n": p.shape[1], "metrics": met, "run": run,
            "name": os.path.basename(os.path.normpath(run))}


def title_of(d: dict) -> str:
    m = d["metrics"]
    pos, att = POS_NAME.get(m.get("controller"), str(m.get("controller"))), ATT_NAME.get(m.get("att"), str(m.get("att")))
    atk = f", {m.get('attack_kind')} attack on {'every vehicle' if m.get('attack_uavs') == 'all' else 'UAV ' + str(m.get('attack_uavs'))}" \
        if m.get("attack_key") else ", no attack"
    ld = m.get("link_delay") or {}
    dl = f", link-delay buffer {ld.get('ms'):g} ms" if ld.get("ms") else ""      # node 가 더한 buffer 만 (loop 전체 지연이 아니다)
    return f"position {pos}, attitude {att}{atk}{dl}"


def save_fig(fig, out: str, pdf: bool = False, dpi: int = 300, extra=None) -> str:
    """png 300 dpi 로 저장하고, pdf=True 면 같은 그림을 <name>.pdf 로도 저장한다.
    extra: tight crop 이 남겨야 할 artist (3D 축의 z label 은 오른쪽에 다른 것이 없으면 잘린다)."""
    kw = {"bbox_inches": "tight", **({"bbox_extra_artists": list(extra)} if extra else {})}
    fig.savefig(out, dpi=dpi, **kw)
    if pdf:
        fig.savefig(os.path.splitext(out)[0] + ".pdf", **kw)
    return out


def spans(on: np.ndarray):
    d = np.diff(np.r_[0, on.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def draw(d: dict, out: str, title: str | None = None, view=(24.0, -122.0), ymax: float | None = None,
         style: str = "dots", pdf: bool = False) -> str:
    """style: dots (기본. 실기 비행 그림과 같은 꼴로 reference 는 회색 점선, 비행은 10 Hz 점)
    | line (reference 는 기체 색 점선, 비행은 실선)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    matlab_look(plt)
    t, P, S, A, e, n = d["t"], d["P"], d["S"], d["A"], d["e"], d["n"]
    fig = plt.figure(figsize=(11.5, 5.0))
    gs = fig.add_gridspec(n, 2, width_ratios=[1.6, 1.0], wspace=0.10, hspace=0.14)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    step = max(1, int(round(0.1 / max(float(np.median(np.diff(t))), 1e-3))))          # 0.1 s 마다 점
    for k in range(n):
        if style == "dots":
            ax.plot(*S[:, k].T, "--", color=REF_C, lw=1.1, dashes=(5, 3))
            ax.plot(*P[::step, k].T, ls="", marker=".", ms=2.6, color=UAV_C[k])
        else:
            ax.plot(*S[:, k].T, "--", color=UAV_C[k], lw=1.0, dashes=(4, 2.5), alpha=0.9)
            ax.plot(*P[:, k].T, "-", color=UAV_C[k], lw=1.5)
        ax.plot(*P[0, k][:, None], "o", color=UAV_C[k], ms=4.5, mfc="w", mew=1.2)
        ax.plot(*P[-1, k][:, None], "s", color=UAV_C[k], ms=4.5)
        for x0, x1 in spans(A[:, k]):                       # attack 이 켜지고 꺼진 곳
            ax.plot(*P[[x0, x1], k].T, ls="", marker="x", ms=6.5, mew=1.6, color=ATK_X, zorder=6)
    allp = np.vstack([P.reshape(-1, 3), S.reshape(-1, 3)])
    lo, hi = allp.min(0), allp.max(0)
    lo[2], hi[2] = min(lo[2], 0.0) if hi[2] < 1.0 else lo[2] - 0.3, hi[2] + 0.3
    span = np.maximum(hi - lo, 1e-3)
    ax.set_xlim(lo[0] - 0.5, hi[0] + 0.5); ax.set_ylim(hi[1] + 0.5, lo[1] - 0.5); ax.set_zlim(lo[2], hi[2])   # y 축을 뒤집어 오른쪽이 보는 쪽으로 오게 한다
    ax.set_box_aspect((span[0] + 1.0, span[1] + 1.0, max(1.6 * span[2], 0.28 * max(span[0], span[1]))))
    ax.set_xlabel("forward (m)", labelpad=2); ax.set_ylabel("right (m)", labelpad=2); ax.set_zlabel("height (m)", labelpad=2)
    ax.view_init(elev=view[0], azim=view[1])
    for q in (ax.xaxis, ax.yaxis, ax.zaxis):
        q.set_major_locator(MaxNLocator(5))
    style_3d(ax)
    veh = [Line2D([], [], color=UAV_C[k], marker=".", ls="", ms=7) if style == "dots" else Line2D([], [], color=UAV_C[k], lw=1.5)
           for k in range(n)]
    hs = [Line2D([], [], color=REF_C if style == "dots" else "#404040", lw=1.1, ls="--")] + veh + [
        Line2D([], [], color="#404040", marker="o", mfc="w", ls=""), Line2D([], [], color="#404040", marker="s", ls="")]
    names = ["reference (its place)"] + [f"flight, UAV {k + 1}" for k in range(n)] + ["start", "end"]
    if A.any():
        hs.append(Line2D([], [], color=ATK_X, marker="x", mew=1.6, ls=""))
        names.append("attack on / off")
    ax.legend(hs, names, loc="upper left", fontsize=8, handlelength=2.2)
    ax.set_title(title or title_of(d), fontsize=10)
    ym = ymax if ymax is not None else max(0.05, 1.35 * float(e.max()))        # mean / max 글자를 넣을 여백
    for k in range(n):
        a2 = fig.add_subplot(gs[k, 1])
        sp = spans(A[:, k])
        for j, (x0, x1) in enumerate(sp):
            a2.axvspan(t[x0], t[x1], color=ATK_C, lw=0, label="attack" if (k == 0 and j == 0) else None)
        a2.plot(t, e[:, k], color=UAV_C[k], lw=1.1)
        a2.set_ylim(0, ym); a2.set_xlim(t[0], t[-1])
        a2.set_ylabel(f"$\\|e_{k + 1}\\|$ (m)")
        a2.grid(True, color="#e3e3e3", lw=0.5)
        a2.tick_params(labelsize=8, top=True, right=True)
        a2.text(0.985, 0.90, f"mean {e[:, k].mean():.2f}  max {e[:, k].max():.2f} m", transform=a2.transAxes, ha="right", va="top",
                fontsize=7.5, color="#262626")
        if k == 0 and sp:
            a2.legend(loc="upper left", fontsize=7)
        if k == 0:
            a2.set_title("horizontal distance to its place", fontsize=9)
        if k < n - 1:
            a2.set_xticklabels([])
    a2.set_xlabel("mission time $t$ (s)")
    save_fig(fig, out, pdf)
    plt.close(fig)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--title", default=None)
    ap.add_argument("--view", type=float, nargs=2, default=(24.0, -122.0), metavar=("ELEV", "AZIM"))
    ap.add_argument("--ymax", type=float, default=None, help="오차 축 상한 [m] (여러 run 의 축 크기를 맞출 때)")
    ap.add_argument("--style", choices=("dots", "line"), default="dots")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--pdf", action="store_true", help="<name>.pdf 도 저장")
    a = ap.parse_args(argv)
    d = load_run(a.run)
    out = draw(d, a.out or os.path.join(a.run, "fig_run.png"), a.title, tuple(a.view), a.ymax, a.style, a.pdf)
    print(f"[plot_run] saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
