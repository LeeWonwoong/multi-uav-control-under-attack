"""기체별 노드로 비행한 Isaac / 실기 기록을 비행 하나당 한 장으로 그린다: 3D 경로, 시간별 오차, attack, 기체 간격.

    python3 scripts/plot_swarm_flight.py results/swarm_isaac/<run> [<run> ...] [--out DIR] [--title "..."]

<run>/multi.npz(run_isaac_swarm.py / swarm_core.merge_runs 가 모든 기체의 공통 좌표계로 합친 것)와
<run>/metrics.json 을 읽는다. 위치는 Isaac 참값이 아니라 제어기가 받은 EKF2 추정값이다(실기 기록도 같다).
색은 모든 그림에서 UAV 번호를 따른다(파랑, 주황, 청록, 노랑). 같은 색 점선은 그 기체의 기준, 회색 삼각형 / 사각형은
10 s 마다 그린 virtual leader 의 hull 이다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

UAV_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")      # 범주색 1-4
INK, INK2, GRID, BAND, HULL = "#0b0b0b", "#52514e", "#e4e3df", "#d9d8d3", "#a9a8a2"


def _font():
    import matplotlib
    from matplotlib import font_manager
    for fam in ("Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP", "Noto Sans CJK TC"):   # .ttc 의 JP 글꼴에도 한글이 있다
        if any(fam == f.name for f in font_manager.fontManager.ttflist):
            matplotlib.rcParams["font.family"] = fam
            break
    matplotlib.rcParams["axes.unicode_minus"] = False


def load(run: str) -> dict:
    z = np.load(os.path.join(run, "multi.npz"))
    m = json.load(open(os.path.join(run, "metrics.json"))) if os.path.exists(os.path.join(run, "metrics.json")) else {}
    return {k: z[k] for k in z.files} | {"metrics": m, "name": os.path.basename(os.path.normpath(run))}


def summary(d: dict, settle: float = 10.0) -> dict:
    t, p, r = d["t"], d["p"], d["r"]
    e = np.linalg.norm((p - r)[:, :, :2], axis=2)
    s = t > settle
    on = d["on"] > 0.5 if "on" in d else np.zeros(e.shape, bool)
    atk_any = on.any(axis=1)
    out = {"n": p.shape[1], "eps": float(np.sqrt(np.mean(e[s] ** 2))),
           "per_uav": [float(x) for x in np.sqrt(np.mean(e[s] ** 2, axis=0))],
           "max": float(e[s].max()), "attacked": [int(i + 1) for i in range(p.shape[1]) if on[:, i].any()]}
    if atk_any.any():
        w0 = s & ~atk_any
        out["eps_attack"] = float(np.sqrt(np.mean(e[atk_any] ** 2)))
        out["eps_quiet"] = float(np.sqrt(np.mean(e[w0] ** 2))) if w0.any() else float("nan")
        out["per_uav_attack"] = [float(x) for x in np.sqrt(np.mean(e[atk_any] ** 2, axis=0))]
    if p.shape[1] > 1:
        dmin = np.full(len(t), np.inf)
        for i in range(p.shape[1]):
            for j in range(i + 1, p.shape[1]):
                dmin = np.minimum(dmin, np.linalg.norm((p[:, i] - p[:, j])[:, :2], axis=1))
        out["min_sep"] = float(dmin[s].min())
    return out


def _hull_at(lead, k):
    L = lead[k]
    c = L[:, :2].mean(axis=0)
    o = np.argsort(np.arctan2(L[:, 1] - c[1], L[:, 0] - c[0]))
    return np.vstack([L[o], L[o][:1]])


def _style(a):
    a.set_facecolor("#fcfcfb")
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        a.spines[sp].set_color(GRID)
    a.tick_params(colors=INK2, labelsize=8)


def _top_view(ax, d, settle_idx=0, legend=True, labels=True):
    """N-E 평면도: E 가 오른쪽, N 이 위. leader hull 은 시작 / 중간 / 끝, leader 중심 궤적, 기준은 점선,
    비행 경로는 실선, 시작 o, 끝 s, attack 구간은 점선에 1 s 마다 검은 점."""
    t, p, r = d["t"], d["p"], d["r"]
    N = p.shape[1]
    on = d["on"] > 0.5 if "on" in d else np.zeros((len(t), N), bool)
    lead = d.get("lead")
    if lead is not None and lead.ndim == 3 and lead.shape[1] >= 3:
        c = lead[:, :, :2].mean(axis=1)
        ax.plot(c[:, 1], c[:, 0], color=HULL, lw=1.0, ls=(0, (1, 2)), zorder=1, label="가상 리더 중심의 경로")
        for j, k in enumerate((0, len(t) // 2, len(t) - 1)):
            H = _hull_at(lead, k)
            ax.plot(H[:, 1], H[:, 0], color=HULL, lw=1.0, zorder=1, label="가상 리더 삼각형 (처음·가운데·끝)" if j == 0 else None)
    for i in range(N):
        col = UAV_COLORS[i % len(UAV_COLORS)]
        ax.plot(r[:, i, 1], r[:, i, 0], color=col, lw=1.0, ls=(0, (4, 3)), alpha=0.85, zorder=2)
        ax.plot(p[:, i, 1], p[:, i, 0], color=col, lw=1.6, zorder=3, label=f"UAV {i + 1}" if labels else None)
        ax.plot(p[0, i, 1], p[0, i, 0], "o", ms=6, mfc="#fcfcfb", mec=col, mew=1.6, zorder=4)
        ax.plot(p[-1, i, 1], p[-1, i, 0], "s", ms=6, mfc=col, mec=col, zorder=4)
        if on[:, i].any():
            idx = np.flatnonzero(on[:, i])
            step = max(1, int(1.0 / max(np.median(np.diff(t)), 1e-3)))
            ax.plot(p[idx[::step], i, 1], p[idx[::step], i, 0], ".", color=INK, ms=2.6, zorder=5,
                    label="공격 중 (1 s 마다 점)" if i == min(np.flatnonzero(on.any(axis=0))) else None)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_xlabel("동 E [m]", color=INK2, fontsize=9)
    ax.set_ylabel("북 N [m]", color=INK2, fontsize=9)


def plot(d: dict, path: str, title: str | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    _font()
    t, p, r = d["t"], d["p"], d["r"]
    N = p.shape[1]
    on = d["on"] > 0.5 if "on" in d else np.zeros((len(t), N), bool)
    atk = on.any(axis=1)
    lead = d.get("lead")
    sm = summary(d)
    fig = plt.figure(figsize=(14.0, 7.6), dpi=100, facecolor="#fcfcfb")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.2, 1.0, 1.0], height_ratios=[1.0, 1.0], hspace=0.45, wspace=0.34,
                          left=0.02, right=0.985, top=0.86, bottom=0.17)
    # --- 3D, 실제 축 비율 (높이를 키우지 않는다)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax.set_facecolor("#fcfcfb")
    if lead is not None and lead.ndim == 3 and lead.shape[1] >= 3:
        c = lead[:, :, :].mean(axis=1)
        ax.plot(c[:, 1], c[:, 0], -c[:, 2], color=HULL, lw=1.0, ls=(0, (1, 2)))
        for k in (0, len(t) // 2, len(t) - 1):
            H = _hull_at(lead, k)
            ax.plot(H[:, 1], H[:, 0], -H[:, 2], color=HULL, lw=1.0)
    for i in range(N):
        col = UAV_COLORS[i % len(UAV_COLORS)]
        ax.plot(r[:, i, 1], r[:, i, 0], -r[:, i, 2], color=col, lw=0.9, ls=(0, (4, 3)), alpha=0.85)
        ax.plot(p[:, i, 1], p[:, i, 0], -p[:, i, 2], color=col, lw=1.6)
        ax.plot([p[0, i, 1]], [p[0, i, 0]], [-p[0, i, 2]], "o", ms=6, mfc="#fcfcfb", mec=col, mew=1.6)
        ax.plot([p[-1, i, 1]], [p[-1, i, 0]], [-p[-1, i, 2]], "s", ms=6, color=col)
        if on[:, i].any():
            idx = np.flatnonzero(on[:, i])[:: max(1, int(1.0 / max(np.median(np.diff(t)), 1e-3)))]
            ax.plot(p[idx, i, 1], p[idx, i, 0], -p[idx, i, 2], ".", color=INK, ms=2.6)
    xy = np.concatenate([p[:, :, :2].reshape(-1, 2), r[:, :, :2].reshape(-1, 2)])
    lo, hi = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
    zz = -np.concatenate([p[:, :, 2].ravel(), r[:, :, 2].ravel()])
    z0, z1 = max(0.0, float(np.nanmin(zz)) - 0.5), float(np.nanmax(zz)) + 0.5
    ax.set_xlim(lo[1], hi[1]); ax.set_ylim(lo[0], hi[0]); ax.set_zlim(z0, z1)
    ax.set_box_aspect((hi[1] - lo[1], hi[0] - lo[0], max(z1 - z0, 0.25 * max(hi - lo))))
    ax.set_xlabel("동 E [m]", color=INK2, labelpad=4); ax.set_ylabel("북 N [m]", color=INK2, labelpad=4)
    ax.set_zlabel("높이 [m]", color=INK2, labelpad=-2)
    ax.tick_params(colors=INK2, labelsize=7)
    for a3 in (ax.xaxis, ax.yaxis, ax.zaxis):
        a3.pane.set_facecolor("#fcfcfb"); a3.pane.set_edgecolor(GRID); a3._axinfo["grid"]["color"] = GRID
    ax.view_init(elev=24, azim=-58)
    ax.set_title("3D (축 비율 실제 그대로)", fontsize=10, color=INK, pad=2)
    # --- 평면도
    a0 = fig.add_subplot(gs[:, 1])
    _style(a0)
    _top_view(a0, d)
    a0.set_aspect("equal", adjustable="datalim")
    a0.set_title("위에서 본 경로", fontsize=10, color=INK)
    hs, ls_ = a0.get_legend_handles_labels()
    hs += [Line2D([], [], color=INK2, lw=1.0, ls=(0, (4, 3))), Line2D([], [], color=INK2, marker="o", ls="", mfc="#fcfcfb"),
           Line2D([], [], color=INK2, marker="s", ls="")]
    ls_ += ["점선: 그 기체의 기준", "시작", "끝"]
    a0.legend(hs, ls_, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7.5, frameon=False)
    # --- 오차와 간격 / attack
    e = np.linalg.norm((p - r)[:, :, :2], axis=2)
    a1 = fig.add_subplot(gs[0, 2]); a2 = fig.add_subplot(gs[1, 2], sharex=a1)
    for a in (a1, a2):
        _style(a); a.grid(True, color=GRID, lw=0.6)
        if atk.any():
            idx = np.flatnonzero(atk)
            a.axvspan(t[idx[0]], t[idx[-1]], color=BAND, alpha=0.5, lw=0)
    for i in range(N):
        a1.plot(t, e[:, i] * 100, color=UAV_COLORS[i % 4], lw=1.2, label=f"UAV {i + 1}")
    s8 = t > 8.0
    if s8.any():
        top = float(np.nanmax(e[s8])) * 100 * 1.3
        a1.set_ylim(0, max(top, 10.0))
    a1.set_title("수평 오차 |EKF 위치 − 기준| [cm]", fontsize=10, color=INK)
    a1.legend(loc="upper right", fontsize=8, frameon=False, ncol=N)
    if atk.any():
        idx = np.flatnonzero(atk)
        a1.text(0.5 * (t[idx[0]] + t[idx[-1]]), a1.get_ylim()[1] * 0.03, "공격 (지상 a 키)", fontsize=8, color=INK2,
                ha="center", va="bottom")
    if N > 1:
        dmin = np.full(len(t), np.inf)
        for i in range(N):
            for j in range(i + 1, N):
                dmin = np.minimum(dmin, np.linalg.norm((p[:, i] - p[:, j])[:, :2], axis=1))
        a2.plot(t, dmin, color=INK, lw=1.2)
        a2.set_title("가장 가까운 두 기체 사이 [m]", fontsize=10, color=INK)
        if s8.any():
            a2.set_ylim(max(0.0, float(dmin[s8].min()) - 0.6), float(dmin[s8].max()) + 0.6)
    else:
        w = d.get("w")
        if w is not None:
            a2.plot(t, np.linalg.norm(w[:, 0, :2], axis=1), color=INK, lw=1.0)
        a2.set_title("공격 크기 |w| [m/s²]", fontsize=10, color=INK)
    a2.set_xlabel("임무 시간 [s]", color=INK2, fontsize=9)
    head = title or d["name"]
    sub = f"ε (임무 10 s 뒤 수평 RMS) {sm['eps'] * 100:.1f} cm, 기체별 " + " / ".join(f"{x * 100:.1f}" for x in sm["per_uav"]) + " cm"
    if "eps_attack" in sm:
        sub += f"  ·  공격 중 {sm['eps_attack'] * 100:.1f} / 밖 {sm['eps_quiet'] * 100:.1f} cm (공격받은 기체 {', '.join(map(str, sm['attacked']))})"
    if "min_sep" in sm:
        sub += f"  ·  최소 간격 {sm['min_sep']:.2f} m"
    fig.text(0.015, 0.955, head, fontsize=14, color=INK, weight="bold")
    fig.text(0.015, 0.918, sub, fontsize=9.5, color=INK2)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return sm


def plot_grid(ds: list, labels: list, path: str, title: str):
    """같은 궤적 / attack 의 평면도를 제어기 조합마다 하나씩 나란히 그린다. 척도는 모두 같다."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font()
    n = len(ds)
    fig, axs = plt.subplots(1, n, figsize=(3.9 * n, 5.0), dpi=100, facecolor="#fcfcfb")
    axs = np.atleast_1d(axs)
    xy = np.concatenate([np.concatenate([d["p"][:, :, :2].reshape(-1, 2), d["r"][:, :, :2].reshape(-1, 2)]) for d in ds])
    if all("lead" in d for d in ds):
        xy = np.concatenate([xy] + [d["lead"][:, :, :2].reshape(-1, 2) for d in ds])
    lo, hi = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
    for ax, d, lab in zip(axs, ds, labels):
        _style(ax)
        _top_view(ax, d, legend=False, labels=True)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(lo[1], hi[1]); ax.set_ylim(lo[0], hi[0])            # 모든 칸에 같은 척도
        sm = summary(d)
        extra = f"\n공격 중 {sm['eps_attack'] * 100:.1f} / 밖 {sm['eps_quiet'] * 100:.1f} cm" if "eps_attack" in sm else ""
        ax.set_title(f"{lab}\nε {sm['eps'] * 100:.1f} cm{extra}", fontsize=10, color=INK)
    axs[0].legend(loc="upper left", fontsize=7, frameon=False)
    fig.text(0.01, 0.97, title, fontsize=13, color=INK, weight="bold", va="top")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.78, bottom=0.12, wspace=0.12)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default=None, help="PNG 를 쓸 폴더 (기본: 각 run 폴더의 flight3d.png)")
    ap.add_argument("--title", action="append", default=[], help="run 마다 하나씩, 순서대로")
    a = ap.parse_args(argv)
    for k, run in enumerate(a.runs):
        d = load(run)
        out = (os.path.join(a.out, f"{d['name']}.png") if a.out else os.path.join(run, "flight3d.png"))
        if a.out:
            os.makedirs(a.out, exist_ok=True)
        sm = plot(d, out, a.title[k] if k < len(a.title) else None)
        print(f"{out}: eps {sm['eps'] * 100:.1f} cm", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())


def plot_grid3d(ds: list, labels: list, path: str, title: str, rows: list | None = None):
    """같은 궤적 / attack 의 3D 그림을 제어기 조합마다 하나씩 나란히 그린다. 상자는 모두 같다(수평 비율은 실제 그대로,
    높이는 폭의 1/3 이상으로 보여 평평한 경로가 평평하게 읽힌다)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font()
    n = len(ds)
    nr, nc = (2, 2) if n == 4 else (1, n)
    fig = plt.figure(figsize=(6.4 * nc, 5.0 * nr + 0.9), dpi=100, facecolor="#fcfcfb")
    allp = np.concatenate([np.concatenate([d["p"].reshape(-1, 3), d["r"].reshape(-1, 3)]) for d in ds])
    lo, hi = allp.min(axis=0) - 0.4, allp.max(axis=0) + 0.4
    zlo, zhi = max(0.0, -hi[2]), -lo[2]
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    for k, (d, lab) in enumerate(zip(ds, labels)):
        ax = fig.add_subplot(nr, nc, k + 1, projection="3d")
        ax.set_facecolor("#fcfcfb")
        t, p, r = d["t"], d["p"], d["r"]
        N = p.shape[1]
        on = d["on"] > 0.5 if "on" in d else np.zeros((len(t), N), bool)
        lead = d.get("lead")
        if lead is not None and lead.ndim == 3 and lead.shape[1] >= 3:
            c = lead.mean(axis=1)
            ax.plot(c[:, 1], c[:, 0], -c[:, 2], color=HULL, lw=0.9, ls=(0, (1, 2)))
            for kk in (0, len(t) - 1):
                H = _hull_at(lead, kk)
                ax.plot(H[:, 1], H[:, 0], -H[:, 2], color=HULL, lw=0.9)
        step = max(1, int(1.0 / max(np.median(np.diff(t)), 1e-3)))
        for i in range(N):
            col = UAV_COLORS[i % len(UAV_COLORS)]
            ax.plot(r[:, i, 1], r[:, i, 0], -r[:, i, 2], color=col, lw=0.8, ls=(0, (4, 3)), alpha=0.8)
            ax.plot(p[:, i, 1], p[:, i, 0], -p[:, i, 2], color=col, lw=1.5)
            ax.plot([p[0, i, 1]], [p[0, i, 0]], [-p[0, i, 2]], "o", ms=5, mfc="#fcfcfb", mec=col, mew=1.4)
            ax.plot([p[-1, i, 1]], [p[-1, i, 0]], [-p[-1, i, 2]], "s", ms=5, color=col)
            if on[:, i].any():
                idx = np.flatnonzero(on[:, i])[::step]
                ax.plot(p[idx, i, 1], p[idx, i, 0], -p[idx, i, 2], ".", color=INK, ms=2.4)
        ax.set_xlim(lo[1], hi[1]); ax.set_ylim(lo[0], hi[0]); ax.set_zlim(zlo, zhi)
        ax.set_box_aspect((hi[1] - lo[1], hi[0] - lo[0], max(zhi - zlo, span / 3.0)))
        ax.view_init(elev=26, azim=-58)
        ax.tick_params(colors=INK2, labelsize=7, pad=0)
        ax.set_xlabel("E [m]", color=INK2, fontsize=8, labelpad=-2); ax.set_ylabel("N [m]", color=INK2, fontsize=8, labelpad=-2)
        ax.set_zlabel("높이 [m]", color=INK2, fontsize=8, labelpad=-4)
        for a3 in (ax.xaxis, ax.yaxis, ax.zaxis):
            a3.pane.set_facecolor("#fcfcfb"); a3.pane.set_edgecolor(GRID); a3._axinfo["grid"]["color"] = GRID
        sm = summary(d)
        extra = f"\n공격 중 {sm['eps_attack'] * 100:.1f} / 밖 {sm['eps_quiet'] * 100:.1f} cm" if "eps_attack" in sm else ""
        ax.set_title(f"{lab}\nε {sm['eps'] * 100:.1f} cm{extra}", fontsize=10, color=INK, pad=0)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=UAV_COLORS[i], lw=1.5) for i in range(ds[0]["p"].shape[1])]
    ls = [f"UAV {i + 1}" for i in range(ds[0]["p"].shape[1])]
    hs += [Line2D([], [], color=INK2, lw=0.8, ls=(0, (4, 3))), Line2D([], [], color=HULL, lw=0.9),
           Line2D([], [], color=INK, marker=".", ls=""), Line2D([], [], color=INK2, marker="o", ls="", mfc="#fcfcfb"),
           Line2D([], [], color=INK2, marker="s", ls="")]
    ls += ["점선: 기준", "회색: 가상 리더(처음·끝 삼각형, 중심 경로)", "공격 중 (1 s 마다 점)", "시작", "끝"]
    fig.legend(hs, ls, loc="lower center", ncol=(len(ls) + 1) // 2 if nr > 1 else len(ls), fontsize=9, frameon=False)
    fig.text(0.01, 0.985, title, fontsize=14, color=INK, weight="bold", va="top")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.9 if nr > 1 else 0.8, bottom=0.07 if nr > 1 else 0.1, wspace=0.0, hspace=0.12)
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
