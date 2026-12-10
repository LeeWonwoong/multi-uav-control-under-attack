#!/usr/bin/env python3
"""run 하나의 3D 궤적 + 위치 오차 그림(numpy run.csv 또는 노드 flight.csv 를 common.logging.read_log 로 읽는다).

    python3 scripts/plot_track.py results/numpy/<run> [--title "원 (R 5 m)"] [--out fig.png]
    python3 scripts/plot_track.py --compare results/numpy/<runA> results/numpy/<runB> --labels "FF 켬" "FF 끔" --out cmp.png

왼쪽: 3D 경로(East, North, Up = -D), 기준은 점선. 오른쪽: NED 축별 e = p - p_r 와 |e|. RMS / 최대는
t >= sim.settle_s 구간(metrics.json 과 같은 구간)에서 재고, attack 이 있었으면 attack 구간에 음영을 넣는다.
matplotlib 이 없으면 그리지 않고 끝낸다(plot_run.py 와 같다).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from common.logging import read_log  # noqa: E402

# 색: 범주색 1-3 은 어느 두 색도 구분되는 조합, 글자와 기준선은 중립색
SURF, INK, INK2, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#ecebe7"
AXC = {"N": "#2a78d6", "E": "#eb6834", "D": "#1baf7a"}
TRACK = INK
CMP = ("#2a78d6", "#eb6834")


def _style(plt):
    plt.rcParams.update({
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelcolor": INK2,
        "axes.edgecolor": GRID, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
    })


def load_run(d):
    L = read_log(os.path.join(d, "run.csv") if os.path.isdir(d) else d)
    d = d if os.path.isdir(d) else os.path.dirname(d)
    m = json.load(open(os.path.join(d, "metrics.json"))) if os.path.exists(os.path.join(d, "metrics.json")) else {}
    cfg = {}
    try:
        import yaml
        cfg = yaml.safe_load(open(os.path.join(d, "config_resolved.yaml"))) or {}
    except Exception:
        pass
    t = np.asarray(L["t"], float)
    p = np.c_[L["x"], L["y"], L["z"]].astype(float)
    r = np.c_[L["ref_x"], L["ref_y"], L["ref_z"]].astype(float)
    w = np.c_[L["atk_x"], L["atk_y"], L["atk_z"]].astype(float) if "atk_x" in L else np.zeros_like(p)
    settle = float(m.get("settle_s", (cfg.get("sim") or {}).get("settle_s", 0.0)))
    return {"dir": d, "t": t, "p": p, "r": r, "w": w, "m": m, "cfg": cfg, "settle": settle}


CNAME = {"lqr": "LQR", "lqi": "LQI", "hinf": "H∞", "baseline_pd": "PD"}


def run_sub(R):
    """부제목을 고정 문구 대신 run 자체(metrics.json, 없으면 config_resolved.yaml)에서 만든다."""
    m, cfg = R["m"], R["cfg"]
    c = m.get("controller") or cfg.get("controller")
    if not c:
        return ""
    hz = m.get("pos_hz") or (cfg.get("position") or {}).get("rate_hz")
    att = (m.get("att_controller") or cfg.get("att_controller")        # 기본값은 controllers.base.attitude_controller_name 과 같다
           or ("baseline_pd" if c == "baseline_pd" else "lqr"))
    wiring = m.get("wiring") or cfg.get("wiring")
    if wiring in ("px4", "A", "att"):                  # 이 배선에서는 PX4 가 attitude 를 맡는다
        att = "px4"
    numpy_run = (m.get("mode") or cfg.get("mode") or "numpy") == "numpy" and "sensor_noise" in m
    att_s = ("PX4 자세 PID(numpy 흉내)" if numpy_run else "PX4 자세 PID") if att == "px4" else f"자세 {CNAME.get(att, att)}"
    pos_s = (("PX4 위치 제어(numpy 흉내)" if numpy_run else "PX4 위치 제어")       # wiring px4: position 도 PX4 가 맡는다
             if wiring == "px4" else f"{CNAME.get(c, c)} 위치 {hz} Hz")
    head = f"{pos_s} + {att_s}"
    if not m.get("sensor_noise"):                      # 노드 기록에는 numpy sensor-noise profile 이 없다
        return head
    name, _, scale = str(m["sensor_noise"]).rpartition("x")
    noise = {"off": "참값(센서 잡음 없음)", "vehicle-yaml": "추정 상태(기본 센서 잡음)"}.get(
        name, f"추정 상태(센서 잡음 {name}{'' if scale == '1' else ' ×' + scale})")
    return f"{head} · {noise}"


def stats(R):
    e = R["p"] - R["r"]
    n = np.linalg.norm(e, axis=1)
    k = R["t"] >= R["settle"]
    i = int(np.argmax(np.where(k, n, -1.0)))
    return e, n, float(np.sqrt(np.mean(n[k] ** 2))), float(n[i]), i


def attack_window(R):
    on = np.linalg.norm(R["w"], axis=1) > 0
    return (float(R["t"][on][0]), float(R["t"][on][-1])) if on.any() else None


def draw_3d(ax, R):
    E, N, U = R["p"][:, 1], R["p"][:, 0], -R["p"][:, 2]
    Er, Nr, Ur = R["r"][:, 1], R["r"][:, 0], -R["r"][:, 2]
    ax.plot(Er, Nr, Ur, color=INK2, lw=1.0, ls=(0, (4, 3)), label="기준 $p_r$")
    ax.plot(E, N, U, color=TRACK, lw=1.3, label="실제 $p$")
    ax.scatter([E[0]], [N[0]], [U[0]], s=28, color=INK, depthshade=False, zorder=5)
    ax.text(E[0], N[0], U[0], "  시작", color=INK, fontsize=9)
    allx = np.r_[E, Er]; ally = np.r_[N, Nr]; allz = np.r_[U, Ur]
    c = np.array([(allx.max() + allx.min()) / 2, (ally.max() + ally.min()) / 2, (allz.max() + allz.min()) / 2])
    h = max(np.ptp(allx), np.ptp(ally), 0.1) / 2 * 1.12            # 수평 두 축은 같은 척도, 폭은 최소 10 cm
    hz = max(np.ptp(allz) / 2 * 1.3, h * 0.35)                      # 평평한 경로도 높이 축이 보이게 한다
    ax.set_xlim(c[0] - h, c[0] + h); ax.set_ylim(c[1] - h, c[1] + h); ax.set_zlim(c[2] - hz, c[2] + hz)
    ax.set_box_aspect((1, 1, hz / h))
    ax.set_xlabel("동 E [m]", labelpad=6); ax.set_ylabel("북 N [m]", labelpad=6); ax.set_zlabel("고도 [m]", labelpad=2)
    ax.view_init(elev=28, azim=-58)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor(SURF); a.pane.set_edgecolor(GRID)
        a._axinfo["grid"]["color"] = GRID
    ax.tick_params(labelsize=8, pad=1)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title("3D 궤적", loc="left", pad=2)


def shade(ax, R):
    if R["settle"] > 0:
        ax.axvspan(R["t"][0], R["settle"], color=BAND, lw=0, zorder=0)
    aw = attack_window(R)
    if aw:
        ax.axvspan(aw[0], aw[1], color="#f6e3d9", lw=0, zorder=0)


def draw_err(ax1, ax2, R):
    e, n, rms, mx, i = stats(R)
    t = R["t"]
    for j, (k, lab) in enumerate((("N", "북 N"), ("E", "동 E"), ("D", "아래 D"))):
        ax1.plot(t, e[:, j], color=AXC[k], lw=1.2, label=lab)
    shade(ax1, R); shade(ax2, R)
    ax1.axhline(0, color=INK2, lw=0.8)
    ax1.set_ylabel("$e = p - p_r$ [m]")
    ax1.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=9)
    ax1.set_title("축별 위치 오차 (NED)", loc="left")
    ax2.plot(t, n, color=INK, lw=1.2, label="$|e|$")
    ax2.axhline(rms, color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"RMS {rms:.4f} m (t ≥ {R['settle']:.0f} s)")
    span = float(t[-1] - t[0])
    ax2.plot([t[i]], [mx], "o", ms=5, color=INK)
    right = (t[i] - t[0]) > 0.8 * span                               # 오른쪽 끝 근처면 라벨을 왼쪽에 둔다
    ax2.annotate(f"최대 {mx:.3f} m", (t[i], mx), xytext=(-6 if right else 6, 4), textcoords="offset points",
                 fontsize=9, color=INK, va="bottom", ha="right" if right else "left")
    ax2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=9)
    ax2.set_ylabel("$|e|$ [m]"); ax2.set_xlabel("t [s]")
    ax2.set_ylim(0, max(float(n.max()), mx) * 1.22 + 1e-4)
    ax2.set_title("오차 크기", loc="left")
    notes = []
    if R["settle"] > 0:
        notes.append(f"회색: 처음 {R['settle']:.0f} s (RMS·최대에서 뺌)")
    aw = attack_window(R)
    if aw:
        wmax = float(np.max(np.linalg.norm(R["w"], axis=1)))
        notes.append(f"주황 띠: 공격 {wmax:.1f} m/s² ({aw[0]:.0f}–{aw[1]:.0f} s)")
    for a in (ax1, ax2):
        a.grid(True, axis="y"); a.spines[["top", "right"]].set_visible(False)
        a.margins(x=0)
    return rms, mx, notes


def figure_run(plt, R, title, sub):
    fig = plt.figure(figsize=(12.5, 6.0), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.035, 1, 0.885))          # 위에 제목 2 줄, 아래에 메모 한 줄
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.07, 1.25])     # 가운데 빈 열은 3D z 라벨이 겹치지 않게 둔다
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    ax1 = fig.add_subplot(gs[0, 2]); ax2 = fig.add_subplot(gs[1, 2], sharex=ax1)
    draw_3d(ax3, R)
    rms, mx, notes = draw_err(ax1, ax2, R)
    fig.text(0.01, 0.985, f"{title}   RMS {rms:.4f} m · 최대 {mx:.3f} m", ha="left", va="top", fontsize=13,
             fontweight="bold")
    fig.text(0.01, 0.94, sub, ha="left", va="top", fontsize=9.5, color=INK2)
    if notes:
        fig.text(0.99, 0.008, "  ·  ".join(notes), ha="right", va="bottom", fontsize=8.5, color=INK2)
    return fig


def figure_compare(plt, runs, labels, title, sub):
    fig, ax = plt.subplots(figsize=(10, 4.0), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.84))
    for R, lab, col in zip(runs, labels, CMP):
        _, n, rms, mx, _ = stats(R)
        ax.plot(R["t"], n, color=col, lw=1.3, label=f"{lab}   RMS {rms:.4f} m")
    shade(ax, runs[0])
    ax.set_xlabel("t [s]"); ax.set_ylabel("$|e|$ [m]")
    ax.grid(True, axis="y"); ax.spines[["top", "right"]].set_visible(False); ax.margins(x=0)
    ax.set_ylim(0, None)
    ax.legend(loc="center right", fontsize=9.5)
    fig.text(0.01, 0.98, title, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.01, 0.905, sub, ha="left", va="top", fontsize=9.5, color=INK2)
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?")
    ap.add_argument("--title", default="")
    ap.add_argument("--sub", help="부제목 (기본: run 의 metrics.json / config_resolved.yaml 로 만든다)")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--labels", nargs=2, default=("A", "B"))
    ap.add_argument("--dpi", type=int, default=150)
    a = ap.parse_args(argv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[plot_track] matplotlib not available, skipping plots")
        return 0
    _style(plt)
    if a.compare:
        runs = [load_run(d) for d in a.compare]
        subs = [run_sub(R) for R in runs]
        sub = a.sub if a.sub is not None else (subs[0] if subs[0] == subs[1] else
                                               "   /   ".join(f"{lab}: {x}" for lab, x in zip(a.labels, subs)))
        fig = figure_compare(plt, runs, a.labels, a.title or "오차 크기 비교", sub)
        out = a.out or os.path.join(runs[1]["dir"], "compare.png")
    else:
        if not a.run:
            ap.error("run directory (or --compare A B) required")
        R = load_run(a.run)
        fig = figure_run(plt, R, a.title or os.path.basename(R["dir"].rstrip("/")),
                         a.sub if a.sub is not None else run_sub(R))
        out = a.out or os.path.join(R["dir"], "track.png")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=a.dpi)
    print(f"[plot_track] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
