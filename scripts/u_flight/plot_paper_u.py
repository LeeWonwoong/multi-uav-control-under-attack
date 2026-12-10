#!/usr/bin/env python3
"""U 경로 SITL run 을 scripts/field/plot_paper.py 의 논문 꼴 (MATLAB 꼴) 로 그린다.

묶음의 position 제어기 (PX4 PID, LQI, game MPC, SMC + DOB) 마다 그림 하나: 왼쪽은 3D 패널 (UAV 는 색, virtual leader 는
연한 회색 점선, attack 구간은 바닥의 연한 빨간 사각형), 오른쪽은 오차 패널 셋 (attack 구간 음영). 오차 축은 제어기 사이에
같은 크기를 쓴다. 모두 모은 한 장도 만든다.

    python3 scripts/u_flight/plot_paper_u.py --bundle B --match _n075 --pdf
        -> results/u_flight/fig_paper_B_{px4,lqi,mpc,smc}_n075.png (+ .pdf), fig_paper_B_all_n075.png
    python3 scripts/u_flight/plot_paper_u.py --bundle B --match _n075 --one mpc --split --pdf
        -> results/u_flight/fig_paper_B_one_mpc_n075.png (+ _3d, _err)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
import plot_paper  # noqa: E402
from plot_compare import BASE, ORDER, find  # noqa: E402
from plot_run import ATT_NAME, POS_NAME, save_fig  # noqa: E402


# 오차 패널에 겹치는 제어기마다 색 (MATLAB 기본 색 가운데 UAV 색과 겹치지 않는 것) 과 선 모양을 달리해
# 흑백 인쇄에서도 구분되게 한다
CTRL_STYLE = {"px4": {"color": "#4d4d4d", "ls": (1, 1.6), "lw": 1.3},          # dotted
              "lqi": {"color": "#77ac30", "ls": (5, 2), "lw": 1.3},            # dashed
              "mpc": {"color": "#7e2f8e", "ls": "-", "lw": 1.5},               # solid
              "smc": {"color": "#a2142f", "ls": (6, 1.8, 1.4, 1.8), "lw": 1.3}}  # dash-dot


def ensure_mat(run: str) -> dict:
    """run 의 analysis.json metrics. matlab_data.mat 이 없으면 run 의 제어기 이름으로 MATLAB export 를 만든다."""
    m = json.load(open(os.path.join(run, "analysis.json"), encoding="utf-8"))["metrics"]
    if not os.path.isfile(os.path.join(run, "matlab_data.mat")):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "field", "export_matlab.py"), run, "--flight", "VU",
                        "--sitl", "-pos", str(m.get("controller")), "-att", str(m.get("att"))], check=True, capture_output=True)
    return m


def title_of(m: dict) -> str:
    pos, att = POS_NAME.get(m.get("controller"), str(m.get("controller"))), ATT_NAME.get(m.get("att"), str(m.get("att")))
    atk = f"{m.get('attack_kind')} attack on " + ("all UAVs" if m.get("attack_uavs") == "all" else f"UAV {m.get('attack_uavs')}") \
        if m.get("attack_key") else "no attack"
    ld = m.get("link_delay") or {}
    return f"Position: {pos}  |  attitude: {att}" + (" (link delay)" if ld.get("ms") else "") + f"  |  {atk}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", choices=("A", "B", "C"), default="B")
    ap.add_argument("--match", default="_n075", help="이름에 이 글자가 든 run 폴더만")
    ap.add_argument("--attack-3d", choices=("floor", "box", "none"), default=None, help="3D 패널의 attack 구간 표시. 기본 floor, --one 이면 box")
    ap.add_argument("--view", type=float, nargs=2, default=(28.0, -56.0), metavar=("ELEV", "AZIM"))
    ap.add_argument("--zscale", type=float, default=1.5)
    ap.add_argument("--frames", type=int, default=7, help="그릴 leader 삼각형 수 (0 = 없음)")
    ap.add_argument("--no-leaders", action="store_true")
    ap.add_argument("--no-uav-links", action="store_true", help="세 UAV 를 잇는 진한 점선 삼각형을 그리지 않는다")
    ap.add_argument("--ymax", type=float, default=None, help="오차 축 상한 [m]. 기본은 묶음 전체에 한 크기")
    ap.add_argument("--one", choices=ORDER, default=None,
                    help="그림 한 장: 3D 패널은 이 제어기의 run, 제목 없음, 오차 패널에는 묶음의 "
                         "모든 제어기를 선 모양을 달리해 겹친다. 이때 --attack-3d 기본은 box")
    ap.add_argument("--split", action="store_true",
                    help="--one 과 함께: 3D 패널과 오차 패널을 두 파일 (<name>_3d, <name>_err) 로도 저장한다. "
                         "오차 패널 범례는 맨 위 패널 안의 상자 (MATLAB 꼴)")
    ap.add_argument("--attack-label", choices=("arrow", "legend"), default=None,
                    help="오차 패널의 attack 음영 이름 표시: arrow = 글자가 붙은 양방향 화살표 "
                         "(--one 의 기본), legend = 범례 항목")
    ap.add_argument("--tag", default="", help="파일 이름에 붙일 글자")
    ap.add_argument("--pdf", action="store_true")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_paper.matlab_look(plt)
    runs = [(c, find(f"{a.bundle}-P{k}", a.match)) for k, c in enumerate(ORDER)]
    runs = [(c, r) for c, r in runs if r]
    if not runs:
        print("no runs found")
        return 1
    D = [(c, r, ensure_mat(r)) for c, r in runs]
    D = [(c, r, m, plot_paper.load_data(r, "VU")) for c, r, m in D]
    ymax = a.ymax or 1.12 * max(float(np.linalg.norm(d["P"] - d["S"], axis=2).max()) for *_, d in D)
    a.attack_3d = a.attack_3d or ("box" if a.one else "floor")
    kw = dict(frames=a.frames, no_leaders=a.no_leaders, view=tuple(a.view), zscale=a.zscale, attack_3d=a.attack_3d, ymax=ymax,
              uav_links=not a.no_uav_links)
    if a.one:
        main_d = next((d for c, _, _, d in D if c == a.one), None)
        if main_d is None:
            print(f"no run of {a.one} in bundle {a.bundle}")
            return 1
        over = [{"label": POS_NAME[c], "t": d["t"], "e": np.linalg.norm(d["P"] - d["S"], axis=2), **CTRL_STYLE[c]} for c, _, _, d in D]
        lab = a.attack_label or "arrow"
        name = os.path.join(BASE, f"fig_paper_{a.bundle}_one_{a.one}{a.match}{a.tag}")
        fig = plt.figure(figsize=(11.5, 5.0))
        plot_paper.draw(fig, fig.add_gridspec(1, 1)[0], main_d, title=None, err_overlay=over, attack_bold=True, attack_label=lab, **kw)
        out = save_fig(fig, name + ".png", a.pdf)
        plt.close(fig)
        print(f"[plot_paper_u] saved {out}  (3D: {a.one}; error panels: {', '.join(c for c, *_ in D)}; error axes 0 .. {ymax:.2f} m)")
        if a.split:                                         # 같은 그림의 두 부분을 각각 파일로
            fig = plt.figure(figsize=(7.6, 5.4))
            ax3 = plot_paper.draw(fig, fig.add_gridspec(1, 1, left=0.0, right=0.84, bottom=0.03, top=1.0)[0], main_d, title=None,
                                  no_err=True, attack_bold=True, attack_label=lab, **kw)
            print(f"[plot_paper_u] saved {save_fig(fig, name + '_3d.png', a.pdf, extra=[ax3.zaxis.label])}")
            plt.close(fig)
            fig = plt.figure(figsize=(6.9, 5.6))
            gs = fig.add_gridspec(3, 1, hspace=0.12, left=0.10, right=0.975, bottom=0.085, top=0.985)
            plot_paper.error_panels(fig, [gs[k, 0] for k in range(3)], main_d, ymax, over, legend="inside", attack_label=lab)
            print(f"[plot_paper_u] saved {save_fig(fig, name + '_err.png', a.pdf)}")
            plt.close(fig)
        return 0
    for c, r, m, d in D:
        fig = plt.figure(figsize=(11.5, 5.0))
        plot_paper.draw(fig, fig.add_gridspec(1, 1)[0], d, title=title_of(m), **kw)
        out = save_fig(fig, os.path.join(BASE, f"fig_paper_{a.bundle}_{c}{a.match}{a.tag}.png"), a.pdf)
        plt.close(fig)
        print(f"[plot_paper_u] saved {out}  <- {os.path.basename(r)}")
    cols = 2 if len(D) > 1 else 1
    rows = int(np.ceil(len(D) / cols))
    fig = plt.figure(figsize=(11.5 * cols, 5.2 * rows))
    gs = fig.add_gridspec(rows, cols, wspace=0.10, hspace=0.16)
    for j, (c, r, m, d) in enumerate(D):
        plot_paper.draw(fig, gs[j // cols, j % cols], d, title=title_of(m), **kw)
    out = save_fig(fig, os.path.join(BASE, f"fig_paper_{a.bundle}_all{a.match}{a.tag}.png"), a.pdf)
    plt.close(fig)
    print(f"[plot_paper_u] saved {out}  (error axes 0 .. {ymax:.2f} m in every panel)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
