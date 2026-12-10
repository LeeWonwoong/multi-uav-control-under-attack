#!/usr/bin/env python3
"""착륙 직후 지상 도구의 기록만으로 지상 노트북에서 비행 그림을 그린다.

    python3 scripts/field/plot_ground.py results/field/<run>/ground --flight M1           # 실기
    python3 scripts/field/plot_ground.py <OUT>/ground --flight M1 --sitl                  # rehearsal
    python3 scripts/field/plot_ground.py DIR --profile config/profiles/field_swarm3.yaml [--set ...]

DIR/ground_states.csv 를 읽는다: 지상 도구가 ROS_DOMAIN_ID 20 에서 받은 모든 /swarm/uav<n>/state 메시지 (기체당 50 Hz,
공통 frame 의 EKF 위치, 임무 시각, phase). Jetson 에서 복사할 것이 없다. virtual leader 와 기체마다 자리 (W L)는
노드와 같은 코드 (SwarmBoard)로 profile 에서 다시 계산한다.
DIR/ground3d.png 를 쓴다: 3D 경로, 위에서 본 그림, 옆에서 본 그림 (leader 가 가장 넓게 퍼진 수평축 방향), 기체마다
자리까지 거리. Jetson 의 전체 기록 (공격, 명령, rate)은 scripts/field/fetch.sh 로 가져온다.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))   # live3d.attack_spans


def load_states(path: str) -> dict:
    """기체마다 파일 안 마지막 비행의 추적 줄. 지상 도구 한 번에 GO 가 여러 번 있을 수 있어서, 임무 시계가 1 s 넘게
    뒤로 가면 새 비행으로 본다. out['centre'] = 노드가 알린 경로 중심 (메시지 필드 cn, ce) 또는 None,
    out['heading'] = 노드가 알린 경로 heading (필드 hd) 또는 None."""
    a = np.genfromtxt(path, delimiter=",", names=True)
    a = np.atleast_1d(a)
    out = {}
    centre = None
    heading = None
    for k in sorted(set(int(u) for u in a["uav"])):
        r = a[(a["uav"] == k) & (a["started"] > 0.5) & (a["mission_t"] >= 0.0)]
        if not len(r):
            continue
        back = np.nonzero(np.diff(r["mission_t"]) < -1.0)[0]
        if len(back):
            r = r[back[-1] + 1:]
        if "cn" in r.dtype.names:
            ok = np.isfinite(r["cn"]) & np.isfinite(r["ce"])
            if ok.any():
                centre = (float(r["cn"][ok][-1]), float(r["ce"][ok][-1]))
        if "hd" in r.dtype.names:
            okh = np.isfinite(r["hd"])
            if okh.any():
                heading = float(r["hd"][okh][-1])
        r = r[np.argsort(r["mission_t"])]
        _, keep = np.unique(r["mission_t"], return_index=True)
        r = r[keep]
        out[k] = {"t": r["mission_t"], "p": np.c_[r["px"], r["py"], r["pz"]], "phase": r["phase"],
                  "atk": (r["atk"] > 0.5) if "atk" in r.dtype.names else np.zeros(len(r), bool)}
    out["centre"] = centre
    out["heading"] = heading
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="지상 도구의 --out 폴더 (ground_states.csv 가 있다)")
    ap.add_argument("--flight", default=None, help="config/field_flights.yaml 의 비행 이름 (profile 을 고른다)")
    ap.add_argument("--sitl", action="store_true", help="--flight 와 같이 쓴다: rehearsal profile")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("-pos", "--pos", "-c", "--ctrl", dest="ctrl", default=None)   # position 제어기
    ap.add_argument("-att", "--att", dest="att", default=None)                   # attitude 제어기
    ap.add_argument("-a", "--atk", default=None)
    ap.add_argument("-r", "--radius", type=float, default=None)
    ap.add_argument("-s", "--side", type=float, default=None)
    ap.add_argument("-l", "--laps", type=float, default=None)
    a = ap.parse_args(argv)

    from common.params import load_profile
    from plot_swarm_flight import UAV_COLORS, _font
    from ros2_pegasus_isaac.swarm_core import SwarmBoard
    if a.profile is None:
        if a.flight is None:
            ap.error("give --flight NAME (or --profile)")
        sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))
        from node_cmd import flight_sets, resolve
        f = resolve(a.flight.upper(), a.ctrl, a.atk, a.radius, a.side, a.laps)
        u = int(f["uavs"])
        a.profile = os.path.join(ROOT, "config", "profiles", f"sitl_swarm{u}_local45.yaml" if a.sitl else f"field_swarm{u}.yaml")
        a.set = flight_sets(f, a.sitl) + list(a.set)
    cfg = load_profile(a.profile, a.set)
    S = load_states(os.path.join(a.dir, "ground_states.csv"))
    centre = S.pop("centre", None)
    heading = S.pop("heading", None)
    if not S:
        print(f"[plot_ground] no tracking rows in {a.dir}/ground_states.csv (did the vehicles start, GO?)", file=sys.stderr)
        return 2
    board = SwarmBoard(cfg, 0)
    if centre is not None:                                             # 노드가 쓴 hover 중심 (GO)
        board.set_centre(centre, heading)
    W = board.cref.W
    tall = np.unique(np.concatenate([d["t"] for d in S.values()]))
    LP = np.array([board.leaders(t)[0] for t in tall])                 # (T, F, 3) NED
    spots = np.einsum("nf,tfk->tnk", W, LP)                            # (T, N, 3)
    spread = np.ptp(LP[0][:, :2], axis=0)
    hax = int(np.argmax(spread))                                        # 0 = north, 1 = east: 옆 그림의 가로축

    _font()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(14, 9.5))
    ax3 = fig.add_subplot(2, 2, 1, projection="3d")
    axt, axs, axe = fig.add_subplot(2, 2, 2), fig.add_subplot(2, 2, 3), fig.add_subplot(2, 2, 4)
    hull_k = np.searchsorted(tall, np.arange(0.0, tall[-1] + 1e-9, 10.0))
    for j in range(LP.shape[1]):                     # virtual leader 경로: 연한 회색 점선 (논문 스타일)
        h_lead, = ax3.plot(LP[:, j, 1], LP[:, j, 0], -LP[:, j, 2], "--", color="#9a9a9a", lw=0.9, dashes=(4, 3))
    for k in hull_k:                                                    # 10 s 마다 leader 삼각형
        L = np.vstack([LP[k], LP[k][:1]])
        ax3.plot(L[:, 1], L[:, 0], -L[:, 2], "--", color="#b8b8b8", lw=0.7, dashes=(3, 3))
        axt.plot(L[:, 1], L[:, 0], color="#a9a8a2", lw=0.8)
        axs.plot(L[:, hax], -L[:, 2], color="#a9a8a2", lw=0.8)
    rows = []
    for k, d in S.items():
        c = UAV_COLORS[(k - 1) % len(UAV_COLORS)]
        p = d["p"]
        sp = spots[np.searchsorted(tall, d["t"]), k - 1]
        ax3.plot(p[:, 1], p[:, 0], -p[:, 2], color=c, lw=1.6, label=f"UAV {k}")
        axt.plot(p[:, 1], p[:, 0], color=c, lw=1.6, label=f"UAV {k}")
        axt.plot(sp[:, 1], sp[:, 0], color=c, lw=0.9, ls="--")
        axs.plot(p[:, hax], -p[:, 2], color=c, lw=1.6)
        axs.plot(sp[:, hax], -sp[:, 2], color=c, lw=0.9, ls="--")
        for ax_, xy in ((axt, (p[0, 1], p[0, 0])), (axs, (p[0, hax], -p[0, 2]))):
            ax_.plot(*xy, "o", mfc="none", color=c)
        e = np.linalg.norm(p - sp, axis=1)
        axe.plot(d["t"], 100 * e, color=c, lw=1.2, label=f"UAV {k}")
        s = d["t"] > 10.0
        rows.append((k, float(np.sqrt(np.mean(e[s] ** 2))) if s.any() else float("nan"), float(e.max()), float(d["t"][-1])))
    ax3.set_xlabel("E [m]"); ax3.set_ylabel("N [m]"); ax3.set_zlabel("높이 [m]")
    axt.set_xlabel("E [m]"); axt.set_ylabel("N [m]"); axt.set_aspect("equal", adjustable="datalim"); axt.set_title("위에서")
    axs.set_xlabel(("N", "E")[hax] + " [m]"); axs.set_ylabel("높이 [m]"); axs.set_aspect("equal", adjustable="datalim")
    axs.set_title("옆에서")
    axe.set_xlabel("임무 시각 [s]"); axe.set_ylabel("자리(W·L)까지 거리 [cm]"); axe.set_title("자리까지 거리 (빨간 영역 = 공격 중)")
    from live3d import attack_spans                       # 기체가 보낸 공격 flag 로 공격 구간을 만든다
    for i, (t0, t1) in enumerate(attack_spans({k: list(zip(d["t"], d["atk"])) for k, d in S.items()})):
        axe.axvspan(t0, t1, color="#d62728", alpha=0.16, lw=0, label="공격" if i == 0 else None)
    axt.legend(loc="best", fontsize=9)
    h3, l3 = ax3.get_legend_handles_labels()
    ax3.legend(h3 + [h_lead], l3 + ["virtual leaders"], loc="upper left", fontsize=8)
    for ax_ in (axt, axs, axe):
        ax_.grid(True, color="#e4e3df", lw=0.6)
    n = len(S)
    sep = np.inf
    if n > 1:
        P = {k: (d["t"], d["p"]) for k, d in S.items()}
        for i in P:
            for j in P:
                if i < j:
                    tj = P[j][0]
                    pj = np.c_[[np.interp(P[i][0], tj, P[j][1][:, q]) for q in range(3)]].T
                    ok = (P[i][0] >= tj[0]) & (P[i][0] <= tj[-1])
                    if ok.any():
                        sep = min(sep, float(np.linalg.norm(P[i][1][ok] - pj[ok], axis=1).min()))
    title = (f"{os.path.basename(os.path.dirname(os.path.abspath(a.dir)))}: 지상 도구 기록 (EKF 위치, 50 Hz)   "
             + "   ".join(f"UAV {k} {100 * r:.0f} cm" for k, r, _, _ in rows)
             + (f"   최소 간격 {sep:.2f} m" if np.isfinite(sep) else ""))
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out = os.path.join(a.dir, "ground3d.png")
    fig.savefig(out, dpi=130)
    for k, r, m, tend in rows:
        print(f"UAV {k}: distance to its spot after 10 s RMS {100 * r:.1f} cm, max {100 * m:.1f} cm, mission {tend:.1f} s")
    if np.isfinite(sep):
        print(f"closest two vehicles: {sep:.2f} m")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
