#!/usr/bin/env python3
"""GO 순간부터 지상 노트북에 실시간 3D 그림을 띄운다.

    python3 scripts/field/live3d.py results/field/<run>/ground --flight VC          # 실기 (ground.sh 가 띄운다)
    python3 scripts/field/live3d.py <OUT>/ground --flight VC --sitl                 # rehearsal (OUT = run_isaac_swarm --out)

DIR/ground_states.csv 를 따라 읽는다 (지상 도구가 ROS_DOMAIN_ID 20 에서 받은 모든 state 메시지). GO 전에는 그리지 않고,
기체가 모이기 시작하거나 (stage 1) 임무를 시작하면 (stage 3) 창을 연다.
왼쪽 3D: 기체마다 GO 뒤 EKF 경로(색 실선)와 지금 위치, virtual leader 의 지나온 경로와 5 s 마다 · 지금의 삼각형
(연한 회색 점선). 오른쪽: 기체마다 자리 (W L) 까지 거리, 공격 구간은 빨강.
모든 기체가 끝나거나 (HOLD / DONE) 20 s 동안 새 메시지가 없으면 DIR/live3d.png (다음 GO 부터 live3d_2.png, ...)와 전체
그림 DIR/ground3d.png (plot_ground.py)를 저장한다. 그다음 다음 GO (기체가 다시 모이거나 임무 시계가 처음부터 다시 시작)를
기다렸다가 창을 다시 연다. 지상 도구가 끝나면 (--parent PID, ground.sh 가 넘긴다) 같이 끝나고, 1 h 동안 새 것이 없어도 끝난다.
화면이 없으면 (X 없는 ssh) 그렇다고 알리고 끝난다. 지상 도구에는 영향이 없다.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "field"))

COLORS = ("#0072bd", "#d95319", "#edb120", "#7e2f8e")
LEAD_C, HULL_C = "#9a9a9a", "#b8b8b8"        # virtual leader 와 그 삼각형: 연한 회색 점선
STAGE_TXT = {0: "대기", 1: "모이는 중", 2: "자리에 듦", 3: "임무"}


def attack_spans(atks: dict, gap: float = 0.3):
    """어느 기체든 공격 켜짐을 보고한 임무 시각 구간 (메시지 필드 atk). gap [s] 이하로 떨어진 구간은 합친다."""
    on = sorted(t for ev in atks.values() for (t, a) in ev if a)
    spans = []
    for t in on:
        if spans and t - spans[-1][1] <= gap:
            spans[-1][1] = t
        else:
            spans.append([t, t])
    return [(a, b) for a, b in spans]


class Tail:
    """계속 자라는 CSV 에서 새로 완성된 줄만 읽는다."""

    def __init__(self, path):
        self.path, self.pos, self.header = path, 0, None

    def rows(self):
        if not os.path.exists(self.path):
            return []
        out = []
        with open(self.path, encoding="utf-8") as f:
            f.seek(self.pos)
            while True:
                line = f.readline()
                if not line or not line.endswith("\n"):
                    break
                self.pos = f.tell()
                if self.header is None:
                    self.header = line.strip().split(",")
                    continue
                try:
                    out.append(dict(zip(self.header, (float(x) for x in line.strip().split(",")))))
                except ValueError:
                    pass
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--flight", default=None)
    ap.add_argument("--sitl", action="store_true")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--refresh", type=float, default=0.5)
    ap.add_argument("--quiet-s", type=float, default=20.0, help="새 메시지가 이만큼 없으면 비행이 끝난 것으로 본다 [s]")
    ap.add_argument("--offline", action="store_true", help="파일에 이미 있는 것을 한 번 그려 저장하고 끝낸다 (재생 / 시험)")
    ap.add_argument("--parent", type=int, default=0, help="이 프로세스 (지상 도구)가 없어지면 끝낸다")
    ap.add_argument("-pos", "--pos", "-c", "--ctrl", dest="ctrl", default=None)   # position 제어기
    ap.add_argument("-att", "--att", dest="att", default=None)                   # attitude 제어기
    ap.add_argument("-a", "--atk", default=None)
    ap.add_argument("-r", "--radius", type=float, default=None, help="ground.sh / uav_up.sh 에 준 값")
    ap.add_argument("-s", "--side", type=float, default=None)
    ap.add_argument("-L", "-len", "--len", "--length", dest="length", type=float, default=None,
                    help="직선 비행 VL: 길이 [m]")
    ap.add_argument("-l", "--laps", type=float, default=None)
    ap.add_argument("-k", "--kind", default=None, help="지상의 공격 신호 (ground.sh 가 옵션을 그대로 넘길 수 있게 받기만 한다)")
    ap.add_argument("--agg", action="store_true", help=argparse.SUPPRESS)          # 시험용: 창 없이 live loop 를 돈다
    a = ap.parse_args(argv)
    if a.offline or a.agg:
        import matplotlib
        matplotlib.use("Agg")
    elif not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[live3d] no display: no live picture (after the flight: scripts/field/plot_ground.py)")
        return 0
    import yaml

    from common.params import load_profile
    from plot_swarm_flight import _font
    from ros2_pegasus_isaac.swarm_core import SwarmBoard
    if a.profile is None:
        if a.flight is None:
            ap.error("give --flight NAME (or --profile)")
        from node_cmd import flight_sets, resolve
        f = resolve(a.flight.upper(), a.ctrl, a.atk, a.radius, a.side, a.laps, None, a.length)
        u = int(f["uavs"])
        a.profile = os.path.join(ROOT, "config", "profiles", f"sitl_swarm{u}_local45.yaml" if a.sitl else f"field_swarm{u}.yaml")
        a.set = flight_sets(f, a.sitl) + list(a.set)
    cfg = load_profile(a.profile, a.set)
    board = SwarmBoard(cfg, 0)
    W = board.cref.W
    _font()
    import matplotlib
    import matplotlib.pyplot as plt
    if matplotlib.get_backend().lower() == "agg" and not (a.offline or a.agg):
        print("[live3d] no interactive matplotlib backend: no live picture")
        return 0
    tail = Tail(os.path.join(a.dir, "ground_states.csv"))
    paths, last, last_new, opened = {}, {}, time.monotonic(), False
    errs, atks = {}, {}                        # 기체마다 (임무 t, 자리까지 거리 [cm]), (t, 공격 켜짐)
    ax2 = None
    fig = ax = None
    n_flight, ended_flight = 0, False          # 지금까지 그린 비행 수. 비행이 끝나고 다음 GO 전까지 True

    def parent_alive():
        if a.parent <= 0:
            return True
        try:
            os.kill(a.parent, 0)
            return True
        except OSError:
            return False

    def save(final_pics=True):
        name = "live3d.png" if n_flight <= 1 else f"live3d_{n_flight}.png"
        try:
            fig.savefig(os.path.join(a.dir, name), dpi=130)
            print(f"[live3d] saved {os.path.join(a.dir, name)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[live3d] {name} not saved: {e}", flush=True)
        if final_pics:                  # 따로 프로세스로 돌린다. 같은 프로세스에서 plot_ground 가 matplotlib 을
            import subprocess           # Agg 로 바꾸면 같은 지상 도구의 다음 GO 에서 창이 뜨지 않는다
            cmd = [sys.executable, os.path.join(ROOT, "scripts", "field", "plot_ground.py"), a.dir, "--profile", a.profile]
            cmd += [x for s in a.set for x in ("--set", s)]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                print((r.stdout or "")[-400:] + ((r.stderr or "")[-400:] if r.returncode else ""), flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[live3d] ground3d.png not drawn: {e}", flush=True)

    while True:
        new = tail.rows()
        now = time.monotonic()
        if new:
            last_new = now
        for r in new:
            k = int(r["uav"])
            starting = r.get("stage", 0) == 1 or (r.get("started", 0) > 0.5 and r.get("mission_t", 99.0) < 1.0)
            if not opened and (starting or (n_flight == 0 and not ended_flight and r.get("stage", 0) >= 1)):
                opened, ended_flight = True, False             # GO: 새 비행 (첫 비행 또는 다음 비행)
                n_flight += 1
                paths, last, errs, atks = {}, {}, {}, {}
                board.shift, board.centre_set = np.zeros(3), False
                if fig is None or not plt.fignum_exists(fig.number):
                    fig = plt.figure("Containment Control 3d plot", figsize=(13.5, 6.8))
                    gs = fig.add_gridspec(3, 2, width_ratios=[1.55, 1.0], wspace=0.15, hspace=0.12)
                    ax = fig.add_subplot(gs[:, 0], projection="3d")
                    ax2 = [fig.add_subplot(gs[0, 1])]          # 기체마다 오차 panel 하나, 시간축 공유
                    ax2 += [fig.add_subplot(gs[r, 1], sharex=ax2[0]) for r in (1, 2)]
                    if not a.offline:
                        plt.ion()
                        plt.show(block=False)
                print(f"[live3d] flight {n_flight}: GO seen", flush=True)
            last[k] = r
            cn, ce = r.get("cn", float("nan")), r.get("ce", float("nan"))
            if opened and np.isfinite(cn) and np.isfinite(ce):        # 노드가 쓰는 hover 중심 (GO)
                board.centre_set = False
                hd = r.get("hd", float("nan"))                         # 지금 쓰는 경로 heading (VL)
                board.set_centre((cn, ce), hd if np.isfinite(hd) else None)
            if opened and r.get("valid", 0) > 0.5 and np.isfinite(r["px"]):
                paths.setdefault(k, []).append((r["px"], r["py"], r["pz"]))
                if r.get("started", 0) > 0.5 and r.get("mission_t", -1.0) >= 0.0 and int(r.get("phase", 2)) == 2:  # 추적 단계만
                    mtr = float(r["mission_t"])
                    spot = (W @ board.leaders(mtr)[0])[k - 1]
                    errs.setdefault(k, []).append((mtr, 100.0 * float(np.linalg.norm(np.array([r["px"], r["py"], r["pz"]]) - spot))))
                    atks.setdefault(k, []).append((mtr, bool(r.get("atk", 0) > 0.5)))
        if opened:
            ax.cla()
            for a2 in ax2:
                a2.cla()
            mt = max((r["mission_t"] for r in last.values() if r.get("started", 0) > 0.5), default=0.0)
            LP = board.leaders(max(mt, 0.0))[0]
            # 논문 스타일: UAV 는 색 실선, virtual leader 의 지나온 경로와 5 s 마다 · 지금의 삼각형은 연한 회색 점선.
            # UAV 사이 선과 중심선은 그리지 않는다
            LH = None
            if mt > 0.0:
                tl = np.linspace(0.0, mt, max(2, int(mt * 4)))
                LH = np.array([board.leaders(x)[0] for x in tl])
                for j in range(LH.shape[1]):
                    ax.plot(LH[:, j, 0], LH[:, j, 1], -LH[:, j, 2], "--", color=LEAD_C, lw=0.9, dashes=(4, 3))
                for T in np.arange(0.0, mt + 1e-9, 5.0):
                    q = int(np.argmin(np.abs(tl - T)))
                    tri = np.vstack([LH[q], LH[q][:1]])
                    ax.plot(tri[:, 0], tri[:, 1], -tri[:, 2], "--", color=HULL_C, lw=0.7, dashes=(3, 3))
            tri = np.vstack([LP, LP[:1]])
            h_lead, = ax.plot(tri[:, 0], tri[:, 1], -tri[:, 2], "--", color=LEAD_C, lw=0.9, dashes=(4, 3))
            handles = []
            for k in sorted(paths):
                P = np.array(paths[k])
                c = COLORS[(k - 1) % len(COLORS)]
                h, = ax.plot(P[:, 0], P[:, 1], -P[:, 2], "-", color=c, lw=1.6)
                ax.scatter([P[-1, 0]], [P[-1, 1]], [-P[-1, 2]], color=c, s=28, depthshade=False)
                handles.append((h, f"UAV {k}"))
            handles.append((h_lead, "virtual leaders"))
            stages = ", ".join(f"{k}:{STAGE_TXT.get(int(r.get('stage', 0)), '?')}" for k, r in sorted(last.items()))
            fig.suptitle("Containment Control 3d plot", fontsize=13)
            ax.set_title(f"비행 {n_flight} · 임무 {mt:5.1f} s · {stages}", fontsize=9)
            # 오른쪽: 기체마다 자리까지 거리 [m], panel 하나씩. 공격 구간 (그 기체의 flag)은 빨강
            for idx, a2 in enumerate(ax2):
                k = idx + 1
                if k in errs:
                    E = np.array(errs[k])
                    a2.plot(E[:, 0], E[:, 1] / 100.0, color=COLORS[(k - 1) % len(COLORS)], lw=1.1)
                for t0, t1 in attack_spans({k: atks.get(k, [])}):
                    a2.axvspan(t0, t1, color="#d62728", alpha=0.18, lw=0)
                a2.set_ylabel(f"UAV {k} [m]", fontsize=8)
                a2.tick_params(labelsize=7)
                a2.grid(alpha=0.3)
                a2.set_ylim(bottom=0.0)
                if k < len(ax2):
                    a2.tick_params(labelbottom=False)
            ax2[0].set_title("자리까지 거리 (빨간 영역 = 공격 중)", fontsize=9)
            ax2[-1].set_xlabel("임무 시각 [s]", fontsize=8)
            ax.set_xlabel("북 N (m)"); ax.set_ylabel("동 E (m)"); ax.set_zlabel("높이 (m)")
            allp = np.vstack([np.array(v) for v in paths.values()] + [LP] + ([LH.reshape(-1, 3)] if LH is not None else []))
            lo, hi = allp.min(axis=0) - 0.5, allp.max(axis=0) + 0.5
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(-hi[2], -lo[2])
            ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]))
            if paths:
                ax.legend([h for h, _ in handles], [t for _, t in handles], loc="upper left", fontsize=8)
            if a.offline:
                break
            plt.pause(0.01)
            ended = last and all(int(r["phase"]) in (3, 4) for r in last.values()) and mt > 0.0
            if ended or now - last_new > a.quiet_s or not plt.fignum_exists(fig.number):
                if plt.fignum_exists(fig.number):
                    save()
                opened, ended_flight = False, True
                print("[live3d] flight ended: waiting for the next GO", flush=True)
        else:
            if a.offline:
                print("[live3d] nothing after GO in the file")
                return 0
            if fig is not None and plt.fignum_exists(fig.number):
                plt.pause(0.01)                           # 기다리는 동안에도 마지막 그림 창이 응답하게 둔다
            if now - last_new > 3600.0:
                break
        if not parent_alive():
            if opened and fig is not None and plt.fignum_exists(fig.number):
                save()
            print("[live3d] the ground tool is gone: exit", flush=True)
            break
        time.sleep(a.refresh)
    if a.offline and fig is not None:
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
