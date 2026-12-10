"""N = 3 또는 4 대의 leader 배치(virtual leader 들의 convex hull)와 출발점.

    python3 -m ros2_pegasus_isaac.swarm_layout --uavs 3 --leaders paper --size 10 [--start-r 8]
기체 자리(spot), 간격, hull 여유와 profile 용 --set 줄을 출력한다. scripts/run_isaac_swarm.py 의 --uavs / --leaders /
--leader-size 도 같은 함수를 쓴다.

Graph 는 항상 ring "UAV i 는 자기 leader L_i 와 UAV i+1 을 듣는다". N = 3 이면 논문 Fig. 2 와 같다.
Leader 는 궤적점 기준 NED offset (논문 x = east, y = north, config/multi.yaml 과 같음):
  3 'paper'        논문의 직각삼각형 (3,3), (3,7), (7,3) 을 scale, 두 직각변 = size          (spot = 논문 Fig. 3(b))
  3 'equilateral'  정삼각형, 한 변 = size (spot 은 한 변 size/sqrt(7) 삼각형, 간격이 가장 넓다)
  4 'square'       프로젝트 기본 정사각형, 한 변 = size (L1 (3,3), L2 (3,7), L3 (7,7), L4 (7,3))
  3 'stack'        7 x 7 x 4 m 실내용(기체 간격 약 0.6 m, 높이가 서로 다름). 기체 대형을 먼저 정한다: 두 대는 2 x size
                   간격으로 나란히, 한 대는 그 가운데에서 STACK_RISE m 위 (위에서 보면 size m 간격의 직선). leader 는
                   같은 east-up 평면에서 그 대형을 만드는 위치 L = W^-1 S 다. containment 는 leader 높이에 조건을 두지 않으므로
                   가장 낮은 leader 가 가장 높아지는 꼭짓점 순서를 고른다. size 0.6 이면 leader 폭 3.0 m x 높이 4.5 m.
  3 'vertical'     논문 Fig. 3 를 옆으로 세운 배치. 한 변 = size 인 정삼각형이 east-down 평면에 서 있고 (위에서 보면 east
                   방향 직선, 옆에서 보면 삼각형) 그 중심이 한 높이에서 궤적을 따라간다. ring graph 는 기체 삼각형을 일정
                   각도 돌리고 줄이므로 (W 가 circulant: +19 deg 에서 0.378 배), leader 삼각형을 기체 삼각형이 바로 서는
                   각도로 기울인다: 아래 두 대는 나란히, 위 한 대는 가운데 (어떤 기체도 다른 기체 바로 아래에 오지 않는다.
                   size 12 이면 옆 2.27 m, 위 3.93 m). 중심 높이는 home_z (기본 8 m 위). virtual leader 하나가 낮게 있어
                   수렴하는 동안 기체 reference 가 그쪽으로 절반쯤 내려가기 때문이다.
출발점 (--start-r R, 선택): leader 중심에서 각 기체 자리 쪽으로 R m. 기체가 곧장 들어와 경로가 서로 겹치지 않는다.
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

KINDS = {3: ("equilateral", "paper", "vertical", "stack"), 4: ("square",)}   # 첫 항목이 기본값
STACK_RISE = 1.5                                           # m: 'stack' 에서 위 기체가 더 높이 나는 양
VERTICAL_HOME_Z = -8.0                                     # m NED: vertical 배치의 중심 높이 (8 m 위)


def ring(n: int) -> np.ndarray:
    if n == 1:
        return np.zeros((1, 1))                        # 한 대: 이웃이 없고 reference 는 leader 자체
    return np.roll(np.eye(n), 1, axis=1)               # 행 i 가 열 i+1 을 듣는다 (UAV n 은 UAV 1 을 듣는다)


def leader_offsets(n: int, kind: str, size: float) -> np.ndarray:
    if kind not in KINDS.get(n, ()):
        raise ValueError(f"no leader layout {kind!r} for {n} vehicles (have {KINDS.get(n)})")
    h = 0.5 * float(size)
    if kind == "paper":
        return np.array([[-h, -h, 0.0], [h, -h, 0.0], [-h, h, 0.0]])
    if kind == "equilateral":
        s, r = float(size), float(size) / math.sqrt(3.0)
        return np.array([[-r / 2, -s / 2, 0.0], [r, 0.0, 0.0], [-r / 2, s / 2, 0.0]])
    if kind == "vertical":
        return _vertical(float(size))
    if kind == "stack":
        return _stack(float(size), STACK_RISE)
    return np.array([[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]])


def _vertical_tri(size: float, tilt_deg: float) -> np.ndarray:
    r = size / math.sqrt(3.0)
    ang = np.radians(tilt_deg + np.array([90.0, 210.0, 330.0]))
    return np.c_[np.zeros(3), r * np.cos(ang), -r * np.sin(ang)]          # (N, E, D): east-down 평면 위


def _vertical(size: float) -> np.ndarray:
    """기체 삼각형이 바로 서고 옆 간격이 가장 넓어지는 기울기 (0.1 deg 격자 탐색)."""
    best = None
    for a in np.arange(0.0, 360.0, 0.1):
        off = _vertical_tri(size, a)
        sp = spots(3, off)
        up = -sp[:, 2]
        top = int(np.argmax(up))
        lo = [k for k in range(3) if k != top]
        if not min(sp[lo, 1]) < sp[top, 1] < max(sp[lo, 1]):
            continue
        score = min(abs(sp[i, 1] - sp[j, 1]) for i, j in itertools.combinations(range(3), 2))
        if best is None or score > best[0] + 1e-9:
            best = (score, a)
    return _vertical_tri(size, best[1])


def _stack(gap: float, rise: float) -> np.ndarray:
    from controllers.containment import graph_matrices
    W = graph_matrices(ring(3), np.eye(3))["W"]
    S = np.array([[0.0, -gap, rise / 3], [0.0, gap, rise / 3], [0.0, 0.0, -2 * rise / 3]])   # 중심 기준 NED
    best = None
    for perm in itertools.permutations(range(3)):
        L = np.linalg.solve(W, S[list(perm)])
        low = float(L[:, 2].max())                                     # NED: D 가 가장 큰 것이 가장 낮은 leader
        if best is None or low < best[0] - 1e-9:
            best = (low, L)
    return best[1]


def spots(n: int, offsets) -> np.ndarray:
    from controllers.containment import graph_matrices          # W = containment 가중 행렬
    return graph_matrices(ring(n), np.eye(n))["W"] @ np.asarray(offsets, float)


def hull_margin(points2, poly2) -> list:
    """각 점에서 (convex) leader 다각형의 가장 가까운 변까지의 거리."""
    P = np.asarray(poly2, float)
    c = P.mean(axis=0)
    order = np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    P = P[order]
    out = []
    for s in np.asarray(points2, float):
        d = []
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            t = np.clip(np.dot(s - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
            d.append(float(np.linalg.norm(s - (a + t * (b - a)))))
        out.append(min(d))
    return out


def radial_starts(sp, offsets, r: float, z: float) -> np.ndarray:
    c = np.asarray(offsets, float)[:, :2].mean(axis=0)
    out = []
    for s in np.asarray(sp, float)[:, :2]:
        u = s - c
        u = u / max(np.linalg.norm(u), 1e-9)
        out.append([c[0] + r * u[0], c[1] + r * u[1], z])
    return np.round(np.array(out), 3)


def layout(n: int, kind: str, size: float, start_r: float | None = None, z: float = -5.0) -> dict:
    off = leader_offsets(n, kind, size)
    sp = spots(n, off)
    vert = kind in ("vertical", "stack")
    k3 = slice(0, 3) if vert else slice(0, 2)                     # vertical: 간격은 3D, hull 은 east-down 평면
    d = {f"{i + 1}-{j + 1}": float(np.linalg.norm(sp[i, k3] - sp[j, k3])) for i, j in itertools.combinations(range(n), 2)}
    out = {"n": n, "kind": kind, "size": float(size), "offsets": np.round(off, 4), "spots": np.round(sp, 3),
           "spacing": d, "min_spacing": min(d.values()),
           "hull_margin": hull_margin(sp[:, 1:], off[:, 1:]) if vert else hull_margin(sp[:, :2], off[:, :2])}
    if vert:
        hz = VERTICAL_HOME_Z if z == -5.0 else z
        out["home_z"] = hz
        r = (6.0 if kind == "vertical" else 0.0) if start_r is None else float(start_r)
        # 출발점: 대형 선에서 r m 뒤(남쪽), 옆으로는 자리의 두 배 바깥, 높이는 각자 자리 높이
        out["start_p"] = np.round(np.c_[np.full(n, -r), 2.0 * sp[:, 1], sp[:, 2] + hz], 3)
        out["sideways"] = {f"{i + 1}-{j + 1}": float(abs(sp[i, 1] - sp[j, 1])) for i, j in itertools.combinations(range(n), 2)}
    else:
        if start_r is not None:
            out["start_p"] = radial_starts(sp, off, float(start_r), z)
        if z != -5.0:                                # 다른 높이의 수평 배치 (실내 비행은 2 m)
            out["home_z"] = float(z)
    return out


def _fmt(a) -> str:
    return "[" + ", ".join("[" + ", ".join(f"{float(x):g}" for x in row) + "]" for row in np.asarray(a)) + "]"


def overrides(n: int, kind: str, size: float, start_r: float | None = None, z: float = -5.0) -> list:
    """profile 용 --set 문자열: graph, leader, (출발점), 사인 attack 위상."""
    lay = layout(n, kind, size, start_r, z)
    s = [f"multi.adjacency={_fmt(ring(n).astype(int))}", f"multi.pinning={_fmt(np.eye(n, dtype=int))}",
         f"multi.leaders.offsets={_fmt(lay['offsets'])}",
         f"multi.attack_phase_deg=[{', '.join(str(round(360 * k / n)) for k in range(n))}]"]
    if "start_p" in lay:
        s.append(f"multi.start_p={_fmt(lay['start_p'])}")
    if "home_z" in lay:
        s.append(f"multi.leaders.home=[0.0, 0.0, {lay['home_z']:g}]")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uavs", type=int, choices=(3, 4), default=3)
    ap.add_argument("--leaders", default=None, help="3: equilateral | paper | vertical | stack, 4: square")
    ap.add_argument("--size", type=float, default=10.0, help="m: 직각변 (paper), 한 변 (equilateral, square)")
    ap.add_argument("--start-r", type=float, default=None, help="중심에서 각 자리 쪽으로의 거리 [m]")
    a = ap.parse_args(argv)
    kind = a.leaders or KINDS[a.uavs][0]
    lay = layout(a.uavs, kind, a.size, a.start_r)
    print(f"{a.uavs} UAVs, leaders {kind} {a.size:g} m")
    print("  leader offsets (N, E, D):", _fmt(lay["offsets"]))
    v3 = kind in ("vertical", "stack")
    print("  spots (N, E):" if not v3 else "  spots (N, E, D about the centre):", _fmt(lay["spots"] if v3 else lay["spots"][:, :2]))
    if "sideways" in lay:
        print("  sideways (east) spacing:", {k: round(v, 3) for k, v in lay["sideways"].items()}, " centre height",
              -lay["home_z"], "m")
    print("  spacing:", {k: round(v, 3) for k, v in lay["spacing"].items()}, " min", round(lay["min_spacing"], 3))
    print("  hull margin:", [round(x, 3) for x in lay["hull_margin"]])
    if "start_p" in lay:
        print("  start_p:", _fmt(lay["start_p"]))
    print("  --set " + " --set ".join(f"'{x}'" for x in overrides(a.uavs, kind, a.size, a.start_r)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
