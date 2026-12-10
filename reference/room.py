"""hover 지점을 중심으로 하는 방 · 실외 비행 경로.  크기 · 속도 · 바퀴 수를 한곳에 모은다.

    room_circle   reference/orbit.py: 중심에서 나선으로 나가 반지름 R 원을 `laps` 바퀴 돌고 나선으로 돌아온다
    room_square   reference/waypoint.py: 중심에서 east 변 가운데로 간 뒤 한 변 L 정사각형을 `laps` 바퀴 돌고
                  (모서리는 둥글게) 중심으로 돌아온다.  시작과 끝은 정지 상태 (양 끝 C2 ramp).
    room_u        hover 지점에서 출발하는 열린 U 자: 앞으로 `length` m (9), 오른쪽 `side` m (6), 뒤로 `length` m.
                  정사각형과 같은 속도로 한 번 지나고, 진입 구간 없이 출발점 옆에서 끝나 그 자리를 유지한다.
                  앞 = GO 때 기체 nose 방향의 평균 (multi.swarm.heading hover), room_line 과 같다.

중심은 궤적 시작점 (multi.leaders.home) 이다.  multi.swarm.centre: hover 이면 기체 노드가 GO 와 함께 받은 기체 hover
무게중심으로 옮긴다 (ros2_pegasus_isaac/swarm_core.py).  리허설과 실기에서 같다.

속도는 이전 실기 비행의 기준 속도 (원 1.29 m/s, waypoint 1.61-1.70 m/s) 에서 약 10 % 낮춘 값이다.
"""
from __future__ import annotations

import json
import math

ORBIT_SPEED = 1.15          # m/s, 원 속도 (1.29 - 11 %)
SQUARE_SPEED = 1.5          # m/s, 변 위 속도 (1.61-1.70 - 약 10 %)
CORNER_SPEED = 0.5          # m/s, 정사각형 모서리 속도 (모서리 가속 약 0.4 m/s^2)
ACCEL = 1.0                 # m/s^2, 감속 · 가속 구간의 경로 방향 가속
CLIMB_CIRCLE = 0.6          # m/바퀴, 2 바퀴 이상이면 원이 나선이 된다
CLIMB_SQUARE = 0.5          # m/바퀴, 정사각형 2 바퀴 이상에서 바퀴끼리 겹치지 않게 한다
RADIUS = 2.0                # m, 기본 원 반지름
SIDE = 4.0                  # m, 기본 정사각형 한 변
RAMP = 3.0                  # s, 양 끝 속도 ramp
LINE_LENGTH = 8.0           # m, 직선 비행 VL 의 길이, hover 지점이 가운데
LINE_SPEED = 0.2            # m/s, 직선 방향 속도 (8 m 에 40 s, 공격 구간을 길게 둔다)
LINE_AMP = 1.0              # m, 옆으로 완만한 S 의 진폭 (길이 전체에 사인 한 주기)
U_FRONT = 9.0               # m, U 비행 VU 의 앞 (그리고 뒤) 거리 ...
U_SIDE = 6.0                # m, ... 그 사이 오른쪽 거리
U_ATTACK = (3.0 / 7.0, 5.0 / 7.0)   # 공격을 켜는 구간, U 경로 길이에 대한 비율


def square_corner(side: float):
    """한 변 L 정사각형의 (corner_r, blend) [m].  진입 모서리와 첫 정사각형 모서리 사이 반 변에 90 deg 모서리 둘이
    들어가는 가장 큰 둥글림 (<= 0.8 m, blend 0.5 m)."""
    from .base import corner_table
    r = 0.8
    while r >= 0.1:
        b = 0.5 * r / 0.8
        if 2.0 * float(corner_table(r, b, math.pi / 2)["d"]) <= 0.5 * side - 0.02:
            return round(r, 2), round(b, 3)
        r -= 0.05
    raise ValueError(f"square side {side:g} m is too small for rounded corners (>= about 1 m)")


def square_points(side: float, laps: int):
    """중심 기준 (north, east) 꼭짓점: east 로 진입, 반시계 방향 `laps` 바퀴, 중심으로 복귀.
    일직선 위에 놓이는 이음점 (바퀴 사이 east 변 가운데) 은 뺀다."""
    h = 0.5 * float(side)
    rnd = [[h, h], [h, -h], [-h, -h], [-h, h]]                       # NE, NW, SW, SE 모서리
    pts = [[0.0, 0.0], [0.0, h]] + rnd * int(laps) + [[0.0, h], [0.0, 0.0]]
    return [[round(x, 4), round(y, 4)] for x, y in pts]


def u_points(front: float, side: float):
    """U 의 출발점 기준 (north, east) 꼭짓점: 앞, 오른쪽, 뒤 (경로 좌표에서 north = 앞)."""
    f, s = float(front), float(side)
    if f <= 0.0 or s <= 0.0:
        raise ValueError(f"room_u: front and side must be > 0, got {f:g} and {s:g}")
    return [[0.0, 0.0], [round(f, 4), 0.0], [round(f, 4), round(s, 4)], [0.0, round(s, 4)]]


def u_cfg(length=None, side=None) -> dict:
    """U 의 trajectory.waypoint 블록.  정사각형의 속도와 모서리 규칙을 쓴다 (U 의 짧은 변을 한 변으로 하는 정사각형의
    모서리, 기본 9 x 6 m 에서는 6 m 정사각형과 같은 0.8 m 둥글림)."""
    F = U_FRONT if length is None else float(length)
    S = U_SIDE if side is None else float(side)
    cr, bl = square_corner(min(F, S))
    return {"points": u_points(F, S), "speed": SQUARE_SPEED, "ramp": RAMP, "corner_r": cr, "blend": bl,
            "corner_speed": CORNER_SPEED, "accel": ACCEL, "climb": 0.0, "climb_skip": 0.0}


def u_attack_window(length=None, side=None, lo: float = U_ATTACK[0], hi: float = U_ATTACK[1]):
    """(t_on, t_off, L): 기준궤적의 호 길이가 처음 lo L, hi L 을 지나는 임무 시각 [s] 과 경로 길이 L [m]
    (모서리를 둥글려 2 front + side 보다 조금 짧다).  기준궤적은 시간만의 함수라 모든 런에서 같은 값이다."""
    import numpy as np

    from .waypoint import Waypoint
    if not 0.0 <= lo < hi <= 1.0:
        raise ValueError(f"attack fractions must satisfy 0 <= lo < hi <= 1, got {lo:g}, {hi:g}")
    tr = Waypoint(u_cfg(length, side))
    L = float(tr.plen)
    return float(np.interp(lo * L, tr._S, tr._T)), float(np.interp(hi * L, tr._S, tr._T)), L


def room_sets(path: str, laps=None, radius=None, side=None, length=None) -> list:
    """중심형 방 경로의 --set 줄 목록 (multi.swarm.centre: hover 포함)."""
    laps = 1.0 if laps is None else float(laps)
    if path == "room_line":                       # 직선, hover 지점이 가운데, 앞 =
        L = LINE_LENGTH if length is None else float(length)      # GO 때 기체 nose 방향의 평균
        if L <= 0.0:
            raise ValueError(f"room_line: length must be > 0, got {L:g}")
        return ["trajectory.pattern=sweep", f"trajectory.sweep.length={L:g}", f"trajectory.sweep.back={0.5 * L:g}",
                f"trajectory.sweep.amp={LINE_AMP:g}", "trajectory.sweep.half_waves=2", "trajectory.sweep.climb=0",
                "trajectory.sweep.zamp=0",
                f"trajectory.sweep.time={L / LINE_SPEED:g}", f"trajectory.sweep.ramp={RAMP:g}",
                "trajectory.sweep.heading_deg=0", "multi.swarm.centre=hover", "multi.swarm.heading=hover"]
    if path == "room_u":                          # 앞, 오른쪽, 뒤로 한 번, 출발 = hover 지점
        if laps != 1.0:
            raise ValueError(f"room_u: one pass only (laps 1), got {laps:g}")
        c = u_cfg(length, side)
        pts = json.dumps(c["points"], separators=(",", ":"))
        return ["trajectory.pattern=waypoint", f"trajectory.waypoint.points={pts}",
                f"trajectory.waypoint.speed={c['speed']:g}", f"trajectory.waypoint.ramp={c['ramp']:g}",
                f"trajectory.waypoint.corner_r={c['corner_r']:g}", f"trajectory.waypoint.blend={c['blend']:g}",
                f"trajectory.waypoint.corner_speed={c['corner_speed']:g}", f"trajectory.waypoint.accel={c['accel']:g}",
                "trajectory.waypoint.climb=0", "trajectory.waypoint.climb_skip=0",
                "multi.swarm.centre=hover", "multi.swarm.heading=hover"]
    if path == "room_circle":
        R = RADIUS if radius is None else float(radius)
        return ["trajectory.pattern=orbit", f"trajectory.orbit.radius={R:g}", f"trajectory.orbit.speed={ORBIT_SPEED:g}",
                f"trajectory.orbit.laps={laps:g}", f"trajectory.orbit.ramp={RAMP:g}", "trajectory.orbit.lead_laps=0.5",
                f"trajectory.orbit.climb_per_lap={CLIMB_CIRCLE if laps >= 2 else 0.0:g}",
                "multi.swarm.centre=hover"]
    if path == "room_square":
        if laps != int(laps):
            raise ValueError(f"room_square: laps must be a whole number, got {laps:g}")
        L = SIDE if side is None else float(side)
        cr, bl = square_corner(L)
        pts = json.dumps(square_points(L, int(laps)), separators=(",", ":"))
        return ["trajectory.pattern=waypoint", f"trajectory.waypoint.points={pts}",
                f"trajectory.waypoint.speed={SQUARE_SPEED:g}", f"trajectory.waypoint.ramp={RAMP:g}",
                f"trajectory.waypoint.corner_r={cr:g}", f"trajectory.waypoint.blend={bl:g}",
                f"trajectory.waypoint.corner_speed={CORNER_SPEED:g}", f"trajectory.waypoint.accel={ACCEL:g}",
                f"trajectory.waypoint.climb={CLIMB_SQUARE * laps if laps >= 2 else 0.0:g}",
                f"trajectory.waypoint.climb_skip={0.5 * L:g}",
                "multi.swarm.centre=hover"]
    raise ValueError(f"not a room path: {path}")
