"""WGS84 점을 local NED offset 으로 바꾼다 (평면 지구 근사, 폭 수백 m 비행장용).

PX4 는 GNSS 가 처음 EKF2 검사를 통과한 곳을 각자의 local NED 원점으로 잡는다 (vehicle_local_position 의 ref_lat,
ref_lon, ref_alt). 여러 기체를 한 좌표계에 두려면 각 기체가 공통 원점에서 자기 원점까지의 NED offset 을 더한다.
p_world = p_local + ned_offset(자기 ref, 공통 원점).
평면 근사 오차는 300 m 에서 1 mm 미만이다 (곡률 항 d^2 / (2 R)).
"""
from __future__ import annotations

import math

import numpy as np

R_EARTH = 6378137.0          # WGS84 적도 반지름 [m]
E2 = 6.69437999014e-3         # WGS84 제1 이심률의 제곱


def ned_offset(lat, lon, alt, lat0, lon0, alt0, use_alt: bool = True) -> np.ndarray:
    """(lat0, lon0, alt0) 에 대한 (lat, lon, alt) 의 NED 위치 [m]. 단위는 deg, m AMSL.
    use_alt False 면 down 성분을 0 으로 둔다. 그러면 기체마다 local z 가 자기 부팅 지점 기준으로 남는다.
    평평한 비행장에서는 수 m 씩 틀릴 수 있는 두 GNSS 고도의 차보다 이쪽이 낫다."""
    phi0 = math.radians(float(lat0))
    s = math.sin(phi0)
    rn = R_EARTH / math.sqrt(1.0 - E2 * s * s)                   # 묘유선 곡률 반지름
    rm = rn * (1.0 - E2) / (1.0 - E2 * s * s)                     # 자오선 곡률 반지름
    dn = math.radians(float(lat) - float(lat0)) * rm
    de = math.radians(float(lon) - float(lon0)) * rn * math.cos(phi0)
    dd = -(float(alt) - float(alt0)) if use_alt else 0.0
    return np.array([dn, de, dd])
