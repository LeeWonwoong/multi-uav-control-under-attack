"""numpy plant 용 PX4 control_allocator 모사. (tau_n, thr_n) 를 상대 모터 추력 u (actuator_motors) 로 바꾼다.
물리 rotor 위치가 아니라 PX4 가 믿는 airframe CA geometry 를 쓰고, 순차 desaturation 을 적용한다."""
from __future__ import annotations

import numpy as np

from guidance.mixer import px4_allocate, px4_normalized_mixer


class Px4AllocEmu:
    def __init__(self, veh_plant):
        p = veh_plant.plant
        self.M = px4_normalized_mixer(np.asarray(p["rotor_xy_ca"], float), np.asarray(p["rotor_km"], float),
                                      float(p.get("ct", 6.5)))
        self.airmode = int(p.get("airmode", 0))
        self.last_info = {}

    def __call__(self, tau_n, thr_n):
        u, self.last_info = px4_allocate(np.r_[np.asarray(tau_n, float), float(thr_n)], self.M, self.airmode)
        return u
