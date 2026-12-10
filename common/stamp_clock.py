"""PX4 timestamp 열 (vehicle_attitude / local_position / angular_velocity 의 timestamp_sample) 을 끊김 없이 잇는다.

이유: UXRCE_DDS_SYNCT=1 (PX4 기본) 이면 uXRCE-DDS client 가 agent 와 PX4 시계 차 추정값만큼 /fmu/out stamp 를
모두 옮긴다. 이 추정이 리셋되면 (Isaac 에서 시뮬레이션이 실시간에서 조금이라도 벗어나면 4 대 비행 한 번에 1-6 번)
샘플 하나가 PX4 부팅 시각 그대로 오고 다음 샘플들이 +0.2-0.4 s 튄다. node 의 tick 시각, scheduler, generator dt,
trajectory 시계가 모두 이 stamp 의 차를 쓰므로 이런 튐이 0.1 s trajectory 계단과 position step 몰림이 된다.
SITL 은 UXRCE_DDS_SYNCT=0 (config/sitl_env.yaml) 으로 돌리고 실기 FC 도 그렇게 하지만, node 는 어느 쪽이든 버텨야 한다.

규칙 (다중 기체 mission 시계와 같다):
  d = raw - raw_prev (us), dw = 두 샘플 사이 벽시계 시간
  튐  <=>  d <= 0 (뒤로 감)  또는  (d > jump 이고 벽시계가 따라오지 않음: dw < follow * d)
  튐이면 연속 시계는 d 대신 이동 평균 간격만큼 나아간다 (.jumps 에 센다).
  아니면 d 만큼 나아가고 평균 간격이 d 를 천천히 따라간다.
  max_gap_s 는 인자 검사에만 쓴다. 긴 간격을 모두 튐으로 보면 벽시계도 따라간 실제 끊김까지 이어 붙여 그 열의
  시계가 다른 열보다 영영 몇 초 뒤처진다.
실제 끊김 (200 ms 동안 샘플 손실) 은 벽시계도 움직였으므로 튐이 아니다. 실시간보다 느린 시뮬레이션 (RTF < 1) 도
같은 이유로 통과한다. RTF 가 1/follow = 2 를 넘으면 실제 끊김을 튐으로 볼 수 있다 (실시간보다 빨리 돌리지 않는다).
PX4 가 자기 시계와 비교하는 값 (publish 하는 thrust / torque setpoint 의 timestamp_sample, handover trim 구간) 에는
raw stamp 를 그대로 쓴다.
"""
from __future__ import annotations


class StampClock:
    def __init__(self, nominal_s: float = 0.01, jump_s: float = 0.1, max_gap_s: float = 2.0, follow: float = 0.5):
        if not (nominal_s > 0.0 and jump_s > 0.0 and max_gap_s > jump_s and 0.0 < follow < 1.0):
            raise ValueError("StampClock: need nominal_s > 0, max_gap_s > jump_s > 0, 0 < follow < 1")
        self.nominal_us = float(nominal_s) * 1e6
        self.jump_us = float(jump_s) * 1e6
        self.max_gap_us = float(max_gap_s) * 1e6
        self.follow = float(follow)
        self.raw = None          # 마지막 raw stamp [us]
        self.c = None            # 연속 stamp [us]
        self.wall = None         # 마지막 샘플의 벽시계 시각 [s]
        self.step = self.nominal_us
        self.jumps = 0
        self.last_jump = None    # 마지막 튐의 (raw 간격 us, 벽시계 간격 s), 경고용

    def update(self, raw_us: int, wall_s: float) -> int:
        """새 샘플 하나를 넣는다 (raw stamp 가 직전과 다를 때). 연속 stamp [us] 를 돌려준다."""
        raw_us = int(raw_us)
        if self.raw is None:
            self.raw, self.c, self.wall = raw_us, raw_us, float(wall_s)
            return self.c
        d = raw_us - self.raw
        dw_us = (float(wall_s) - self.wall) * 1e6
        if d <= 0 or (d > self.jump_us and dw_us < self.follow * d):
            self.c += int(round(self.step))
            self.jumps += 1
            self.last_jump = (d, dw_us * 1e-6)
        else:
            self.c += d
            self.step += 0.05 * (d - self.step)
        self.raw, self.wall = raw_us, float(wall_s)
        return self.c
