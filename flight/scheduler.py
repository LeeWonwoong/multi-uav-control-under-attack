"""numpy runner 와 ROS node 가 같이 쓰는 loop scheduler (한 프로세스, docs/TOPICS.md §2, §4).

attitude tick 은 새 attitude sample 마다(100 Hz) 돈다. position step 은 attitude tick 을 hold_ticks = att_hz / pos_hz
번 셀 때마다 돈다(timestamp slot 으로 고르지 않는다):
  pos_hz 50  : hold_ticks 2, attitude tick 두 번에 한 번 position step, 그 사이 a_cmd / Theta_d / F 는 ZOH 로 유지
  pos_hz 100 : hold_ticks 1, 매 attitude tick 마다 position step
세어서 정하므로 sample timestamp 가 slot 경계 근처에서 흔들려도 hold 길이가 늘 hold_ticks 로 일정하다.
timestamp 는 재동기화에만 쓴다. 마지막 position step 뒤로 resync_gap_slots 개 position 주기(position.yaml
resync_gap_slots, 기본 1.5, sample 이 빠진 경우)가 지나거나 시간이 거꾸로 가면 이번 tick 에 position step 을 돌리고
카운트를 다시 시작한다. 빠진 step 을 다시 돌리지는 않는다. attitude stream 이 att_hz 와 다르면 position loop 는
(stream rate)/hold_ticks 로 돈다. 측정한 sample 주기가 설정과 맞지 않으면 NodeCore 가 시작을 거부한다
(node.yaml safety.rate_check).
"""
from __future__ import annotations


class LoopScheduler:
    def __init__(self, att_hz: int, pos_hz: int, resync_gap_slots: float = 1.5):
        att_hz, pos_hz = int(att_hz), int(pos_hz)
        if pos_hz <= 0 or att_hz <= 0 or att_hz % pos_hz != 0:
            raise ValueError(f"pos_hz={pos_hz} must divide att_hz={att_hz} exactly")
        if 1_000_000 % pos_hz != 0:
            raise ValueError(f"pos_hz={pos_hz} must give an integer slot in microseconds")
        if not float(resync_gap_slots) > 1.0:
            raise ValueError(f"resync_gap_slots={resync_gap_slots} must be > 1 (one position period)")
        self.att_hz, self.pos_hz = att_hz, pos_hz
        self.hold_ticks = att_hz // pos_hz
        self.slot_us = 1_000_000 // pos_hz
        self.resync_us = float(resync_gap_slots) * self.slot_us
        self.reset()

    def reset(self):
        self.last_pos_us = None
        self.k_since = 0          # 마지막 position step 뒤의 attitude tick 수
        self.n_att = 0
        self.n_pos = 0
        self.n_resync = 0         # timestamp 공백(또는 시간 역행)으로 강제한 position step 수

    def on_att_sample(self, t_us: int) -> bool:
        """attitude tick 마다 그 timestamp [us] 로 한 번 부른다. True 이면 position step 을 먼저 돌린다."""
        t_us = int(t_us)
        self.n_att += 1
        if self.last_pos_us is None:
            run = True
        else:
            self.k_since += 1
            run = self.k_since >= self.hold_ticks
            if not run and (t_us - self.last_pos_us >= self.resync_us or t_us < self.last_pos_us):
                run = True
                self.n_resync += 1
        if run:
            self.k_since = 0
            self.last_pos_us = t_us
            self.n_pos += 1
        return run
