"""wiring C 의 thrust / torque 메시지를 늦춰 보내는 delay line (SITL 실험용).

실기에서는 torque 를 Jetson 에서 계산해 DDS 링크로 FC 에 보낸다. UAV 1 실기 비행에서 잰 지연(FC clock 기준,
attitude sample 부터 FC 가 torque setpoint 를 받기까지)은 median 11.3-12.4 ms, p95 13.5-14.7 ms, max 21.5 ms 이다.
Isaac 에서는 node 와 PX4 가 한 컴퓨터에 있어 이 링크가 없으므로 node.link_delay 로 되살린다. 메시지마다
`ms` (+ 메시지별 추가분) 만큼 잡아 두었다가 작은 sender thread 가 순서대로 보낸다.

    node:
      link_delay: {ms: 0.0, jitter_ms: 0.0, max_ms: null, seed: 0}
    ms         고정 지연 [ms]. 0 (jitter_ms 도 0) 이면 꺼짐, node 가 바로 보낸다
    jitter_ms  메시지별 추가분 = |normal(0, jitter_ms)| (half-normal: median 0.67 배, p95 1.96 배 jitter_ms)
    max_ms     ms + 추가분의 상한 (null = 없음)
    seed       swarm node 가 기체 index 를 더해 기체마다 다른 추가분을 뽑는다
이 지연은 SITL 루프에 이미 있는 지연(node 계산 시간, 쓴 sample 의 나이, 한 컴퓨터 안의 DDS)에 더해진다.
FC clock 으로 잰 전체 지연이 실기와 맞도록 ms 를 고른다.
시계는 node 의 wall clock(now_fn) 이고, Isaac 은 real-time factor 1 로 돈다고 가정한다.
"""
from __future__ import annotations

import sys
import threading
import time
from collections import deque

import numpy as np


class LinkDelay:
    def __init__(self, cfg: dict, send, now_fn=time.monotonic, thread: bool = True):
        self.ms = float(cfg.get("ms", 0.0) or 0.0)
        self.jitter_ms = float(cfg.get("jitter_ms", 0.0) or 0.0)
        mx = cfg.get("max_ms")
        self.max_ms = None if mx is None else float(mx)
        if self.ms < 0.0 or self.jitter_ms < 0.0 or (self.max_ms is not None and self.max_ms < self.ms):
            raise ValueError(f"node.link_delay needs ms >= 0, jitter_ms >= 0 and max_ms >= ms (got {cfg!r})")
        self.seed = int(cfg.get("seed", 0) or 0)
        self.rng = np.random.default_rng(self.seed)
        self.send, self.now_fn = send, now_fn
        self._q = deque()                       # (due, pushed, args)
        self._cv = threading.Condition()
        self._last_due = -np.inf
        self._stop = False
        self.n_sent = 0
        self.n_dropped = 0
        self._held = []                         # 실제로 잡아 둔 시간 [ms], 요약 통계용
        self._thread = None
        if thread and self.enabled:
            sys.setswitchinterval(5e-4)         # sender 가 제어 틱의 GIL 을 5 ms 씩 기다리지 않게 한다
            self._thread = threading.Thread(target=self._run, name="link_delay", daemon=True)
            self._thread.start()

    @property
    def enabled(self) -> bool:
        return self.ms > 0.0 or self.jitter_ms > 0.0

    def draw(self) -> float:
        """다음 메시지의 지연 [ms]."""
        d = self.ms + (abs(float(self.rng.normal(0.0, self.jitter_ms))) if self.jitter_ms > 0.0 else 0.0)
        return d if self.max_ms is None else min(d, self.max_ms)

    def push(self, *args):
        """메시지 하나를 넣는다. draw() ms 뒤에 보내되 앞 메시지보다 먼저 나가지 않는다(링크는 순서를 지킨다)."""
        now = self.now_fn()
        with self._cv:
            due = max(now + 1e-3 * self.draw(), self._last_due)
            self._last_due = due
            self._q.append((due, now, args))
            self._cv.notify()

    def drain(self, now=None) -> int:
        """시각이 된 메시지를 모두 보내고 보낸 개수를 반환한다. sender thread 와 시험이 부른다."""
        out = []
        with self._cv:
            now = self.now_fn() if now is None else now
            while self._q and self._q[0][0] <= now:
                out.append(self._q.popleft())
        for due, pushed, args in out:
            self.send(*args)
            self.n_sent += 1
            self._held.append(1e3 * (self.now_fn() - pushed))
        return len(out)

    def clear(self) -> int:
        """대기 중인 메시지를 버린다(PX4 가 기체를 되찾은 뒤 옛 torque 가 따라가면 안 된다)."""
        with self._cv:
            n = len(self._q)
            self._q.clear()
            self.n_dropped += n
        return n

    def pending(self) -> int:
        with self._cv:
            return len(self._q)

    def _run(self):
        while True:
            with self._cv:
                if self._stop:
                    return
                if not self._q:
                    self._cv.wait(0.2)
                    continue
                wait = self._q[0][0] - self.now_fn()
                if wait > 0.0:
                    self._cv.wait(min(wait, 0.2))
                    continue
            self.drain()

    def close(self):
        with self._cv:
            self._stop = True
            self._q.clear()
            self._cv.notify()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def stats(self) -> dict:
        h = np.asarray(self._held, dtype=float)
        q = (lambda p: float(np.percentile(h, p))) if len(h) else (lambda p: float("nan"))
        return {"ms": self.ms, "jitter_ms": self.jitter_ms, "max_ms": self.max_ms, "seed": self.seed,
                "sent": self.n_sent, "dropped": self.n_dropped,
                "hold_ms_p50": q(50), "hold_ms_p95": q(95), "hold_ms_max": float(h.max()) if len(h) else float("nan")}
