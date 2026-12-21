"""연결 확인용 가짜 모델. 소리가 직전 4초보다 갑자기 커지면 점수가 오른다. 실제 판정용이 아니다."""
from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

import numpy as np

from .engine import Engine, Score, Session, SessionInfo, Tick


class DummySession(Session):
    def __init__(self, lookahead: int) -> None:
        self.lookahead = lookahead
        self.past: Deque[float] = deque(maxlen=8)
        self.pending: Deque[Tuple[float, float]] = deque()

    def push(self, tick: Tick) -> List[Score]:
        db = 20 * np.log10(float(np.sqrt(np.mean(tick.audio.astype(np.float64) ** 2))) + 1e-6)
        self.pending.append((tick.t, db))
        out: List[Score] = []
        while len(self.pending) > self.lookahead:
            t, cur = self.pending.popleft()
            future = max([cur] + [d for _, d in self.pending])
            base = float(np.mean(self.past)) if self.past else cur
            jump = future - base
            out.append(Score(t=t, score=float(1 / (1 + np.exp(-(jump - 12) / 3)))))
            self.past.append(cur)
        return out


class DummyEngine(Engine):
    name = "dummy-loudness"
    lookahead_ticks = 2
    default_threshold = 0.5

    def new_session(self, info: SessionInfo) -> Session:
        return DummySession(self.lookahead_ticks)
