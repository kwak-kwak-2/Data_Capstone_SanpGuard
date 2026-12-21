"""모델 쪽이 구현할 인터페이스 (민재 모델은 여기에 맞춰 넣는다).

서버는 영상 하나를 재생하는 동안 Session 하나를 만들고, 0.5초 틱이 올 때마다 push()를 부른다.
틱은 항상 시간 순서대로, 빠짐없이 온다 (탐색·영상 전환·끊김이 생기면 서버가 새 Session을 만든다).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class Tick:
    """0.5초 격자 한 칸. 학습 ETL(ffmpeg fps=2)과 같은 규칙으로 확장이 잘라서 보낸다."""

    t: float
    """격자 시각(초). 0.0, 0.5, 1.0, ..."""
    audio: np.ndarray
    """[t, t+0.5) 모노 float32, -1~1로 클리핑됨. 길이 = sample_rate * 0.5"""
    sample_rate: int
    """지금은 22050 (학습 ETL v1과 같음). 16kHz가 필요하면 모델 쪽에서 리샘플한다."""
    frame: np.ndarray
    """ffmpeg fps=2가 이 틱에 골랐을 프레임. uint8 (H, W, 3) RGB. 지금은 320x180 (가로세로비 유지, 최대)"""
    frame_time: float
    """고른 프레임의 실제 타임스탬프(초)"""


@dataclass
class SessionInfo:
    video_id: str
    duration: Optional[float]
    """영상 전체 길이(초). 라이브 등으로 모르면 None. relative_progress 같은 피처에 쓴다."""


@dataclass
class Score:
    t: float
    """점수를 매긴 틱의 격자 시각"""
    score: float
    """0~1"""
    alert: Optional[bool] = None
    """모델이 직접 피크 검출까지 했다면 True/False. None이면 확장이 score >= 기준으로 판단한다."""


class Session:
    def push(self, tick: Tick) -> List[Score]:
        """새 틱을 받고, 이번에 확정된 점수들을 돌려준다.

        미래 L틱을 보는 모델이면 t의 점수는 t+L*0.5 틱이 들어왔을 때 돌려주면 된다 (빈 리스트 반환 가능).
        """
        raise NotImplementedError


class Engine:
    """서버가 켜질 때 한 번 만들어진다. 무거운 모델 로딩은 여기서."""

    name: str = "engine"
    lookahead_ticks: int = 0
    """미래 몇 틱을 보는지 (점수가 그만큼 늦게 나온다). 확장의 선행 시간 계산에 쓴다."""
    default_threshold: float = 0.5

    def new_session(self, info: SessionInfo) -> Session:
        raise NotImplementedError
