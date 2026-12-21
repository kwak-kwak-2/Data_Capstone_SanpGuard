"""민재 학습 코드(번들의 src/)를 그대로 불러온다.

피처 계산 함수는 학습 때 쓴 것을 그대로 써야 점수가 같아진다. 그래서 다시 짜지 않고 import 한다.
번들 위치: 환경변수 SNAPGUARD_M4_BUNDLE, 없으면 server/bundle (git에 올리지 않음).
번들 구성: checkpoints/, models/, scalers_and_params/, contracts/, src/ (team_handoff_bundle + snapguard_handoff_v1)
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

BUNDLE = Path(os.environ.get("SNAPGUARD_M4_BUNDLE", Path(__file__).resolve().parent.parent / "bundle")).resolve()

if not (BUNDLE / "src" / "train_m4_ensemble.py").exists():
    raise SystemExit(
        f"M4 번들이 없습니다: {BUNDLE}\n"
        "민재 번들을 풀어 server/bundle/ 에 checkpoints, models, scalers_and_params, contracts, src 를 넣거나 "
        "SNAPGUARD_M4_BUNDLE 로 위치를 지정하세요."
    )

# extract_features.py 는 맨 위에서 yt_dlp / imageio_ffmpeg 를 import 한다 (다운로드용, 여기선 안 씀).
for _name in ("yt_dlp", "imageio_ffmpeg"):
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)

for _p in (str(BUNDLE), str(BUNDLE / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lightgbm  # noqa: E402,F401  (libomp 필요: brew install libomp)

import extract_features as ef  # noqa: E402  18D 기본 피처 (학습 ETL v1)
from src import preprocess as pre  # noqa: E402
from src import train_m1_lgbm as m1l  # noqa: E402
from src import train_m1_surprise as m1s  # noqa: E402
from src import train_m4_lgbm as m4l  # noqa: E402
from src import train_m4_ensemble as ens  # noqa: E402
from src import train_m4_final as m4f  # noqa: E402
from src import train_m3_surprise as m3s  # noqa: E402
from src.models.m4_final import M4FinalNet  # noqa: E402
from src.surprise import CausalSurpriseGRU  # noqa: E402

__all__ = [
    "BUNDLE", "ef", "pre", "m1l", "m1s", "m4l", "ens", "m4f", "m3s", "M4FinalNet", "CausalSurpriseGRU",
]
