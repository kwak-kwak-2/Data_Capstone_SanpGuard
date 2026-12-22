"""M4의 피처 정의와 신경망 모듈을 불러온다."""
from __future__ import annotations

import os
from pathlib import Path

import lightgbm  # noqa: F401  torch보다 먼저 로드
from m4_runtime.src import extract_features as ef
from m4_runtime.src import preprocess as pre
from m4_runtime.src import train_m1_lgbm as m1l
from m4_runtime.src import train_m1_surprise as m1s
from m4_runtime.src import train_m4_lgbm as m4l
from m4_runtime.src import train_m4_ensemble as ens
from m4_runtime.src import train_m4_final as m4f
from m4_runtime.src import train_m3_surprise as m3s
from m4_runtime.src.models.m4_final import M4FinalNet
from m4_runtime.src.surprise import CausalSurpriseGRU

BUNDLE = Path(os.environ.get("SNAPGUARD_M4_BUNDLE", Path(__file__).resolve().parent.parent / "m4_runtime")).resolve()

__all__ = [
    "BUNDLE", "ef", "pre", "m1l", "m1s", "m4l", "ens", "m4f", "m3s", "M4FinalNet", "CausalSurpriseGRU",
]
