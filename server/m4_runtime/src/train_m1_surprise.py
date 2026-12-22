"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pandas as pd
from .dataset_lookahead import build_video_sequences
from .train_m1_lgbm import CONTRAST_COLS as BASE_CONTRAST_COLS, LAG_LEAD_COLS as BASE_LAG_LEAD_COLS, ROLLING_COLS as BASE_ROLLING_COLS, _rolling_future_stats, _rolling_past_stats, _shift_segment
SURPRISE_COLS: Tuple[str, ...] = (
    "surprise_aud",
    "surprise_vis",
    "surprise_joint",
)
LAG_LEAD_COLS: Tuple[str, ...] = BASE_LAG_LEAD_COLS + SURPRISE_COLS
ROLLING_COLS: Tuple[str, ...] = BASE_ROLLING_COLS + SURPRISE_COLS
CONTRAST_COLS: Tuple[str, ...] = BASE_CONTRAST_COLS + SURPRISE_COLS


def build_surprise_temporal_feature_names(base_cols: Sequence[str]) -> List[str]:
    """Return deterministic ordered list of 46D base + bounded temporal feature names."""
    names: List[str] = list(base_cols)
    for col in LAG_LEAD_COLS:
        for k in (1, 2, 4):
            names.append(f"{col}_lag{k}")
        for k in (1, 2, 4, 6, 8):
            names.append(f"{col}_lead{k}")
    for col in ROLLING_COLS:
        names.extend(
            [
                f"{col}_past6_mean",
                f"{col}_past6_max",
                f"{col}_past12_mean",
                f"{col}_past12_std",
                f"{col}_fut3_mean",
                f"{col}_fut3_max",
                f"{col}_fut8_mean",
                f"{col}_fut8_max",
            ]
        )
    for col in CONTRAST_COLS:
        names.extend(
            [
                f"{col}_cur_minus_past6",
                f"{col}_fut3max_minus_past6",
                f"{col}_fut3max_minus_fut8mean",
            ]
        )
    return names


def build_surprise_temporal_features(
    df: pd.DataFrame,
    base_cols: Sequence[str],
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Build 46D + causal/lookahead rolling stats (future <= 8 steps) per contiguous segment."""
    col_to_idx = {c: i for i, c in enumerate(base_cols)}
    for c in set(LAG_LEAD_COLS) | set(ROLLING_COLS) | set(CONTRAST_COLS):
        if c not in col_to_idx:
            raise KeyError(f"Required column '{c}' missing from base_cols")

    feat_names = build_surprise_temporal_feature_names(base_cols)
    sequences = build_video_sequences(df, input_cols=base_cols)

    x_blocks: List[np.ndarray] = []
    y_ev_blocks: List[np.ndarray] = []
    y_on_blocks: List[np.ndarray] = []
    hn_blocks: List[np.ndarray] = []
    vid_blocks: List[np.ndarray] = []
    ts_blocks: List[np.ndarray] = []

    for seg in sequences:
        X_base = seg["X"]
        T = X_base.shape[0]
        if T == 0:
            continue

        extras: List[np.ndarray] = [X_base]
        past6_mean_cache: Dict[str, np.ndarray] = {}
        fut3_max_cache: Dict[str, np.ndarray] = {}
        fut8_mean_cache: Dict[str, np.ndarray] = {}

        for col in LAG_LEAD_COLS:
            arr = X_base[:, col_to_idx[col]]
            for k in (1, 2, 4):
                extras.append(_shift_segment(arr, k)[:, None])
            for k in (1, 2, 4, 6, 8):
                extras.append(_shift_segment(arr, -k)[:, None])

        for col in ROLLING_COLS:
            arr = X_base[:, col_to_idx[col]]
            p6_mean, p6_max, _ = _rolling_past_stats(arr, window=6)
            p12_mean, _, p12_std = _rolling_past_stats(arr, window=12)
            f3_mean, f3_max = _rolling_future_stats(arr, horizon=3)
            f8_mean, f8_max = _rolling_future_stats(arr, horizon=8)

            past6_mean_cache[col] = p6_mean
            fut3_max_cache[col] = f3_max
            fut8_mean_cache[col] = f8_mean

            extras.extend(
                [
                    p6_mean[:, None],
                    p6_max[:, None],
                    p12_mean[:, None],
                    p12_std[:, None],
                    f3_mean[:, None],
                    f3_max[:, None],
                    f8_mean[:, None],
                    f8_max[:, None],
                ]
            )

        for col in CONTRAST_COLS:
            arr = X_base[:, col_to_idx[col]]
            extras.extend(
                [
                    (arr - past6_mean_cache[col])[:, None],
                    (fut3_max_cache[col] - past6_mean_cache[col])[:, None],
                    (fut3_max_cache[col] - fut8_mean_cache[col])[:, None],
                ]
            )

        X_seg_full = np.concatenate(extras, axis=1).astype(np.float32, copy=False)
        x_blocks.append(X_seg_full)
        y_ev_blocks.append(seg["y_event"])
        y_on_blocks.append(seg["y_onset"])
        hn_blocks.append(seg["is_hard_negative"])
        vid_blocks.append(np.full(T, seg["video_id"], dtype=object))
        ts_blocks.append(seg["timestamps"])

    X_all = np.concatenate(x_blocks, axis=0)
    if not np.isfinite(X_all).all():
        raise ValueError("Non-finite values detected in M1_Surprise temporal features")

    meta = {
        "y_event": np.concatenate(y_ev_blocks, axis=0),
        "y_onset": np.concatenate(y_on_blocks, axis=0),
        "is_hard_negative": np.concatenate(hn_blocks, axis=0),
        "video_id": np.concatenate(vid_blocks, axis=0),
        "timestamp_sec": np.concatenate(ts_blocks, axis=0),
    }
    return X_all, feat_names, meta
