"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import Any, Dict, List, Sequence
import numpy as np
import pandas as pd
from .preprocess import STEP_SEC
PRIMARY_TARGET_COL = "is_jumpscare_event"
AUX_TARGET_COL = "is_jumpscare_onset"


def build_video_sequences(
    df: pd.DataFrame,
    input_cols: Sequence[str],
    step_sec: float = STEP_SEC,
) -> List[Dict[str, Any]]:
    """Split a DataFrame into contiguous per-video sequence arrays.

    Any timestamp gap > step_sec (e.g. between disjoint train crops in the same video)
    starts a new contiguous segment so sequence models never stitch across time gaps.
    """
    sequences: List[Dict[str, Any]] = []
    cols = list(input_cols)

    for vid, grp in df.groupby("video_id", sort=False):
        times = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        X = grp[cols].to_numpy(dtype=np.float32)
        y_event = grp[PRIMARY_TARGET_COL].to_numpy(dtype=np.int64)
        y_onset = grp[AUX_TARGET_COL].to_numpy(dtype=np.int64)
        is_hn = (
            grp["is_hard_negative"].to_numpy(dtype=np.int8)
            if "is_hard_negative" in grp.columns
            else np.zeros(len(grp), dtype=np.int8)
        )

        if len(times) <= 1:
            split_points = np.array([], dtype=np.int64)
        else:
            dt = np.diff(times)
            split_points = np.flatnonzero(np.abs(dt - step_sec) > 1e-4) + 1

        starts = np.concatenate(([0], split_points))
        ends = np.concatenate((split_points, [len(times)]))

        for seg_idx, (s, e) in enumerate(zip(starts, ends)):
            sequences.append(
                {
                    "video_id": str(vid),
                    "segment_id": int(seg_idx),
                    "timestamps": times[s:e],
                    "X": X[s:e],
                    "y_event": y_event[s:e],
                    "y_onset": y_onset[s:e],
                    "is_hard_negative": is_hn[s:e],
                }
            )

    return sequences
