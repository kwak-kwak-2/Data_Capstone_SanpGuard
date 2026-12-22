"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
import numpy as np
import pandas as pd
JCUT_PROXY_COL = "jcut_proxy_aud_drop_lead"
STEP_SEC = 0.5


def add_jcut_proxy_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Compute zero-download J-cut proxy feature within each video.

    Formula:
        jcut_proxy_aud_drop_lead(t) = relu(-ewma_diff_rms(t)) * visual_shock(t + 0.5s)

    Uses a 1-step (+0.5s) lookahead strictly inside the same video_id (within buffer B).
    The last frame of every video is padded with 0.0.
    """
    required = {"video_id", "timestamp_sec", "ewma_diff_rms", "visual_shock"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for J-cut proxy: {sorted(missing)}")

    out = df.copy()
    next_visual_shock = (
        out.groupby("video_id", sort=False)["visual_shock"].shift(-1).fillna(0.0)
    )
    aud_drop = np.maximum(0.0, -out["ewma_diff_rms"].to_numpy(dtype=np.float64))
    out[JCUT_PROXY_COL] = (aud_drop * next_visual_shock.to_numpy(dtype=np.float64)).astype(
        np.float64
    )
    return out
