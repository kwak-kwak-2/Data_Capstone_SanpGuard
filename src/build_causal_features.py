"""Build Level 1 Strictly Causal Precursor & Interaction Features + Causal Target.

Reads `data/train_dataset_250.csv` (no raw media download needed) and produces
`data/train_dataset_250_causal.csv` with strictly causal (past + current only)
precursor, non-linear, cross-modal interaction features and `is_jumpscare_post`
([0.0s, +1.0s] causal post-onset target without pre-onset future leakage).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    add_level1_interactions,
    add_pre_silence_contrast,
    verify_dataframe_integrity,
)


def compute_silence_duration(rms_series: pd.Series, threshold: float = 0.025) -> np.ndarray:
    """Consecutive seconds where RMS stays below `threshold` (strictly causal)."""
    vals = rms_series.to_numpy()
    out = np.zeros(len(vals), dtype=np.float32)
    streak = 0.0
    for i, v in enumerate(vals):
        if v < threshold:
            streak += 0.5
        else:
            streak = 0.0
        out[i] = streak
    return out


def build_causal_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Add Level 1 strictly causal precursor features and causal post-onset target."""
    work = df.sort_values(["video_id", "timestamp_sec"]).reset_index(drop=True).copy()
    g = work.groupby("video_id", sort=False)

    # 1. Non-linear visual & motion magnitude + cross-modal simultaneous shock interactions
    add_level1_interactions(work)

    # 3. Level 1 Precursor features (100% causal: past + current only)
    # 3a. Consecutive low-volume silence duration (seconds)
    work["silence_duration_sec"] = (
        g["rms"].transform(lambda s: pd.Series(compute_silence_duration(s), index=s.index))
    )
    # 3b. Pitch/centroid riser over past 3s (6 frames) and 5s (10 frames)
    work["centroid_riser_3s"] = g["centroid_slope"].transform(
        lambda s: s.rolling(6, min_periods=1).sum()
    )
    work["centroid_riser_5s"] = g["centroid_slope"].transform(
        lambda s: s.rolling(10, min_periods=1).sum()
    )
    # 3c. Sustained sub-bass tension drone over past 3s
    work["sub_bass_sustained_3s"] = g["sub_bass_ratio"].transform(
        lambda s: s.rolling(6, min_periods=1).mean()
    )

    # 4. Pre-silence contrast against [-3.0s, -0.5s] (shift(1).rolling(6))
    add_pre_silence_contrast(work, g, mean_suffix="_mean_3s")

    # 5. Strictly causal post-onset target: [0.0s, +0.5s, +1.0s] = 1 (no pre-onset -1.0s/-0.5s leakage)
    on_s0 = g["is_jumpscare_onset"].shift(0).fillna(0)
    on_s1 = g["is_jumpscare_onset"].shift(1).fillna(0)
    on_s2 = g["is_jumpscare_onset"].shift(2).fillna(0)
    work["is_jumpscare_post"] = ((on_s0 + on_s1 + on_s2) > 0).astype(np.int32)

    return work


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    in_path = root / "data" / "train_dataset_250.csv"
    out_path = root / "data" / "train_dataset_250_causal.csv"

    df = pd.read_csv(in_path)
    out_df = build_causal_dataset(df)

    nan_cnt, inf_cnt = verify_dataframe_integrity(out_df)

    out_df.to_csv(out_path, index=False)
    elapsed = time.perf_counter() - t0
    print(f"Saved: {out_path}")
    print(f"Shape: {out_df.shape} (elapsed={elapsed:.2f}s)")
    print(f"NaN: {nan_cnt}, Inf: {inf_cnt}")
    print(
        f"Targets -> is_jumpscare={int(out_df['is_jumpscare'].sum())}, "
        f"is_jumpscare_post={int(out_df['is_jumpscare_post'].sum())}, "
        f"is_jumpscare_onset={int(out_df['is_jumpscare_onset'].sum())}"
    )


if __name__ == "__main__":
    main()
