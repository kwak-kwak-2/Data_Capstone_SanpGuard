"""Leakage-free training crop and Hard-Negative (HN) sampling for SnapGuard."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

ONSET_CROP_HALF_WINDOW_SEC = float(os.environ.get("SNAPGUARD_ONSET_HALF_WIN_SEC", "60.0"))
HN_CROP_HALF_WINDOW_SEC = 30.0  # 1-minute (60s) block: [t_peak - 30s, t_peak + 30s]
HN_NMS_SEC = 6.0  # 12 steps at 2 FPS
HN_SHOCK_COLS: Tuple[str, ...] = (
    "rms_surge",
    "hf_scream",
    "visual_shock",
    "abs_darkness_deriv",
)
DEFAULT_TARGET_HN_SHARE = 0.15
MIN_HN_SHARE = 0.10
MAX_HN_SHARE = 0.20


def compute_composite_shock_z(
    train_df: pd.DataFrame,
    shock_cols: Sequence[str] = HN_SHOCK_COLS,
) -> np.ndarray:
    """Compute composite shock score as sum of train-only z-scores.

    Statistics (mean, std) are computed strictly on train_df (zero Val leakage).
    """
    total_z = np.zeros(len(train_df), dtype=np.float64)
    for col in shock_cols:
        if col not in train_df.columns:
            raise KeyError(f"Missing shock column '{col}' for HN peak ranking")
        vals = train_df[col].to_numpy(dtype=np.float64)
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        if std < 1e-8:
            std = 1.0
        total_z += (vals - mean) / std
    return total_z


def _nms_peaks_for_video(
    timestamps: np.ndarray,
    scores: np.ndarray,
    candidate_mask: np.ndarray,
    nms_sec: float = HN_NMS_SEC,
) -> List[Tuple[float, float]]:
    """Greedy 1D non-maximum suppression within a single video.

    Returns list of (score, peak_timestamp_sec) sorted by descending score.
    """
    cand_indices = np.flatnonzero(candidate_mask)
    if cand_indices.size == 0:
        return []

    cand_scores = scores[cand_indices]
    cand_times = timestamps[cand_indices]
    order = np.argsort(-cand_scores, kind="mergesort")

    selected: List[Tuple[float, float]] = []
    selected_times: List[float] = []

    for pos in order:
        t = float(cand_times[pos])
        if any(abs(t - st) < nms_sec - 1e-9 for st in selected_times):
            continue
        selected_times.append(t)
        selected.append((float(cand_scores[pos]), t))

    return selected


def build_train_crops(
    train_raw_df: pd.DataFrame,
    onset_half_window_sec: float = ONSET_CROP_HALF_WINDOW_SEC,
    hn_half_window_sec: float = HN_CROP_HALF_WINDOW_SEC,
    hn_nms_sec: float = HN_NMS_SEC,
    target_hn_share: float = DEFAULT_TARGET_HN_SHARE,
    min_hn_share: float = MIN_HN_SHARE,
    max_hn_share: float = MAX_HN_SHARE,
    shock_cols: Sequence[str] = HN_SHOCK_COLS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build train-only +-60s onset crops + 10-20% Hard-Negative 1-min crops.

    Rules enforced:
    - Operates strictly on train_raw_df (Val videos are never passed here).
    - Around each onset (is_jumpscare_onset == 1), includes [t - 60s, t + 60s];
      overlapping onset crops within the same video are merged via boolean union.
    - Hard-Negative peaks are ranked by composite shock z-score (train-only stats)
      with 6.0s NMS per video, strictly outside +-60s of any onset (or in zero-JS videos).
    - Adds 1-min crops ([t_peak - 30s, t_peak + 30s], excluding onset-crop frames)
      until HN share reaches target_hn_share (strictly within [min_hn_share, max_hn_share]).
    - Tags every returned row with int column `is_hard_negative` (0 or 1).
    """
    if train_raw_df.empty:
        raise ValueError("train_raw_df is empty")
    if not (min_hn_share <= target_hn_share <= max_hn_share):
        raise ValueError("target_hn_share must lie within [min_hn_share, max_hn_share]")

    df = train_raw_df.reset_index(drop=True)
    n_rows = len(df)
    composite_z = compute_composite_shock_z(df, shock_cols=shock_cols)

    in_onset_crop = np.zeros(n_rows, dtype=bool)
    in_hn_crop = np.zeros(n_rows, dtype=bool)

    # Pre-index row slices per video for fast vectorized masking
    video_slices: Dict[str, Tuple[np.ndarray, np.ndarray, bool]] = {}
    ranked_peaks: List[Tuple[float, str, float]] = []

    for vid, grp in df.groupby("video_id", sort=False):
        idx = grp.index.to_numpy(dtype=np.int64)
        times = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        onsets = grp["is_jumpscare_onset"].to_numpy(dtype=np.int64)
        onset_times = times[onsets == 1]
        is_zero_js = onset_times.size == 0

        if not is_zero_js:
            # Union of [t_onset - 60s, t_onset + 60s] merges overlapping crops per video
            dist = np.abs(times[:, None] - onset_times[None, :])
            vid_onset_mask = np.any(dist <= onset_half_window_sec + 1e-9, axis=1)
            in_onset_crop[idx] = vid_onset_mask
        else:
            vid_onset_mask = np.zeros(times.shape[0], dtype=bool)

        video_slices[str(vid)] = (idx, times, is_zero_js)

        # Candidate HN peaks: outside +-60s of any onset (or anywhere in zero-JS videos)
        cand_mask = ~vid_onset_mask
        vid_peaks = _nms_peaks_for_video(
            timestamps=times,
            scores=composite_z[idx],
            candidate_mask=cand_mask,
            nms_sec=hn_nms_sec,
        )
        for score, t_peak in vid_peaks:
            ranked_peaks.append((score, str(vid), t_peak))

    n_onset_crop = int(in_onset_crop.sum())
    if n_onset_crop == 0:
        raise ValueError("No onset crop frames found in train_raw_df")

    # Sort all train-fold candidate HN peaks globally by descending composite shock score
    # Tie-break deterministically by (video_id, t_peak)
    ranked_peaks.sort(key=lambda item: (-item[0], item[1], item[2]))

    target_hn_frames = int(round(n_onset_crop * target_hn_share / (1.0 - target_hn_share)))
    max_hn_frames = int(np.floor(n_onset_crop * max_hn_share / (1.0 - max_hn_share)))

    n_hn_frames = 0
    n_hn_peaks_used = 0
    n_hn_from_zero_js_peaks = 0

    for _score, vid, t_peak in ranked_peaks:
        if n_hn_frames >= target_hn_frames:
            break

        idx, times, is_zero_js = video_slices[vid]
        win_mask = np.abs(times - t_peak) <= hn_half_window_sec + 1e-9
        new_global_idx = idx[win_mask]
        # Exclude any frame already in onset crop or already selected as HN
        valid_new = new_global_idx[~in_onset_crop[new_global_idx] & ~in_hn_crop[new_global_idx]]
        if valid_new.size == 0:
            continue

        # Never overshoot max_hn_share
        if n_hn_frames + valid_new.size > max_hn_frames:
            # If we are already >= min_hn_share, stop cleanly; otherwise trim this crop
            current_share = n_hn_frames / float(n_onset_crop + n_hn_frames)
            if current_share >= min_hn_share:
                break
            remaining = max_hn_frames - n_hn_frames
            if remaining <= 0:
                break
            valid_new = valid_new[:remaining]

        in_hn_crop[valid_new] = True
        n_hn_frames += int(valid_new.size)
        n_hn_peaks_used += 1
        if is_zero_js:
            n_hn_from_zero_js_peaks += 1

    keep_mask = in_onset_crop | in_hn_crop
    out_df = df.loc[keep_mask].copy()
    out_df["is_hard_negative"] = in_hn_crop[keep_mask].astype(np.int8)
    out_df = out_df.reset_index(drop=True)

    n_train_crop = len(out_df)
    hn_share = float(n_hn_frames) / float(n_train_crop) if n_train_crop > 0 else 0.0
    if not (min_hn_share <= hn_share <= max_hn_share):
        raise RuntimeError(
            f"Hard-Negative share {hn_share:.4f} outside required [{min_hn_share}, {max_hn_share}]"
        )

    # Count HN frames originating from zero-JS videos
    zero_js_vids = {v for v, (_i, _t, is_z) in video_slices.items() if is_z}
    n_hn_zero_js_frames = int(
        ((out_df["is_hard_negative"] == 1) & (out_df["video_id"].isin(zero_js_vids))).sum()
    )

    stats: Dict[str, Any] = {
        "n_train_raw_frames": int(n_rows),
        "n_onset_crop_frames": int(n_onset_crop),
        "n_hn_crop_frames": int(n_hn_frames),
        "n_train_crop_frames": int(n_train_crop),
        "train_crop_ratio": float(n_train_crop) / float(n_rows),
        "hn_share": float(hn_share),
        "n_hn_peaks_used": int(n_hn_peaks_used),
        "n_hn_peaks_from_zero_js": int(n_hn_from_zero_js_peaks),
        "n_hn_frames_from_zero_js": int(n_hn_zero_js_frames),
    }
    return out_df, stats
