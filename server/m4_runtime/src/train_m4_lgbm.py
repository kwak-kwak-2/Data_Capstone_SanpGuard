"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import List, Sequence, Tuple
import numpy as np
from .train_m1_lgbm import _rolling_future_stats, _rolling_past_stats, _shift_segment
PCA_DIM = 32
AUDIO_SEMANTIC_COLS: Tuple[str, ...] = (
    "vad_speech_prob",
    "time_since_last_speech_sec",
    "jcut_aud_drop_before_cut",
    "jcut_aud_surge_before_cut",
    "yamnet_speech",
    "yamnet_whisper",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "yamnet_breathing",
    "yamnet_heartbeat",
    "yamnet_footsteps",
    "yamnet_door",
    "yamnet_creak",
    "yamnet_growl_groan",
    "yamnet_explosion",
)
AUDIO_TEMPORAL_COLS: Tuple[str, ...] = (
    "vad_speech_prob",
    "time_since_last_speech_sec",
    "jcut_aud_drop_before_cut",
    "jcut_aud_surge_before_cut",
    "yamnet_speech",
    "yamnet_whisper",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "yamnet_heartbeat",
    "yamnet_door",
    "yamnet_growl_groan",
    "yamnet_explosion",
)
VIDEO_SEMANTIC_COLS: Tuple[str, ...] = (
    "flow_radial_div",
    "is_shot_cut",
    "shot_duration_sec",
    "num_faces",
    "face_center_offset",
    "max_face_area_ratio",
)


def _segment_bounds(vids: np.ndarray, ts: np.ndarray) -> List[Tuple[int, int]]:
    n = len(vids)
    if n == 0:
        return []
    starts = [0]
    for i in range(1, n):
        if vids[i] != vids[i - 1] or abs((ts[i] - ts[i - 1]) - 0.5) > 1e-4:
            starts.append(i)
    ends = starts[1:] + [n]
    return list(zip(starts, ends))


def build_semantic_temporal_block(
    vids: np.ndarray,
    ts: np.ndarray,
    mat: np.ndarray,
    col_names: Sequence[str],
    temporal_subset: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build raw semantic cols + bounded causal/lookahead stats (future <= 8 steps)."""
    col_to_idx = {c: i for i, c in enumerate(col_names)}
    bounds = _segment_bounds(vids, ts)

    extra_names: List[str] = []
    for c in temporal_subset:
        extra_names.extend(
            [
                f"{c}_lead1",
                f"{c}_lead2",
                f"{c}_past6_mean",
                f"{c}_past6_max",
                f"{c}_fut3_max",
                f"{c}_fut8_mean",
                f"{c}_fut3max_minus_past6",
            ]
        )

    n = mat.shape[0]
    extra_mat = np.empty((n, len(extra_names)), dtype=np.float32)

    for s, e in bounds:
        ptr = 0
        for c in temporal_subset:
            arr = mat[s:e, col_to_idx[c]]
            l1 = _shift_segment(arr, -1)
            l2 = _shift_segment(arr, -2)
            p6_mean, p6_max, _ = _rolling_past_stats(arr, window=6)
            _, f3_max = _rolling_future_stats(arr, horizon=3)
            f8_mean, _ = _rolling_future_stats(arr, horizon=8)

            extra_mat[s:e, ptr] = l1
            extra_mat[s:e, ptr + 1] = l2
            extra_mat[s:e, ptr + 2] = p6_mean
            extra_mat[s:e, ptr + 3] = p6_max
            extra_mat[s:e, ptr + 4] = f3_max
            extra_mat[s:e, ptr + 5] = f8_mean
            extra_mat[s:e, ptr + 6] = f3_max - p6_mean
            ptr += 7

    full_mat = np.concatenate([mat, extra_mat], axis=1).astype(np.float32, copy=False)
    full_names = list(col_names) + extra_names
    return full_mat, full_names


def build_pca_shift_features(
    vids: np.ndarray,
    ts: np.ndarray,
    pca_mat: np.ndarray,
    prefix: str,
) -> Tuple[np.ndarray, List[str]]:
    """Compute bounded semantic-jump norms ||z(t) - z(t-1)|| and ||z(t+1) - z(t)|| inside buffer B."""
    n = pca_mat.shape[0]
    bounds = _segment_bounds(vids, ts)
    out = np.empty((n, 4), dtype=np.float32)

    for s, e in bounds:
        seg = pca_mat[s:e]
        T = seg.shape[0]
        if T <= 1:
            out[s:e] = 0.0
            continue

        # Causal step change ||z(t) - z(t-1)||_2
        lag1_norm = np.zeros(T, dtype=np.float32)
        lag1_norm[1:] = np.linalg.norm(seg[1:] - seg[:-1], axis=1)

        # +0.5s lookahead step change ||z(t+1) - z(t)||_2 (inside buffer B)
        lead1_norm = np.zeros(T, dtype=np.float32)
        lead1_norm[:-1] = lag1_norm[1:]

        # Past 3s mean and future 1.5s max of semantic shift (<= 3 <= 8 future steps)
        p6_mean, _, _ = _rolling_past_stats(lag1_norm, window=6)
        _, f3_max = _rolling_future_stats(lead1_norm, horizon=3)

        out[s:e, 0] = lag1_norm
        out[s:e, 1] = lead1_norm
        out[s:e, 2] = f3_max
        out[s:e, 3] = f3_max - p6_mean

    names = [
        f"{prefix}_shift_lag1",
        f"{prefix}_shift_lead1",
        f"{prefix}_shift_fut3max",
        f"{prefix}_shift_contrast",
    ]
    return out, names
