"""Gate 1 Leakage-Free Lookahead Data Pipeline API for SnapGuard modelers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.preprocess import (
    BUFFER_SEC,
    DEFAULT_CLIP_RANGE,
    DEFAULT_CONTRACTS_DIR,
    DEFAULT_DATA_CSV,
    DEFAULT_FOLD_SPLITS_PATH,
    DEFAULT_PAST_STEPS,
    DEFAULT_WHITELIST_PATH,
    JCUT_PROXY_COL,
    MAX_FUTURE_STEPS,
    STEP_SEC,
    FoldPreprocessor,
    add_jcut_proxy_feature,
    load_fold_splits,
    load_whitelist,
)
from src.sampling import DEFAULT_TARGET_HN_SHARE, build_train_crops

PRIMARY_TARGET_COL = "is_jumpscare_event"
AUX_TARGET_COL = "is_jumpscare_onset"
TARGET_COLS: Tuple[str, str] = (PRIMARY_TARGET_COL, AUX_TARGET_COL)

_RAW_CACHE: Dict[Tuple[str, str], Tuple[pd.DataFrame, Dict[str, List[str]]]] = {}


def load_raw_dataset(
    csv_path: Path | str = DEFAULT_DATA_CSV,
    whitelist_path: Path | str = DEFAULT_WHITELIST_PATH,
    use_cache: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Load data/trainGPU_v2.csv by column NAME via feature_whitelist.json + J-cut proxy.

    Returns:
        (df, col_groups) where col_groups has keys:
        audio_cols (19), video_cols (11), cross_cols (13 = 12 + jcut_proxy),
        input_cols (43), log1p_cols (14), forbidden_target_cols (4), meta_id_cols (2).
    """
    cache_key = (str(Path(csv_path).resolve()), str(Path(whitelist_path).resolve()))
    if use_cache and cache_key in _RAW_CACHE:
        cached_df, cached_groups = _RAW_CACHE[cache_key]
        return cached_df.copy(), {k: list(v) for k, v in cached_groups.items()}

    wl = load_whitelist(whitelist_path)
    meta_id_cols = list(wl["meta_id_cols"])
    audio_cols = list(wl["audio_cols"])
    video_cols = list(wl["video_cols"])
    cross_meta_cols = list(wl["cross_meta_cols"])
    log1p_cols = list(wl["log1p_skew_cols"])
    forbidden_target_cols = list(wl["forbidden_target_cols"])

    base_input_cols = audio_cols + video_cols + cross_meta_cols
    cross_cols = cross_meta_cols + [JCUT_PROXY_COL]
    input_cols = audio_cols + video_cols + cross_cols

    # Strict assertion: zero forbidden target columns in inputs
    leaked = set(forbidden_target_cols).intersection(input_cols)
    if leaked:
        raise ValueError(f"Forbidden target columns found in input_cols: {sorted(leaked)}")

    required_csv_cols = meta_id_cols + base_input_cols + list(TARGET_COLS)
    df = pd.read_csv(csv_path, usecols=required_csv_cols)

    # Sort deterministically by video_id, timestamp_sec before per-video shift
    df = df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
    df = add_jcut_proxy_feature(df)

    # Select columns strictly by NAME (no positional iloc column slicing)
    ordered_cols = meta_id_cols + input_cols + list(TARGET_COLS)
    df = df[ordered_cols]

    col_groups: Dict[str, List[str]] = {
        "meta_id_cols": meta_id_cols,
        "audio_cols": audio_cols,
        "video_cols": video_cols,
        "cross_cols": cross_cols,
        "input_cols": input_cols,
        "log1p_cols": log1p_cols,
        "forbidden_target_cols": forbidden_target_cols,
    }
    if use_cache:
        _RAW_CACHE[cache_key] = (df.copy(), {k: list(v) for k, v in col_groups.items()})
    return df, col_groups


def get_fold(
    k: int,
    csv_path: Path | str = DEFAULT_DATA_CSV,
    whitelist_path: Path | str = DEFAULT_WHITELIST_PATH,
    fold_splits_path: Path | str = DEFAULT_FOLD_SPLITS_PATH,
    contracts_dir: Path | str = DEFAULT_CONTRACTS_DIR,
    write_spec: bool = True,
    target_hn_share: float = DEFAULT_TARGET_HN_SHARE,
    past_steps: int = DEFAULT_PAST_STEPS,
    future_steps: int = MAX_FUTURE_STEPS,
    clip_range: Tuple[float, float] = DEFAULT_CLIP_RANGE,
    use_cache: bool = True,
) -> Dict[str, Any]:
    """Build leakage-free preprocessed Train (cropped + HN) and Val (100% full) for fold k.

    Returns dict with keys:
        fold, train_df, val_df, input_cols, audio_cols, video_cols, cross_cols,
        log1p_cols, scaler, preprocessor, feature_spec, sampling_stats.
    """
    if future_steps < 0 or future_steps > MAX_FUTURE_STEPS:
        raise ValueError(
            f"future_steps={future_steps} exceeds buffer B={BUFFER_SEC}s "
            f"(max {MAX_FUTURE_STEPS} steps)"
        )

    splits = load_fold_splits(fold_splits_path)
    fold_entry = None
    for entry in splits["folds"]:
        if int(entry["fold"]) == int(k):
            fold_entry = entry
            break
    if fold_entry is None:
        raise ValueError(f"Fold {k} not found in {fold_splits_path}")

    train_vids = set(fold_entry["train_video_ids"])
    val_vids = set(fold_entry["val_video_ids"])
    overlap = train_vids.intersection(val_vids)
    if overlap:
        raise ValueError(f"Video leakage detected between train and val: {sorted(overlap)}")

    raw_df, col_groups = load_raw_dataset(
        csv_path=csv_path,
        whitelist_path=whitelist_path,
        use_cache=use_cache,
    )

    input_cols = col_groups["input_cols"]
    audio_cols = col_groups["audio_cols"]
    video_cols = col_groups["video_cols"]
    cross_cols = col_groups["cross_cols"]
    log1p_cols = col_groups["log1p_cols"]
    forbidden_target_cols = col_groups["forbidden_target_cols"]

    # Split strictly by video_id
    train_raw_df = raw_df.loc[raw_df["video_id"].isin(train_vids)].copy()
    val_raw_df = raw_df.loc[raw_df["video_id"].isin(val_vids)].copy().reset_index(drop=True)

    # Train ONLY: +-60s onset crops + 10-20% Hard-Negative 1-min crops
    train_crop_df, sampling_stats = build_train_crops(
        train_raw_df,
        target_hn_share=target_hn_share,
    )

    # Val: 100% full-video timelines preserved, NEVER cropped
    val_raw_df["is_hard_negative"] = np.zeros(len(val_raw_df), dtype=np.int8)

    # Fit scaler STRICTLY on fold k train crop frames; transform-only on Val
    preprocessor = FoldPreprocessor(
        input_cols=input_cols,
        log1p_cols=log1p_cols,
        clip_range=clip_range,
        forbidden_target_cols=forbidden_target_cols,
    )
    train_df = preprocessor.fit_transform(train_crop_df)
    val_df = preprocessor.transform(val_raw_df)

    if write_spec:
        spec_path = Path(contracts_dir) / f"feature_spec_fold{int(k)}.json"
        feature_spec = preprocessor.save_feature_spec(
            output_path=spec_path,
            fold=int(k),
            audio_cols=audio_cols,
            video_cols=video_cols,
            cross_cols=cross_cols,
            past_steps=past_steps,
            future_steps=future_steps,
            buffer_sec=BUFFER_SEC,
        )
    else:
        feature_spec = preprocessor.to_feature_spec(
            fold=int(k),
            audio_cols=audio_cols,
            video_cols=video_cols,
            cross_cols=cross_cols,
            past_steps=past_steps,
            future_steps=future_steps,
            buffer_sec=BUFFER_SEC,
        )

    return {
        "fold": int(k),
        "train_df": train_df,
        "val_df": val_df,
        "input_cols": input_cols,
        "audio_cols": audio_cols,
        "video_cols": video_cols,
        "cross_cols": cross_cols,
        "log1p_cols": log1p_cols,
        "scaler": preprocessor.scaler,
        "preprocessor": preprocessor,
        "feature_spec": feature_spec,
        "sampling_stats": sampling_stats,
    }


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


def build_lookahead_windows(
    df: pd.DataFrame,
    input_cols: Sequence[str],
    past_steps: int = DEFAULT_PAST_STEPS,
    future_steps: int = MAX_FUTURE_STEPS,
    stride: int = 1,
    pad_mode: str = "edge",
) -> Dict[str, np.ndarray]:
    """Build per-frame lookahead sliding windows [t - P, ..., t, ..., t + F].

    Enforces 0 <= future_steps <= 8 (4.0s buffer B). Never crosses video_id or
    contiguous crop-segment boundaries.

    Returns dict with keys:
        X: float32 array of shape (N, past_steps + 1 + future_steps, len(input_cols))
        y_event: int64 array of shape (N,)
        y_onset: int64 array of shape (N,)
        is_hard_negative: int8 array of shape (N,)
        video_id: object/str array of shape (N,)
        timestamp_sec: float64 array of shape (N,)
    """
    if past_steps < 0:
        raise ValueError(f"past_steps must be >= 0, got {past_steps}")
    if future_steps < 0 or future_steps > MAX_FUTURE_STEPS:
        raise ValueError(
            f"future_steps={future_steps} violates buffer B={BUFFER_SEC}s "
            f"(allowed: 0..{MAX_FUTURE_STEPS})"
        )
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if pad_mode not in {"edge", "zero"}:
        raise ValueError(f"Unsupported pad_mode='{pad_mode}'; choose 'edge' or 'zero'")

    sequences = build_video_sequences(df, input_cols=input_cols)
    win_len = past_steps + 1 + future_steps
    feat_dim = len(input_cols)

    x_chunks: List[np.ndarray] = []
    y_ev_chunks: List[np.ndarray] = []
    y_on_chunks: List[np.ndarray] = []
    hn_chunks: List[np.ndarray] = []
    vid_chunks: List[np.ndarray] = []
    ts_chunks: List[np.ndarray] = []

    for seg in sequences:
        X_seg = seg["X"]
        T = X_seg.shape[0]
        if T == 0:
            continue

        if pad_mode == "edge":
            X_pad = np.pad(X_seg, ((past_steps, future_steps), (0, 0)), mode="edge")
        else:
            X_pad = np.pad(
                X_seg,
                ((past_steps, future_steps), (0, 0)),
                mode="constant",
                constant_values=0.0,
            )

        # Zero-copy strided view then slice by stride and copy to contiguous float32
        windows = np.lib.stride_tricks.sliding_window_view(X_pad, window_shape=win_len, axis=0)
        # sliding_window_view shape is (T, feat_dim, win_len) -> transpose to (T, win_len, feat_dim)
        windows = np.swapaxes(windows, 1, 2)[::stride].copy()

        x_chunks.append(windows)
        y_ev_chunks.append(seg["y_event"][::stride])
        y_on_chunks.append(seg["y_onset"][::stride])
        hn_chunks.append(seg["is_hard_negative"][::stride])
        vid_chunks.append(np.full(windows.shape[0], seg["video_id"], dtype=object))
        ts_chunks.append(seg["timestamps"][::stride])

    if not x_chunks:
        return {
            "X": np.empty((0, win_len, feat_dim), dtype=np.float32),
            "y_event": np.empty((0,), dtype=np.int64),
            "y_onset": np.empty((0,), dtype=np.int64),
            "is_hard_negative": np.empty((0,), dtype=np.int8),
            "video_id": np.empty((0,), dtype=object),
            "timestamp_sec": np.empty((0,), dtype=np.float64),
        }

    return {
        "X": np.concatenate(x_chunks, axis=0),
        "y_event": np.concatenate(y_ev_chunks, axis=0),
        "y_onset": np.concatenate(y_on_chunks, axis=0),
        "is_hard_negative": np.concatenate(hn_chunks, axis=0),
        "video_id": np.concatenate(vid_chunks, axis=0),
        "timestamp_sec": np.concatenate(ts_chunks, axis=0),
    }


def generate_all_fold_specs(
    contracts_dir: Path | str = DEFAULT_CONTRACTS_DIR,
    target_hn_share: float = DEFAULT_TARGET_HN_SHARE,
) -> List[Dict[str, Any]]:
    """Generate contracts/feature_spec_fold{0..4}.json and return per-fold summaries."""
    summaries: List[Dict[str, Any]] = []
    for k in range(5):
        fold_data = get_fold(
            k=k,
            contracts_dir=contracts_dir,
            write_spec=True,
            target_hn_share=target_hn_share,
        )
        stats = fold_data["sampling_stats"]
        summaries.append(
            {
                "fold": k,
                "train_crop_frames": stats["n_train_crop_frames"],
                "train_raw_frames": stats["n_train_raw_frames"],
                "train_crop_ratio": stats["train_crop_ratio"],
                "hn_share": stats["hn_share"],
                "val_frames": len(fold_data["val_df"]),
            }
        )
    return summaries


if __name__ == "__main__":
    results = generate_all_fold_specs()
    for r in results:
        print(
            f"Fold {r['fold']}: train_crop={r['train_crop_frames']}/{r['train_raw_frames']} "
            f"({r['train_crop_ratio']:.4f}), hn_share={r['hn_share']:.4f}, "
            f"val_frames={r['val_frames']}"
        )
