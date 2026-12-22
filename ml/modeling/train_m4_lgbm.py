"""Gate 5: M4_LGBM — 250-Video Full Semantic Feature Comparison & Final GBDT.

Compares two online semantic feature tiers across all 250 videos (284,081 frames)
under the locked 5-fold StratifiedGroupKFold protocol:
  1) AudioOnly : 43D physical + Surprise 3D + Silero VAD 2D + YAMNet 12 classes
                 + J-Cut 2D + YAMNet Train-fold PCA 32D + bounded temporal stats (<= 8 future steps)
  2) Full      : AudioOnly + OpenCV 3D + Haar Face 3D + MobileNetV3 Train-fold PCA 32D
                 + bounded temporal stats (<= 8 future steps)

Strict anti-leakage rules (SWARM_CONTRACT.md):
- Columns selected strictly by NAME (no positional iloc slicing).
- ZERO `contracts/concept_targets.parquet` or OpenCLIP/text inputs.
- For every fold k, `log1p/RobustScaler` (Surprise) and `StandardScaler + PCA(32)`
  (YAMNet / MNv3) are fit STRICTLY on fold k Train crop frames and transform-only on Val.
- All merges are `(video_id, timestamp_sec)` left-merges with 0 NaNs/Infs asserted.
- Internal train-only early stopping (Val fold k never touched during training).
- Post-processing (EMA + scipy.signal.find_peaks, distance 12-16) tuned strictly via
  Nested-CV on the other 4 folds (`src.postprocess.tune_postprocess_nested_cv`).
- Saves winning tier OOF to `contracts/oof_predictions_m4_lgbm.parquet` (`model="M4_LGBM"`)
  and full comparison to `outputs/m4_lgbm/metrics.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.dataset_lookahead import get_fold
from src.eval_events import benchmark_cpu_latency, save_oof_parquet
from src.postprocess import tune_postprocess_nested_cv
from src.train_m1_lgbm import (
    MAX_FUTURE_STEPS,
    SEED,
    _rolling_future_stats,
    _rolling_past_stats,
    _shift_segment,
    _sigmoid,
    make_lgbm_focal_hn_objective,
    make_lgbm_pr_auc_eval,
    split_internal_train_val,
)
from src.train_m1_surprise import (
    SURPRISE_COLS,
    build_surprise_temporal_features,
    merge_and_scale_surprise,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SEMANTIC_CSV_PATH = PROJECT_ROOT / "data" / "trainGPU_v2_semantic.csv"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "precursor_features" / "embeddings"
CONTRACTS_DIR = PROJECT_ROOT / "contracts"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "m4_lgbm"
OOF_PATH = CONTRACTS_DIR / "oof_predictions_m4_lgbm.parquet"
MODEL_NAME = "M4_LGBM"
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

FORBIDDEN_PREFIXES: Tuple[str, ...] = ("concept_", "clip_", "openclip_")

# EXP-03: core_60d pruned feature profile (74D total with PCA_DIM=16, zero Surprise GRU dependency)
# Removes |r|>0.80 multicollinear duplicates (flow_mag, ewma_diff_rms, hf_ratio, bass_punch,
# sub_bass_sustained_3s, pre_darkness_mean_3s, pre_rms_mean_3s, pre_vshock_mean_3s,
# centroid_riser_5s, abs_flow_deriv) while preserving the Protected Visual Group.
CORE_PHYSICAL_COLS: Tuple[str, ...] = (
    # Audio (10D; removes |r|>0.80 duplicates: ewma_diff_rms, hf_ratio, bass_punch, sub_bass_sustained_3s, pre_rms_mean_3s)
    "rms",
    "rms_surge",
    "rms_deriv",
    "attack_accel",
    "sub_bass_ratio",
    "hf_scream",
    "spectral_flux",
    "centroid_slope",
    "contrast_rms",
    "time_since_last_shock_peak",
    # Video + Cross-Modal (6D; Protected Visual Group: visual_shock, abs_darkness_deriv)
    "visual_shock",
    "abs_darkness_deriv",
    "flow_deriv",
    "darkness",
    "contrast_vshock",
    "av_flash_scream",
)

CORE_IMPACT_TEMPORAL_COLS: Tuple[str, ...] = (
    "rms_surge",
    "hf_scream",
    "visual_shock",
    "abs_darkness_deriv",
    "av_flash_scream",
)

CORE_AUDIO_SEMANTIC_COLS: Tuple[str, ...] = (
    "vad_speech_prob",
    "jcut_aud_drop_before_cut",
    "jcut_aud_surge_before_cut",
    "yamnet_speech",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "yamnet_explosion",
)

CORE_AUDIO_TEMPORAL_COLS: Tuple[str, ...] = (
    "yamnet_scream",
    "yamnet_explosion",
    "yamnet_silence",
)

CORE_VIDEO_SEMANTIC_COLS: Tuple[str, ...] = (
    # Protected Visual Group (MUST KEEP)
    "flow_radial_div",
    "is_shot_cut",
    "shot_duration_sec",
    "max_face_area_ratio",
)


def build_core_physical_block(
    df: pd.DataFrame,
    phys_cols: Sequence[str] = CORE_PHYSICAL_COLS,
    impact_cols: Sequence[str] = CORE_IMPACT_TEMPORAL_COLS,
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Build compact core physical + bounded impact contrast features (28D) without Surprise GRU."""
    ordered = df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
    vids = ordered["video_id"].astype(str).to_numpy()
    ts = ordered["timestamp_sec"].to_numpy(dtype=np.float64)
    bounds = _segment_bounds(vids, ts)

    # Ensure all requested columns exist (compute av_flash_scream if absent)
    raw_list = []
    used_phys = []
    for c in phys_cols:
        if c in ordered.columns:
            raw_list.append(ordered[c].to_numpy(dtype=np.float32))
            used_phys.append(c)
    raw_mat = np.stack(raw_list, axis=1).astype(np.float32, copy=False)
    col_to_idx = {c: i for i, c in enumerate(used_phys)}
    used_impact = [c for c in impact_cols if c in col_to_idx]

    extra_names: List[str] = []
    for c in used_impact:
        extra_names.extend([f"{c}_past6_max", f"{c}_fut3_max", f"{c}_fut3max_minus_past6"])

    extra_mat = np.empty((len(ordered), len(extra_names)), dtype=np.float32)
    for s, e in bounds:
        ptr = 0
        for c in used_impact:
            arr = raw_mat[s:e, col_to_idx[c]]
            p6_mean, p6_max, _ = _rolling_past_stats(arr, window=6)
            _, f3_max = _rolling_future_stats(arr, horizon=3)
            extra_mat[s:e, ptr] = p6_max
            extra_mat[s:e, ptr + 1] = f3_max
            extra_mat[s:e, ptr + 2] = f3_max - p6_mean
            ptr += 3

    X = np.concatenate([raw_mat, extra_mat], axis=1).astype(np.float32, copy=False)
    names = list(used_phys) + extra_names
    meta = {
        "video_id": vids,
        "timestamp_sec": ts,
        "y_event": ordered["is_jumpscare_event"].to_numpy(dtype=np.int64),
        "y_onset": ordered["is_jumpscare_onset"].to_numpy(dtype=np.int64),
        "is_hard_negative": (
            ordered["is_hard_negative"].to_numpy(dtype=np.int64)
            if "is_hard_negative" in ordered.columns
            else np.zeros(len(ordered), dtype=np.int64)
        ),
    }
    return X, names, meta


def build_core_audio_sem_deltas(
    vids: np.ndarray,
    ts: np.ndarray,
    aud_mat: np.ndarray,
    aud_cols: Sequence[str],
    temporal_cols: Sequence[str] = CORE_AUDIO_TEMPORAL_COLS,
) -> Tuple[np.ndarray, List[str]]:
    """Build compact 6D bounded lookahead contrasts for key YAMNet scare classes."""
    col_to_idx = {c: i for i, c in enumerate(aud_cols)}
    bounds = _segment_bounds(vids, ts)
    names: List[str] = []
    for c in temporal_cols:
        names.extend([f"{c}_fut3_max", f"{c}_fut3max_minus_past6"])
    out = np.empty((len(vids), len(names)), dtype=np.float32)
    for s, e in bounds:
        ptr = 0
        for c in temporal_cols:
            arr = aud_mat[s:e, col_to_idx[c]]
            p6_mean, _, _ = _rolling_past_stats(arr, window=6)
            _, f3_max = _rolling_future_stats(arr, horizon=3)
            out[s:e, ptr] = f3_max
            out[s:e, ptr + 1] = f3_max - p6_mean
            ptr += 2
    return out, names


def build_core_face_cut_deltas(
    vids: np.ndarray,
    ts: np.ndarray,
    vid_mat: np.ndarray,
    vid_cols: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build 2D causal face delta + bounded shot-cut lookahead inside buffer B."""
    col_to_idx = {c: i for i, c in enumerate(vid_cols)}
    bounds = _segment_bounds(vids, ts)
    out = np.zeros((len(vids), 2), dtype=np.float32)
    for s, e in bounds:
        face = vid_mat[s:e, col_to_idx["max_face_area_ratio"]]
        cut = vid_mat[s:e, col_to_idx["is_shot_cut"]]
        face_delta = np.zeros_like(face)
        if len(face) > 1:
            face_delta[1:] = face[1:] - face[:-1]
        _, cut_f3max = _rolling_future_stats(cut, horizon=3)
        out[s:e, 0] = face_delta
        out[s:e, 1] = cut_f3max
    return out, ["max_face_area_ratio_delta", "is_shot_cut_fut3max"]


def _ts_to_key(ts: np.ndarray) -> np.ndarray:
    """Convert 0.5s timestamp_sec grid to deterministic integer key (tenths of a second)."""
    return np.rint(np.asarray(ts, dtype=np.float64) * 10.0).astype(np.int64)


def load_semantic_22d_table() -> pd.DataFrame:
    """Load strictly whitelisted 22D online semantic columns by NAME (zero concepts/targets)."""
    all_sem = list(AUDIO_SEMANTIC_COLS) + list(VIDEO_SEMANTIC_COLS)
    for col in all_sem:
        if any(col.startswith(p) for p in FORBIDDEN_PREFIXES):
            raise ValueError(f"Forbidden concept/CLIP column in online inputs: {col}")

    usecols = ["video_id", "timestamp_sec"] + all_sem
    df = pd.read_csv(SEMANTIC_CSV_PATH, usecols=usecols)
    df["video_id"] = df["video_id"].astype(str)
    df["ts_key"] = _ts_to_key(df["timestamp_sec"].to_numpy(dtype=np.float64))
    if df[all_sem].isna().any().any():
        raise ValueError("NaNs detected in data/trainGPU_v2_semantic.csv 22D online features")
    return df.drop(columns=["timestamp_sec"])


def load_embedding_store(
    video_ids: Sequence[str],
    suffix: str,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Load per-video .npz embeddings as {video_id: (ts_key_int64, emb_float16)}."""
    store: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for vid in video_ids:
        path = EMBEDDINGS_DIR / f"{vid}_{suffix}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding file: {path}")
        with np.load(path) as z:
            ts_k = _ts_to_key(z["timestamp_sec"])
            emb = z["emb"].astype(np.float16, copy=True)
        if not np.isfinite(emb).all():
            raise ValueError(f"Non-finite embedding values in {path}")
        store[str(vid)] = (ts_k, emb)
    return store


def extract_aligned_embeddings(
    df: pd.DataFrame,
    store: Dict[str, Tuple[np.ndarray, np.ndarray]],
    label: str,
) -> np.ndarray:
    """Strictly align per-video embeddings to df's (video_id, timestamp_sec) order."""
    n = len(df)
    sample_emb = next(iter(store.values()))[1]
    dim = int(sample_emb.shape[1])
    out = np.empty((n, dim), dtype=np.float32)

    vids = df["video_id"].astype(str).to_numpy()
    ts_keys = _ts_to_key(df["timestamp_sec"].to_numpy(dtype=np.float64))

    # Process contiguous runs per video_id (df is already grouped by video_id)
    run_starts = [0]
    for i in range(1, n):
        if vids[i] != vids[i - 1]:
            run_starts.append(i)
    run_ends = run_starts[1:] + [n]

    for s, e in zip(run_starts, run_ends):
        vid = str(vids[s])
        src_keys, src_emb = store[vid]
        req_keys = ts_keys[s:e]

        # Fast path: exact match with full video timeline (always true for Val)
        if req_keys.shape[0] == src_keys.shape[0] and np.array_equal(req_keys, src_keys):
            out[s:e] = src_emb.astype(np.float32, copy=False)
            continue

        # General path: searchsorted on sorted src_keys (Train crops)
        pos = np.searchsorted(src_keys, req_keys)
        if np.any(pos >= src_keys.shape[0]) or not np.array_equal(src_keys[pos], req_keys):
            raise ValueError(f"Timestamp alignment mismatch for {label} video={vid}")
        out[s:e] = src_emb[pos].astype(np.float32, copy=False)

    if not np.isfinite(out).all():
        raise ValueError(f"Non-finite values after aligning embeddings '{label}'")
    return out


def merge_semantic_cols(
    df: pd.DataFrame,
    sem_table: pd.DataFrame,
    cols: Sequence[str],
) -> np.ndarray:
    """Strict (video_id, ts_key) left-merge returning float32 matrix with 0 NaNs."""
    keys = pd.DataFrame(
        {
            "video_id": df["video_id"].astype(str).to_numpy(),
            "ts_key": _ts_to_key(df["timestamp_sec"].to_numpy(dtype=np.float64)),
        }
    )
    merged = keys.merge(
        sem_table[["video_id", "ts_key"] + list(cols)],
        on=["video_id", "ts_key"],
        how="left",
        validate="many_to_one",
    )
    arr = merged[list(cols)].to_numpy(dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values after left-merge of semantic features")
    return arr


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


def fit_transform_fold_pca(
    X_tr_raw: np.ndarray,
    X_va_raw: np.ndarray,
    n_components: int = PCA_DIM,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit StandardScaler + PCA(32) STRICTLY on fold-k Train frames; transform-only on Val."""
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_va_sc = scaler.transform(X_va_raw)

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    Z_tr = pca.fit_transform(X_tr_sc).astype(np.float32, copy=False)
    Z_va = pca.transform(X_va_sc).astype(np.float32, copy=False)

    info = {
        "n_components": int(n_components),
        "explained_variance_ratio_sum": float(np.sum(pca.explained_variance_ratio_)),
        "n_fit_rows": int(X_tr_raw.shape[0]),
    }
    return Z_tr, Z_va, info


def train_tier(
    tier: str,
    sem_table: pd.DataFrame,
    yamnet_store: Dict[str, Tuple[np.ndarray, np.ndarray]],
    mnv3_store: Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]],
    alpha: float = 0.25,
    gamma: float = 2.0,
    hn_weight: float = 3.0,
    feature_profile: str = "full_513d",
    pca_dim: Optional[int] = None,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train and evaluate 5-fold M4_LGBM for a given feature tier ('AudioOnly' or 'Full')."""
    if tier not in {"AudioOnly", "Full"}:
        raise ValueError(f"Unknown tier '{tier}'")
    if feature_profile not in {"full_513d", "core_60d"}:
        raise ValueError(f"Unknown feature_profile '{feature_profile}'")

    eff_pca_dim = (16 if feature_profile == "core_60d" else PCA_DIM) if pca_dim is None else int(pca_dim)
    base_out = OUTPUT_DIR if out_dir is None else Path(out_dir)
    tier_dir = base_out / tier.lower()
    tier_dir.mkdir(parents=True, exist_ok=True)
    t_tier = time.perf_counter()

    oof_chunks: List[pd.DataFrame] = []
    feat_names_ref: List[str] = []
    gain_imp: Optional[np.ndarray] = None
    fold_train_info: List[Dict[str, Any]] = []
    pca_stats: Dict[str, Any] = {}
    sample_val_row: Optional[np.ndarray] = None
    fold0_model: Optional[lgb.Booster] = None

    base_params: Dict[str, Any] = {
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8 if feature_profile == "core_60d" else 0.6,
        "reg_alpha": 0.1 if feature_profile == "core_60d" else 1.0,
        "reg_lambda": 2.0 if feature_profile == "core_60d" else 5.0,
        "n_jobs": 4,
        "seed": SEED,
        "feature_fraction_seed": SEED,
        "bagging_seed": SEED,
        "data_random_seed": SEED,
        "verbose": -1,
    }

    for k in range(5):
        t_fold = time.perf_counter()
        fold_data = get_fold(k=k, write_spec=False)
        base_43_cols = list(fold_data["input_cols"])

        if feature_profile == "core_60d":
            X_tr_base, base_names, tr_meta = build_core_physical_block(fold_data["train_df"])
            X_va_base, _, va_meta = build_core_physical_block(fold_data["val_df"])
        else:
            train_df, val_df, _sp_info = merge_and_scale_surprise(
                fold_data["train_df"], fold_data["val_df"], fold=k
            )
            base_46_cols = base_43_cols + list(SURPRISE_COLS)
            # 1) Base 46D + bounded temporal stats (286D)
            X_tr_base, base_names, tr_meta = build_surprise_temporal_features(train_df, base_46_cols)
            X_va_base, _, va_meta = build_surprise_temporal_features(val_df, base_46_cols)

        tr_vids = tr_meta["video_id"]
        tr_ts = tr_meta["timestamp_sec"]
        va_vids = va_meta["video_id"]
        va_ts = va_meta["timestamp_sec"]

        tr_key_df = pd.DataFrame({"video_id": tr_vids, "timestamp_sec": tr_ts})
        va_key_df = pd.DataFrame({"video_id": va_vids, "timestamp_sec": va_ts})

        tr_blocks: List[np.ndarray] = [X_tr_base]
        va_blocks: List[np.ndarray] = [X_va_base]
        feat_names: List[str] = list(base_names)

        # 2) Audio Semantic
        if feature_profile == "core_60d":
            tr_aud_raw = merge_semantic_cols(tr_key_df, sem_table, CORE_AUDIO_SEMANTIC_COLS)
            va_aud_raw = merge_semantic_cols(va_key_df, sem_table, CORE_AUDIO_SEMANTIC_COLS)
            tr_aud_d, aud_d_names = build_core_audio_sem_deltas(
                tr_vids, tr_ts, tr_aud_raw, CORE_AUDIO_SEMANTIC_COLS
            )
            va_aud_d, _ = build_core_audio_sem_deltas(
                va_vids, va_ts, va_aud_raw, CORE_AUDIO_SEMANTIC_COLS
            )
            tr_blocks.extend([tr_aud_raw, tr_aud_d])
            va_blocks.extend([va_aud_raw, va_aud_d])
            feat_names.extend(list(CORE_AUDIO_SEMANTIC_COLS) + aud_d_names)
        else:
            tr_aud_raw = merge_semantic_cols(tr_key_df, sem_table, AUDIO_SEMANTIC_COLS)
            va_aud_raw = merge_semantic_cols(va_key_df, sem_table, AUDIO_SEMANTIC_COLS)
            tr_aud_blk, aud_names = build_semantic_temporal_block(
                tr_vids, tr_ts, tr_aud_raw, AUDIO_SEMANTIC_COLS, AUDIO_TEMPORAL_COLS
            )
            va_aud_blk, _ = build_semantic_temporal_block(
                va_vids, va_ts, va_aud_raw, AUDIO_SEMANTIC_COLS, AUDIO_TEMPORAL_COLS
            )
            tr_blocks.append(tr_aud_blk)
            va_blocks.append(va_aud_blk)
            feat_names.extend(aud_names)

        # 3) YAMNet 1024D -> Train-only StandardScaler + PCA(eff_pca_dim) + semantic shift
        tr_yam_emb = extract_aligned_embeddings(tr_key_df, yamnet_store, "yamnet_tr")
        va_yam_emb = extract_aligned_embeddings(va_key_df, yamnet_store, "yamnet_va")
        Z_tr_yam, Z_va_yam, yam_pca_info = fit_transform_fold_pca(
            tr_yam_emb, va_yam_emb, n_components=eff_pca_dim, seed=SEED + k
        )
        del tr_yam_emb, va_yam_emb

        tr_yam_shift, yam_shift_names = build_pca_shift_features(tr_vids, tr_ts, Z_tr_yam, "yamnet_pca")
        va_yam_shift, _ = build_pca_shift_features(va_vids, va_ts, Z_va_yam, "yamnet_pca")
        if feature_profile == "core_60d":
            # Drop high-order shifted PCA blocks; keep only 1D shift contrast
            tr_blocks.extend([Z_tr_yam, tr_yam_shift[:, 3:4]])
            va_blocks.extend([Z_va_yam, va_yam_shift[:, 3:4]])
            feat_names.extend([f"yamnet_pca_{i}" for i in range(eff_pca_dim)])
            feat_names.append(yam_shift_names[3])
        else:
            tr_blocks.extend([Z_tr_yam, tr_yam_shift])
            va_blocks.extend([Z_va_yam, va_yam_shift])
            feat_names.extend([f"yamnet_pca_{i}" for i in range(eff_pca_dim)])
            feat_names.extend(yam_shift_names)

        fold_pca_rec: Dict[str, Any] = {"yamnet": yam_pca_info}

        # 4) Full tier: Video Semantic + MNv3 Train-only PCA(eff_pca_dim) + shift
        if tier == "Full":
            assert mnv3_store is not None
            if feature_profile == "core_60d":
                tr_vid_raw = merge_semantic_cols(tr_key_df, sem_table, CORE_VIDEO_SEMANTIC_COLS)
                va_vid_raw = merge_semantic_cols(va_key_df, sem_table, CORE_VIDEO_SEMANTIC_COLS)
                tr_vid_d, vid_d_names = build_core_face_cut_deltas(
                    tr_vids, tr_ts, tr_vid_raw, CORE_VIDEO_SEMANTIC_COLS
                )
                va_vid_d, _ = build_core_face_cut_deltas(
                    va_vids, va_ts, va_vid_raw, CORE_VIDEO_SEMANTIC_COLS
                )
                tr_blocks.extend([tr_vid_raw, tr_vid_d])
                va_blocks.extend([va_vid_raw, va_vid_d])
                feat_names.extend(list(CORE_VIDEO_SEMANTIC_COLS) + vid_d_names)
            else:
                tr_vid_raw = merge_semantic_cols(tr_key_df, sem_table, VIDEO_SEMANTIC_COLS)
                va_vid_raw = merge_semantic_cols(va_key_df, sem_table, VIDEO_SEMANTIC_COLS)
                tr_vid_blk, vid_names = build_semantic_temporal_block(
                    tr_vids, tr_ts, tr_vid_raw, VIDEO_SEMANTIC_COLS, VIDEO_SEMANTIC_COLS
                )
                va_vid_blk, _ = build_semantic_temporal_block(
                    va_vids, va_ts, va_vid_raw, VIDEO_SEMANTIC_COLS, VIDEO_SEMANTIC_COLS
                )
                tr_blocks.append(tr_vid_blk)
                va_blocks.append(va_vid_blk)
                feat_names.extend(vid_names)

            tr_mnv_emb = extract_aligned_embeddings(tr_key_df, mnv3_store, "mnv3_tr")
            va_mnv_emb = extract_aligned_embeddings(va_key_df, mnv3_store, "mnv3_va")
            Z_tr_mnv, Z_va_mnv, mnv_pca_info = fit_transform_fold_pca(
                tr_mnv_emb, va_mnv_emb, n_components=eff_pca_dim, seed=SEED + 100 + k
            )
            del tr_mnv_emb, va_mnv_emb

            tr_mnv_shift, mnv_shift_names = build_pca_shift_features(tr_vids, tr_ts, Z_tr_mnv, "mnv3_pca")
            va_mnv_shift, _ = build_pca_shift_features(va_vids, va_ts, Z_va_mnv, "mnv3_pca")
            if feature_profile == "core_60d":
                tr_blocks.extend([Z_tr_mnv, tr_mnv_shift[:, 3:4]])
                va_blocks.extend([Z_va_mnv, va_mnv_shift[:, 3:4]])
                feat_names.extend([f"mnv3_pca_{i}" for i in range(eff_pca_dim)])
                feat_names.append(mnv_shift_names[3])
            else:
                tr_blocks.extend([Z_tr_mnv, tr_mnv_shift])
                va_blocks.extend([Z_va_mnv, va_mnv_shift])
                feat_names.extend([f"mnv3_pca_{i}" for i in range(eff_pca_dim)])
                feat_names.extend(mnv_shift_names)
            fold_pca_rec["mnv3"] = mnv_pca_info

        pca_stats[str(k)] = fold_pca_rec

        # Assert zero forbidden concept/CLIP columns
        for fn in feat_names:
            if any(fn.startswith(p) for p in FORBIDDEN_PREFIXES):
                raise ValueError(f"Forbidden feature leaked into {tier}: {fn}")

        X_tr_all = np.concatenate(tr_blocks, axis=1).astype(np.float32, copy=False)
        X_va_all = np.concatenate(va_blocks, axis=1).astype(np.float32, copy=False)
        del tr_blocks, va_blocks

        if not np.isfinite(X_tr_all).all() or not np.isfinite(X_va_all).all():
            raise ValueError(f"Non-finite feature matrix in {tier} fold {k}")

        if not feat_names_ref:
            feat_names_ref = feat_names
            gain_imp = np.zeros(len(feat_names), dtype=np.float64)
            sample_val_row = X_va_all[:1].copy()

        # Internal train-only early stopping split (Val fold k NEVER touched)
        fit_mask, es_mask = split_internal_train_val(
            tr_meta["video_id"], tr_meta["y_onset"], val_ratio=0.15, seed=SEED + k
        )
        d_fit = lgb.Dataset(
            X_tr_all[fit_mask],
            label=tr_meta["y_event"][fit_mask],
            feature_name=feat_names,
            free_raw_data=False,
        )
        d_es = lgb.Dataset(
            X_tr_all[es_mask],
            label=tr_meta["y_event"][es_mask],
            feature_name=feat_names,
            reference=d_fit,
            free_raw_data=False,
        )
        fobj_fit = make_lgbm_focal_hn_objective(
            alpha=alpha,
            gamma=gamma,
            hn_weight=hn_weight,
            is_hard_negative=tr_meta["is_hard_negative"][fit_mask],
        )
        params_k = dict(base_params)
        params_k["objective"] = fobj_fit
        params_k["metric"] = "None"

        model_es = lgb.train(
            params_k,
            d_fit,
            num_boost_round=1200,
            valid_sets=[d_es],
            valid_names=["internal_es"],
            feval=make_lgbm_pr_auc_eval(),
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        best_iter = max(150, int(model_es.best_iteration or 300))

        d_full = lgb.Dataset(
            X_tr_all,
            label=tr_meta["y_event"],
            feature_name=feat_names,
        )
        fobj_full = make_lgbm_focal_hn_objective(
            alpha=alpha,
            gamma=gamma,
            hn_weight=hn_weight,
            is_hard_negative=tr_meta["is_hard_negative"],
        )
        params_full = dict(base_params)
        params_full["objective"] = fobj_full
        params_full["metric"] = "None"
        model_full = lgb.train(params_full, d_full, num_boost_round=best_iter)
        model_full.save_model(str(tier_dir / f"lgbm_{tier.lower()}_fold{k}.txt"))

        assert gain_imp is not None
        gain_imp += model_full.feature_importance(importance_type="gain") / 5.0
        if k == 0:
            fold0_model = model_full

        val_prob = _sigmoid(model_full.predict(X_va_all))
        fold_oof = pd.DataFrame(
            {
                "video_id": va_meta["video_id"].astype(str),
                "timestamp_sec": va_meta["timestamp_sec"].astype(np.float64),
                "fold": np.full(len(X_va_all), k, dtype=np.int64),
                "model": np.full(len(X_va_all), MODEL_NAME, dtype=object),
                "prob": val_prob.astype(np.float64),
                "prob_ema": val_prob.astype(np.float64),
                "is_jumpscare_event": va_meta["y_event"].astype(np.int64),
                "is_jumpscare_onset": va_meta["y_onset"].astype(np.int64),
            }
        )
        oof_chunks.append(fold_oof)

        elapsed = time.perf_counter() - t_fold
        fold_train_info.append(
            {
                "fold": k,
                "n_train_rows": int(len(X_tr_all)),
                "n_val_rows": int(len(X_va_all)),
                "n_features": int(len(feat_names)),
                "best_iter": best_iter,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"[M4_LGBM:{tier}] Fold {k}: train={len(X_tr_all)}, val={len(X_va_all)}, "
            f"n_feat={len(feat_names)}, best_iter={best_iter}, time={elapsed:.1f}s"
        )
        del X_tr_all, X_va_all, d_fit, d_es, d_full
        gc.collect()

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    oof_df = oof_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(
        drop=True
    )

    pp_unconstrained = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=None)
    pp_fa_gate = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=0.50)

    m_unc = pp_unconstrained["overall_metrics"]
    m_con = pp_fa_gate["overall_metrics"]
    if m_con["event_f1"] >= m_unc["event_f1"] - 0.015:
        selected_pp = pp_fa_gate
        selected_mode = "fa_le_0.50_constrained"
    else:
        selected_pp = pp_unconstrained
        selected_mode = "unconstrained_f1_optimal"

    oof_df["prob_ema"] = selected_pp["oof_prob_ema"]

    assert fold0_model is not None and sample_val_row is not None
    latency = benchmark_cpu_latency(
        lambda: float(_sigmoid(fold0_model.predict(sample_val_row, num_threads=1))[0]),
        n_warmup=30,
        n_runs=300,
    )

    assert gain_imp is not None
    total_gain = float(np.sum(gain_imp))
    sem_prefixes = ("vad_", "time_since_last_speech", "jcut_aud_", "yamnet_", "flow_radial", "is_shot_cut", "shot_duration", "num_faces", "face_", "max_face_", "mnv3_")
    sem_mask = np.array([any(fn.startswith(p) for p in sem_prefixes) for fn in feat_names_ref], dtype=bool)
    semantic_gain_share = float(np.sum(gain_imp[sem_mask])) / total_gain if total_gain > 0 else 0.0

    top_idx = np.argsort(-gain_imp)[:25]
    top_features = [
        {"feature": feat_names_ref[i], "gain": float(gain_imp[i])} for i in top_idx
    ]

    print(
        f"\n=== [M4_LGBM:{tier}] Summary (n_feat={len(feat_names_ref)}, sem_gain={semantic_gain_share*100:.1f}%) ==="
    )
    print(
        f"  [FA<=0.50]      F1={m_con['event_f1']:.4f} | P={m_con['precision']:.4f} R={m_con['recall']:.4f} | "
        f"FA/10m={m_con['fa_per_10min']:.4f} | zero_vid_fp={m_con['zero_vid_fp']} ({m_con['zero_vid_with_fp']}/110) | "
        f"intro/outro={m_con['intro_fp']}/{m_con['outro_fp']}"
    )
    print(
        f"  [Unconstrained] F1={m_unc['event_f1']:.4f} | P={m_unc['precision']:.4f} R={m_unc['recall']:.4f} | "
        f"FA/10m={m_unc['fa_per_10min']:.4f} | zero_vid_fp={m_unc['zero_vid_fp']} ({m_unc['zero_vid_with_fp']}/110)"
    )
    print(
        f"  [Frame Metrics] Win PR-AUC={m_con['window_pr_auc']:.4f} AUROC={m_con['window_auroc']:.4f} | "
        f"Onset PR-AUC={m_con['onset_pr_auc']:.4f} AUROC={m_con['onset_auroc']:.4f} | "
        f"CPU 1-step={latency['mean_ms']:.3f} ms"
    )

    return {
        "tier": tier,
        "n_features": len(feat_names_ref),
        "selected_operating_mode": selected_mode,
        "overall_metrics": selected_pp["overall_metrics"],
        "fa_constrained_metrics": m_con,
        "unconstrained_metrics": m_unc,
        "per_fold_params": {str(k): v for k, v in selected_pp["per_fold_params"].items()},
        "per_fold_val_metrics": {str(k): v for k, v in selected_pp["per_fold_val_metrics"].items()},
        "fold_train_info": fold_train_info,
        "pca_stats": pca_stats,
        "semantic_gain_share": semantic_gain_share,
        "top_25_features": top_features,
        "cpu_latency_1step": latency,
        "tier_wall_sec": round(time.perf_counter() - t_tier, 2),
        "oof_df": oof_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train M4_LGBM with full_513d or core_60d profile")
    parser.add_argument("--feature-profile", choices=["full_513d", "core_60d"], default="full_513d")
    parser.add_argument("--tier", choices=["Full", "AudioOnly", "Both"], default="Both")
    parser.add_argument("--pca-dim", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--no-save-contract", action="store_true")
    args = parser.parse_args()

    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else (OUTPUT_DIR if args.feature_profile == "full_513d" else OUTPUT_DIR.parent / f"m4_lgbm_{args.feature_profile}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(
        f"[M4_LGBM] profile={args.feature_profile} tier={args.tier} out_dir={out_dir} | "
        "Loading 250-video 22D online semantic table & embeddings..."
    )
    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    assert len(all_vids) == 250, f"Expected 250 videos, got {len(all_vids)}"

    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3") if args.tier in {"Full", "Both"} else None
    print(f"[M4_LGBM] Loaded 250 videos semantic + embeddings in {time.perf_counter() - t0:.1f}s")

    res_audio = None
    res_full = None
    if args.tier in {"AudioOnly", "Both"}:
        res_audio = train_tier(
            "AudioOnly", sem_table, yamnet_store, None,
            feature_profile=args.feature_profile, pca_dim=args.pca_dim, out_dir=out_dir,
        )
    if args.tier in {"Full", "Both"}:
        res_full = train_tier(
            "Full", sem_table, yamnet_store, mnv3_store,
            feature_profile=args.feature_profile, pca_dim=args.pca_dim, out_dir=out_dir,
        )

    if res_full is not None and res_audio is not None:
        key_audio = (
            res_audio["fa_constrained_metrics"]["event_f1"],
            res_audio["unconstrained_metrics"]["event_f1"],
            res_audio["fa_constrained_metrics"]["window_pr_auc"],
        )
        key_full = (
            res_full["fa_constrained_metrics"]["event_f1"],
            res_full["unconstrained_metrics"]["event_f1"],
            res_full["fa_constrained_metrics"]["window_pr_auc"],
        )
        winner = res_full if key_full >= key_audio else res_audio
    else:
        winner = res_full if res_full is not None else res_audio
        assert winner is not None

    saved_path: Optional[Path] = None
    if not args.no_save_contract:
        saved_path = save_oof_parquet(winner["oof_df"], OOF_PATH)

    if res_audio is not None:
        res_audio["oof_df"].to_parquet(out_dir / "oof_audioonly.parquet", index=False)
    if res_full is not None:
        res_full["oof_df"].to_parquet(out_dir / "oof_full.parquet", index=False)

    summary = {
        "model": MODEL_NAME,
        "feature_profile": args.feature_profile,
        "winning_tier": winner["tier"],
        "oof_path": str(saved_path) if saved_path is not None else str(out_dir / f"oof_{winner['tier'].lower()}.parquet"),
        "hyperparams": {
            "alpha": 0.25,
            "gamma": 2.0,
            "hn_weight": 3.0,
            "pca_dim": (16 if args.feature_profile == "core_60d" else PCA_DIM) if args.pca_dim is None else args.pca_dim,
            "max_future_steps": MAX_FUTURE_STEPS,
            "buffer_sec": 4.0,
        },
        "AudioOnly": {k: v for k, v in res_audio.items() if k != "oof_df"} if res_audio is not None else None,
        "Full": {k: v for k, v in res_full.items() if k != "oof_df"} if res_full is not None else None,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n[M4_LGBM:{args.feature_profile}] WINNER = {winner['tier']} -> {summary['oof_path']} "
        f"(total wall {summary['total_wall_sec']:.1f}s)"
    )


if __name__ == "__main__":
    main()
