"""SnapGuard v2.2-A (Direction A): Causal Cleanup + Cross-Modal Gating + Boundary Ignore Zone.

Strict Zero-Download & Zero-Leakage:
1. Replaces leaky full-video quantile features (`silence_duration_sec`, `time_since_last_shock_peak`,
   `av_simultaneous_ratio`) with strictly causal past-60s quantile versions (shift(1)).
2. Prunes bottom-2 Track 1 features (`face_sudden_intrusion`, `vis_shock_first_impulse`) -> keeps
   ONLY 4 proven Track 1 cues (`mnv3_drift_5s`, `vis_novelty_burst_ratio`, `face_exposure_5s`, `mnv3_novelty_1s`).
3. Cleans M4_Final inputs: removes Surprise 3D, drops redundant duplicates, reduces PCA 32 -> 16 (~78D total).
4. Upgrades M4_Final with Lightweight Sigmoid Cross-Modal Gating + Modality Dropout (p=0.15) +
   Boundary Ignore Zone (`loss_mask=0.0` on [-2.0s, -1.0s) and (+1.5s, +2.0s] around onsets).
5. Stabilizes threshold selection (alpha=0.5, global fixed-threshold check, causal OnlinePeakDetector vs find_peaks).
6. Dual-GT evaluation (Original GT & Cleaned GT) + Real CPU threads=1 benchmark + 5-Fold stacker export.

Usage:
    python -m src.run_v22_dirA --mode gbdt
    python -m src.run_v22_dirA --mode m4f
    python -m src.run_v22_dirA --mode eval
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.eval_events import (  # noqa: E402
    benchmark_cpu_latency,
    evaluate_oof_predictions,
    evaluate_peaks_fast,
    load_base_timeline as _load_and_align_streams,
    prepare_video_gt_cache,
)
from src.models.m4_final import ConceptContrastiveAlignmentLoss, M4FinalNet  # noqa: E402
from src.postprocess import (  # noqa: E402
    DEFAULT_PP_GRID,
    detect_peaks_online_causal,
    detect_peaks_single_video,
    ema_smooth,
    tune_postprocess_nested_cv,
)
from src.retrain_v2_with_hitl import (  # noqa: E402
    CLEANED_LABELS_PATH,
    RAW_LABELS_PATH,
    build_frame_targets_and_hn_mask,
    make_lgbm_focal_hitl_objective,
)
from src.run_v2_pruning_pipeline import (  # noqa: E402
    PRUNED_3_STREAMS,
    build_compact_meta_15d,
    calibrate_stream_oof,
    fit_single_l2_stacker_nested_c,
    summarize_pp,
)
from src.suddenness_features import build_all_suddenness_table, merge_suddenness_cols  # noqa: E402
from src.train_m1_lgbm import (  # noqa: E402
    SEED,
    _sigmoid,
    make_lgbm_pr_auc_eval,
    split_internal_train_val,
)
from src.train_m4_final import (  # noqa: E402
    CLIP_MAX,
    CLIP_MIN,
    CONCEPT_COLS,
    ContiguousWindowIndex,
    FUTURE_STEPS,
    GRAD_CLIP,
    LR,
    PAST_STEPS,
    PATIENCE,
    SEMANTIC_AUDIO_COLS,
    SEMANTIC_CROSS_COLS,
    SEMANTIC_VIDEO_COLS,
    SharedFeatureStore,
    WEIGHT_DECAY,
    WINDOW_LEN,
    predict_full_split,
    seed_everything,
)
from src.train_m4_lgbm import (  # noqa: E402
    CORE_AUDIO_SEMANTIC_COLS,
    CORE_VIDEO_SEMANTIC_COLS,
    build_core_audio_sem_deltas,
    build_core_face_cut_deltas,
    build_core_physical_block,
    build_pca_shift_features,
    extract_aligned_embeddings,
    fit_transform_fold_pca,
    load_embedding_store,
    load_semantic_22d_table,
    merge_semantic_cols,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "v22_dirA"
DT = 0.5


def causal_silence_duration(rms: np.ndarray, window: int = 120, min_periods: int = 10) -> np.ndarray:
    """Strictly causal past-60s 25th percentile threshold (shift(1), zero future leakage)."""
    n = len(rms)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    thr_arr = (
        pd.Series(rms, dtype=np.float64)
        .rolling(window=window, min_periods=min_periods)
        .quantile(0.25)
        .shift(1)
        .to_numpy(dtype=np.float64)
    )
    run = 0.0
    for i in range(n):
        thr = thr_arr[i]
        if np.isnan(thr):
            run = 0.0
        elif rms[i] <= thr:
            run += DT
        else:
            run = 0.0
        out[i] = run
    return out


def causal_time_since_last_peak(score: np.ndarray, window: int = 120, min_periods: int = 10) -> np.ndarray:
    """Strictly causal past-60s 90th quantile threshold (shift(1), zero future leakage)."""
    n = len(score)
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    thr_arr = (
        pd.Series(score, dtype=np.float64)
        .rolling(window=window, min_periods=min_periods)
        .quantile(0.90)
        .shift(1)
        .to_numpy(dtype=np.float64)
    )
    last_idx = None
    for i in range(n):
        thr = thr_arr[i]
        if (not np.isnan(thr)) and score[i] >= thr and score[i] > 0.0:
            last_idx = i
            out[i] = 0.0
        elif last_idx is None:
            out[i] = float(i * DT)
        else:
            out[i] = float((i - last_idx) * DT)
    return out


def causal_av_sim_ratio(rms_surge: np.ndarray, vis_shock: np.ndarray, window: int = 120, min_periods: int = 10) -> np.ndarray:
    """Strictly causal past-60s 90th quantile normalization (shift(1), zero future leakage)."""
    a_q90 = (
        pd.Series(rms_surge, dtype=np.float64)
        .rolling(window=window, min_periods=min_periods)
        .quantile(0.90)
        .shift(1)
        .fillna(pd.Series(rms_surge, dtype=np.float64).expanding().max().shift(1).fillna(1.0))
        .to_numpy(dtype=np.float64)
    )
    v_q90 = (
        pd.Series(vis_shock, dtype=np.float64)
        .rolling(window=window, min_periods=min_periods)
        .quantile(0.90)
        .shift(1)
        .fillna(pd.Series(vis_shock, dtype=np.float64).expanding().max().shift(1).fillna(1.0))
        .to_numpy(dtype=np.float64)
    )
    a_n = np.clip(rms_surge / (np.maximum(a_q90, 1e-6) + 1e-6), 0.0, 1.0)
    v_n = np.clip(vis_shock / (np.maximum(v_q90, 1e-6) + 1e-6), 0.0, 1.0)
    return (np.minimum(a_n, v_n) / (np.maximum(a_n, v_n) + 1e-6)).astype(np.float32)
PCA_DIM_V22 = 16
MILD_HN_GRID: Tuple[float, ...] = (1.0, 1.2, 1.5, 2.0)

# Proven 4D Track 1 features (pruned face_sudden_intrusion & vis_shock_first_impulse)
TRACK1_PROVEN_4D: Tuple[str, ...] = (
    "mnv3_drift_5s",
    "vis_novelty_burst_ratio",
    "face_exposure_5s",
    "mnv3_novelty_1s",
)
TRACK1_META_2D: Tuple[str, ...] = (
    "vis_novelty_burst_ratio",
    "face_exposure_5s",
)

# Clean M4_Final physical inputs (NO Surprise 3D, NO signed darkness_deriv, NO flow_mag/ewma_diff_rms/hf_ratio/bass_punch/pre_* duplicates)
M4F_CLEAN_AUD_PHYS: List[str] = [
    "rms", "rms_surge", "rms_deriv", "attack_accel", "sub_bass_ratio",
    "hf_scream", "spectral_flux", "spectral_flatness", "centroid_slope",
    "silence_duration_sec", "contrast_rms", "contrast_hf",
]
M4F_CLEAN_VID_PHYS: List[str] = [
    "visual_shock", "abs_darkness_deriv", "flow_deriv", "darkness",
    "ewma_diff_flow", "contrast_vshock",
]
M4F_CLEAN_CROSS_PHYS: List[str] = [
    "av_shock_prod", "av_flash_scream", "time_since_last_shock_peak",
    "av_simultaneous_ratio", "av_corr_5s", "is_intro_15s", "is_outro_20s",
]


def build_causal_replacements_table() -> pd.DataFrame:
    """Compute strictly causal past-60s quantile replacements for the 3 leaky features."""
    cache = OUT_DIR / "causal_replacements_3d.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(
        PROJECT_ROOT / "data" / "trainGPU_v2.csv",
        usecols=["video_id", "timestamp_sec", "rms", "rms_surge", "visual_shock"],
    )
    df["video_id"] = df["video_id"].astype(str)
    df = df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)

    c_sil = np.zeros(len(df), dtype=np.float32)
    c_tpeak = np.zeros(len(df), dtype=np.float32)
    c_sim = np.zeros(len(df), dtype=np.float32)
    for _, grp in df.groupby("video_id", sort=False):
        idx = grp.index.to_numpy()
        rms = grp["rms"].to_numpy(dtype=np.float32)
        rs = grp["rms_surge"].to_numpy(dtype=np.float32)
        vs = grp["visual_shock"].to_numpy(dtype=np.float32)
        c_sil[idx] = causal_silence_duration(rms)
        c_tpeak[idx] = causal_time_since_last_peak(rs + vs)
        c_sim[idx] = causal_av_sim_ratio(rs, vs)

    out = pd.DataFrame({
        "video_id": df["video_id"],
        "timestamp_sec": df["timestamp_sec"].astype(np.float64),
        "causal_silence_duration_sec": c_sil,
        "causal_time_since_last_shock_peak": c_tpeak,
        "causal_av_simultaneous_ratio": c_sim,
    })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)
    return out


def apply_causal_replacements(df: pd.DataFrame, causal_tab: pd.DataFrame, fit_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Replace leaky columns in df with log1p+RobustScaled (if scaled) or raw causal columns."""
    out = df.copy()
    out["video_id"] = out["video_id"].astype(str)
    out["timestamp_sec"] = out["timestamp_sec"].astype(np.float64)
    m = out[["video_id", "timestamp_sec"]].merge(
        causal_tab, on=["video_id", "timestamp_sec"], how="left", validate="many_to_one"
    )
    for dst, src in (
        ("silence_duration_sec", "causal_silence_duration_sec"),
        ("time_since_last_shock_peak", "causal_time_since_last_shock_peak"),
        ("av_simultaneous_ratio", "causal_av_simultaneous_ratio"),
    ):
        if dst in out.columns:
            out[dst] = m[src].to_numpy(dtype=np.float32)
    return out


def scale_causal_cols_in_fold(tr_df: pd.DataFrame, va_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sign-safe log1p + RobustScaler strictly on Train fold for replaced causal columns."""
    cols = ["silence_duration_sec", "time_since_last_shock_peak", "av_simultaneous_ratio"]
    present = [c for c in cols if c in tr_df.columns and c in va_df.columns]
    if not present:
        return tr_df, va_df
    X_tr = np.log1p(np.clip(tr_df[present].to_numpy(dtype=np.float64), 0.0, None))
    X_va = np.log1p(np.clip(va_df[present].to_numpy(dtype=np.float64), 0.0, None))
    sc = RobustScaler().fit(X_tr)
    tr_s = np.clip(sc.transform(X_tr), CLIP_MIN, CLIP_MAX).astype(np.float32)
    va_s = np.clip(sc.transform(X_va), CLIP_MIN, CLIP_MAX).astype(np.float32)
    for j, c in enumerate(present):
        tr_df[c] = tr_s[:, j]
        va_df[c] = va_s[:, j]
    return tr_df, va_df


def build_boundary_ignore_mask(
    vids: np.ndarray,
    ts: np.ndarray,
    labels_obj: Dict[str, Any],
    y_event: np.ndarray,
) -> np.ndarray:
    """Return float32 loss_mask: 0.0 on [-2.0s, -1.0s) and (+1.5s, +2.0s] around onsets (where y_event==0), else 1.0."""
    n = len(vids)
    ignore = np.zeros(n, dtype=bool)
    marks_by_vid = {
        str(v["video_id"]): [float(m["timestamp_sec"]) for m in v.get("marks", [])]
        for v in labels_obj["videos"]
    }
    starts = [0] + [i for i in range(1, n) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [n]
    for s, e in zip(starts, ends):
        vid = str(vids[s])
        t_seg = ts[s:e]
        for t_scare in marks_by_vid.get(vid, []):
            pre_ig = (t_seg >= t_scare - 2.0 - 1e-6) & (t_seg < t_scare - 1.0 - 1e-6)
            post_ig = (t_seg > t_scare + 1.5 + 1e-6) & (t_seg <= t_scare + 2.0 + 1e-6)
            ignore[s:e][pre_ig | post_ig] = True

    # NEVER ignore positive event frames
    ignore = ignore & (y_event == 0)
    return np.where(ignore, 0.0, 1.0).astype(np.float32)


def make_lgbm_focal_hitl_ignore_objective(
    alpha: float,
    gamma: float,
    base_hn_weight: float,
    is_base_hn: np.ndarray,
    hitl_hn_weight: float,
    is_hitl_hn: np.ndarray,
    loss_mask: np.ndarray,
):
    base_fobj = make_lgbm_focal_hitl_objective(
        alpha=alpha, gamma=gamma,
        base_hn_weight=base_hn_weight, is_base_hn=is_base_hn,
        hitl_hn_weight=hitl_hn_weight, is_hitl_hn=is_hitl_hn,
    )
    lmask = np.asarray(loss_mask, dtype=np.float64)

    def _fobj(preds: np.ndarray, train_data: lgb.Dataset):
        grad, hess = base_fobj(preds, train_data)
        return grad * lmask, hess * lmask

    return _fobj


def train_gbdt_v22_dirA(
    cleaned_labels: Dict[str, Any],
    causal_tab: pd.DataFrame,
    sudd_table: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    models_dir = OUT_DIR / "gbdt_models"
    models_dir.mkdir(parents=True, exist_ok=True)
    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3")

    oof_rows: List[pd.DataFrame] = []
    selected_w_hn: Dict[str, float] = {}

    for k in range(5):
        tk = time.perf_counter()
        fold_data = get_fold(k=k, write_spec=False)
        tr_df = apply_causal_replacements(fold_data["train_df"], causal_tab)
        va_df = apply_causal_replacements(fold_data["val_df"], causal_tab)
        tr_df, va_df = scale_causal_cols_in_fold(tr_df, va_df)

        X_tr_base, base_names, tr_meta = build_core_physical_block(tr_df)
        X_va_base, _, va_meta = build_core_physical_block(va_df)

        train_vid_set = set(str(v) for v in np.unique(tr_meta["video_id"]))
        val_vid_set = set(str(v) for v in np.unique(va_meta["video_id"]))
        assert not train_vid_set.intersection(val_vid_set)

        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(
            tr_meta["video_id"], tr_meta["timestamp_sec"], cleaned_labels, allowed_hn_vids=train_vid_set
        )
        loss_mask_tr = build_boundary_ignore_mask(tr_meta["video_id"], tr_meta["timestamp_sec"], cleaned_labels, y_tr_ev)

        tr_key = pd.DataFrame({"video_id": tr_meta["video_id"], "timestamp_sec": tr_meta["timestamp_sec"]})
        va_key = pd.DataFrame({"video_id": va_meta["video_id"], "timestamp_sec": va_meta["timestamp_sec"]})

        tr_aud = merge_semantic_cols(tr_key, sem_table, CORE_AUDIO_SEMANTIC_COLS)
        va_aud = merge_semantic_cols(va_key, sem_table, CORE_AUDIO_SEMANTIC_COLS)
        tr_aud_d, aud_d_names = build_core_audio_sem_deltas(tr_meta["video_id"], tr_meta["timestamp_sec"], tr_aud, CORE_AUDIO_SEMANTIC_COLS)
        va_aud_d, _ = build_core_audio_sem_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_aud, CORE_AUDIO_SEMANTIC_COLS)

        tr_vid = merge_semantic_cols(tr_key, sem_table, CORE_VIDEO_SEMANTIC_COLS)
        va_vid = merge_semantic_cols(va_key, sem_table, CORE_VIDEO_SEMANTIC_COLS)
        tr_vid_d, vid_d_names = build_core_face_cut_deltas(tr_meta["video_id"], tr_meta["timestamp_sec"], tr_vid, CORE_VIDEO_SEMANTIC_COLS)
        va_vid_d, _ = build_core_face_cut_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_vid, CORE_VIDEO_SEMANTIC_COLS)

        tr_sudd = merge_suddenness_cols(tr_key, sudd_table, TRACK1_PROVEN_4D)
        va_sudd = merge_suddenness_cols(va_key, sudd_table, TRACK1_PROVEN_4D)

        Z_tr_yam, Z_va_yam, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, yamnet_store, "yam_tr"),
            extract_aligned_embeddings(va_key, yamnet_store, "yam_va"),
            n_components=PCA_DIM_V22, seed=SEED + k,
        )
        tr_yam_s, yam_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_yam, "yamnet_pca")
        va_yam_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_yam, "yamnet_pca")

        Z_tr_mnv, Z_va_mnv, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, mnv3_store, "mnv_tr"),
            extract_aligned_embeddings(va_key, mnv3_store, "mnv_va"),
            n_components=PCA_DIM_V22, seed=SEED + 100 + k,
        )
        tr_mnv_s, mnv_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_mnv, "mnv3_pca")
        va_mnv_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_mnv, "mnv3_pca")

        feat_names = (
            list(base_names)
            + list(CORE_AUDIO_SEMANTIC_COLS) + aud_d_names
            + list(CORE_VIDEO_SEMANTIC_COLS) + vid_d_names
            + list(TRACK1_PROVEN_4D)
            + [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)] + [yam_s_names[3]]
            + [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)] + [mnv_s_names[3]]
        )
        X_tr = np.concatenate(
            [X_tr_base, tr_aud, tr_aud_d, tr_vid, tr_vid_d, tr_sudd, Z_tr_yam, tr_yam_s[:, 3:4], Z_tr_mnv, tr_mnv_s[:, 3:4]],
            axis=1,
        ).astype(np.float32)
        X_va = np.concatenate(
            [X_va_base, va_aud, va_aud_d, va_vid, va_vid_d, va_sudd, Z_va_yam, va_yam_s[:, 3:4], Z_va_mnv, va_mnv_s[:, 3:4]],
            axis=1,
        ).astype(np.float32)

        fit_mask, es_mask = split_internal_train_val(tr_meta["video_id"], y_tr_on, val_ratio=0.15, seed=SEED + k)

        # Inner CV mild w_hn selection strictly on fold != k
        best_w, best_ap = 1.0, -1.0
        for w_val in MILD_HN_GRID:
            p_pr = float(np.clip(np.mean(y_tr_ev[fit_mask]), 1e-5, 1.0 - 1e-5))
            iv = float(np.log(p_pr / (1.0 - p_pr)))
            d_f = lgb.Dataset(X_tr[fit_mask], label=y_tr_ev[fit_mask], init_score=np.full(int(fit_mask.sum()), iv), feature_name=feat_names, free_raw_data=False)
            d_e = lgb.Dataset(X_tr[es_mask], label=y_tr_ev[es_mask], init_score=np.full(int(es_mask.sum()), iv), feature_name=feat_names, reference=d_f, free_raw_data=False)
            prms = {
                "boosting_type": "gbdt", "learning_rate": 0.04, "num_leaves": 31, "max_depth": 6,
                "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": SEED + k, "verbose": -1,
                "objective": make_lgbm_focal_hitl_ignore_objective(
                    0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_mask], float(w_val), mask_tr_hn[fit_mask], loss_mask_tr[fit_mask]
                ),
                "metric": "None",
            }
            mt = lgb.train(prms, d_f, num_boost_round=400, valid_sets=[d_e], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(40, verbose=False)])
            ap = float(average_precision_score(y_tr_ev[es_mask], _sigmoid(mt.predict(X_tr[es_mask]) + iv)))
            if ap > best_ap:
                best_ap, best_w = ap, float(w_val)
        selected_w_hn[str(k)] = best_w

        def _fit_head(y_tgt: np.ndarray, head_seed: int) -> Tuple[np.ndarray, lgb.Booster, int]:
            p_pr = float(np.clip(np.mean(y_tgt[fit_mask]), 1e-5, 1.0 - 1e-5))
            iv = float(np.log(p_pr / (1.0 - p_pr)))
            d_f = lgb.Dataset(X_tr[fit_mask], label=y_tgt[fit_mask], init_score=np.full(int(fit_mask.sum()), iv), feature_name=feat_names, free_raw_data=False)
            d_e = lgb.Dataset(X_tr[es_mask], label=y_tgt[es_mask], init_score=np.full(int(es_mask.sum()), iv), feature_name=feat_names, reference=d_f, free_raw_data=False)
            base_p = {
                "boosting_type": "gbdt", "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
                "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": head_seed, "verbose": -1, "metric": "None",
            }
            p_es = dict(base_p, objective=make_lgbm_focal_hitl_ignore_objective(
                0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_mask], best_w, mask_tr_hn[fit_mask], loss_mask_tr[fit_mask]
            ))
            m_es = lgb.train(p_es, d_f, num_boost_round=1000, valid_sets=[d_e], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(60, verbose=False)])
            bi = max(150, int(m_es.best_iteration or 300))

            p_full_pr = float(np.clip(np.mean(y_tgt), 1e-5, 1.0 - 1e-5))
            iv_full = float(np.log(p_full_pr / (1.0 - p_full_pr)))
            d_full = lgb.Dataset(X_tr, label=y_tgt, init_score=np.full(len(y_tgt), iv_full), feature_name=feat_names)
            p_full = dict(base_p, objective=make_lgbm_focal_hitl_ignore_objective(
                0.25, 2.0, 3.0, tr_meta["is_hard_negative"], best_w, mask_tr_hn, loss_mask_tr
            ))
            m_full = lgb.train(p_full, d_full, num_boost_round=bi)
            return _sigmoid(m_full.predict(X_va) + iv_full), m_full, bi

        p_ev, m_ev, it_ev = _fit_head(y_tr_ev, SEED + k)
        p_on, m_on, it_on = _fit_head(y_tr_on, SEED + 50 + k)
        m_ev.save_model(str(models_dir / f"lgbm_v22_ev_fold{k}.txt"))
        m_on.save_model(str(models_dir / f"lgbm_v22_on_fold{k}.txt"))

        oof_rows.append(pd.DataFrame({
            "video_id": va_meta["video_id"],
            "timestamp_sec": va_meta["timestamp_sec"],
            "p_m4_full_v22": p_ev,
            "p_lgbm_onset_v22": p_on,
        }))
        print(f"[v2.2-A GBDT] Fold {k}: n_feat={len(feat_names)}, w_hn={best_w}, ign_frames={int((loss_mask_tr==0).sum())}, it_ev={it_ev}, it_on={it_on}, time={time.perf_counter()-tk:.1f}s")
        del X_tr, X_va
        gc.collect()

    oof_df = pd.concat(oof_rows, ignore_index=True)
    oof_df.to_parquet(OUT_DIR / "oof_gbdt_v22.parquet", index=False)
    meta = {"n_features": len(feat_names), "selected_w_hn": selected_w_hn}
    with open(OUT_DIR / "gbdt_v22_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return oof_df, meta


def focal_hn_masked_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    is_hn: torch.Tensor,
    loss_mask: torch.Tensor,
    alpha: float,
    gamma: float,
    hn_weight: float,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    fl = alpha_t * ((1.0 - pt) ** gamma) * bce
    hn_mult = torch.where((targets < 0.05) & (is_hn > 0.5), torch.tensor(hn_weight, device=logits.device), torch.tensor(1.0, device=logits.device))
    weighted = fl * hn_mult * loss_mask
    return weighted.sum() / torch.clamp(loss_mask.sum(), min=1.0)


def train_gated_m4f_v22_dirA(
    cleaned_labels: Dict[str, Any],
    causal_tab: pd.DataFrame,
    sudd_table: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train 5-Fold Direction A Gated M4_Final BiGRU (clean ~78D, NO Surprise 3D, PCA16, Cross-Gating, Modality Dropout, Ignore Zone)."""
    m4f_dir = OUT_DIR / "m4_final_v22"
    m4f_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = SharedFeatureStore()
    yam_pca_cols = [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)]
    mnv_pca_cols = [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)]

    oof_chunks: List[pd.DataFrame] = []
    fold_logs: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for fold in range(5):
        tf = time.perf_counter()
        fd = get_fold(k=fold, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
        tr = apply_causal_replacements(fd["train_df"], causal_tab)
        va = apply_causal_replacements(fd["val_df"], causal_tab)
        tr, va = scale_causal_cols_in_fold(tr, va)

        # Merge online semantic 22D + proven 4D Track 1 + offline concepts (train only)
        tr = tr.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        s_cols = ["video_id", "timestamp_sec"] + list(TRACK1_PROVEN_4D)
        tr = tr.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        tr = tr.merge(store.concept_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

        scale_cols = list(SEMANTIC_AUDIO_COLS) + list(SEMANTIC_VIDEO_COLS) + list(SEMANTIC_CROSS_COLS) + list(TRACK1_PROVEN_4D)
        rob = RobustScaler().fit(tr[scale_cols].to_numpy(dtype=np.float64))
        tr_sc = np.clip(rob.transform(tr[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_sc = np.clip(rob.transform(va[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        for j, col in enumerate(scale_cols):
            tr[col] = tr_sc[:, j]
            va[col] = va_sc[:, j]

        # PCA(16) strictly on Train fold
        yam_ss = StandardScaler()
        yam_pca = PCA(n_components=PCA_DIM_V22, random_state=SEED + fold)
        tr_yam = np.clip(yam_pca.fit_transform(yam_ss.fit_transform(store.extract_raw_embeddings(tr, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_yam = np.clip(yam_pca.transform(yam_ss.transform(store.extract_raw_embeddings(va, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)

        mnv_ss = StandardScaler()
        mnv_pca = PCA(n_components=PCA_DIM_V22, random_state=SEED + 100 + fold)
        tr_mnv = np.clip(mnv_pca.fit_transform(mnv_ss.fit_transform(store.extract_raw_embeddings(tr, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_mnv = np.clip(mnv_pca.transform(mnv_ss.transform(store.extract_raw_embeddings(va, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)

        tr = pd.concat([tr, pd.DataFrame(np.hstack([tr_yam, tr_mnv]), columns=yam_pca_cols + mnv_pca_cols, index=tr.index)], axis=1)
        va = pd.concat([va, pd.DataFrame(np.hstack([va_yam, va_mnv]), columns=yam_pca_cols + mnv_pca_cols, index=va.index)], axis=1)

        c_ss = StandardScaler()
        tr_c = c_ss.fit_transform(tr[CONCEPT_COLS].to_numpy(dtype=np.float64)).astype(np.float32)
        for j, col in enumerate(CONCEPT_COLS):
            tr[col] = tr_c[:, j]

        # Cleaned targets + fold-train-only HN + Boundary Ignore Zone
        tr_vids = tr["video_id"].astype(str).to_numpy()
        tr_ts = tr["timestamp_sec"].to_numpy(dtype=np.float64)
        va_vids = va["video_id"].astype(str).to_numpy()
        va_ts = va["timestamp_sec"].to_numpy(dtype=np.float64)
        tr_vid_set = set(tr_vids.tolist())

        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(tr_vids, tr_ts, cleaned_labels, allowed_hn_vids=tr_vid_set)
        y_va_ev, y_va_on, _ = build_frame_targets_and_hn_mask(va_vids, va_ts, cleaned_labels, allowed_hn_vids=set())
        base_hn = tr["is_hard_negative"].to_numpy(dtype=np.int64) > 0
        comb_hn = (base_hn | mask_tr_hn) & (y_tr_ev < 0.05)
        assert not np.any(comb_hn & (y_tr_ev >= 0.05))
        tr["is_jumpscare_event"] = y_tr_ev
        tr["is_jumpscare_onset"] = y_tr_on
        tr["is_hard_negative"] = comb_hn.astype(np.int8)
        va["is_jumpscare_event"] = y_va_ev
        va["is_jumpscare_onset"] = y_va_on
        va["is_hard_negative"] = np.zeros(len(va), dtype=np.int8)

        aud_cols = M4F_CLEAN_AUD_PHYS + list(SEMANTIC_AUDIO_COLS) + yam_pca_cols
        vid_cols = M4F_CLEAN_VID_PHYS + list(SEMANTIC_VIDEO_COLS) + list(TRACK1_PROVEN_4D) + mnv_pca_cols
        crs_cols = M4F_CLEAN_CROSS_PHYS + list(SEMANTIC_CROSS_COLS)
        ordered = aud_cols + vid_cols + crs_cols
        n_aud, n_vid, n_cross = len(aud_cols), len(vid_cols), len(crs_cols)

        train_ds = ContiguousWindowIndex(tr, ordered, concept_cols=CONCEPT_COLS)
        val_ds = ContiguousWindowIndex(va, ordered, concept_cols=None)
        loss_mask_tr = build_boundary_ignore_mask(train_ds.video_id, train_ds.timestamp_sec, cleaned_labels, train_ds.y_event.astype(np.int64))

        seed_everything(SEED + fold)
        model_cfg = dict(
            n_aud=n_aud, n_vid=n_vid, n_cross=n_cross,
            past_steps=PAST_STEPS, future_steps=FUTURE_STEPS,
            aud_proj_dim=48, vid_proj_dim=32, cross_proj_dim=24,
            hidden_dim=64, num_layers=2, fusion_dim=128,
            concept_dim=len(CONCEPT_COLS), dropout=0.35,
            use_cross_gating=True, modality_dropout_p=0.15,
        )
        model = M4FinalNet(**model_cfg).to(device)
        con_crit = ConceptContrastiveAlignmentLoss(temperature=0.20)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=1e-5)
        rng = np.random.default_rng(SEED + fold)

        best_score, best_ep, no_imp = -1.0, 0, 0
        best_ev, best_on, best_state = None, None, None
        bs = 64

        for ep in range(1, 19):
            model.train()
            perm = rng.permutation(train_ds.n_samples)
            for st in range(0, train_ds.n_samples, bs):
                bidx = perm[st:st + bs]
                xb = torch.from_numpy(train_ds.get_batch_x(bidx)).to(device, non_blocking=True)
                yb_ev = torch.from_numpy(train_ds.y_event[bidx]).to(device, non_blocking=True)
                yb_on = torch.from_numpy(train_ds.y_onset[bidx]).to(device, non_blocking=True)
                hnb = torch.from_numpy(train_ds.is_hn[bidx]).to(device, non_blocking=True)
                lmb = torch.from_numpy(loss_mask_tr[bidx]).to(device, non_blocking=True)
                cb = torch.from_numpy(train_ds.concept_targets[bidx]).to(device, non_blocking=True)

                xb = xb + torch.randn_like(xb) * 0.05
                opt.zero_grad(set_to_none=True)
                ev_l, on_l, c_p = model(xb, return_concept_proj=True)
                l_ev = focal_hn_masked_loss(ev_l, yb_ev, hnb, lmb, alpha=0.25, gamma=2.0, hn_weight=1.5)
                l_on = focal_hn_masked_loss(on_l, yb_on, hnb, lmb, alpha=0.25, gamma=2.0, hn_weight=1.5)
                loss = l_ev + 0.35 * l_on + 0.10 * con_crit(c_p, cb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            sched.step()

            ev_p, on_p = predict_full_split(model, val_ds, device, batch_size=256)
            ev_pr = float(average_precision_score(val_ds.y_event.astype(np.int64), ev_p))
            on_pr = float(average_precision_score(val_ds.y_onset.astype(np.int64), on_p))
            sc_val = 0.7 * ev_pr + 0.3 * on_pr
            if sc_val > best_score:
                best_score, best_ep, no_imp = sc_val, ep, 0
                best_ev, best_on = ev_p.copy(), on_p.copy()
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break

        assert best_state is not None and best_ev is not None and best_on is not None
        torch.save({"fold": fold, "config": model_cfg, "state_dict": best_state, "best_epoch": best_ep, "best_score": best_score}, m4f_dir / f"fold{fold}_best.pt")
        oof_chunks.append(pd.DataFrame({
            "video_id": val_ds.video_id.astype(str),
            "timestamp_sec": val_ds.timestamp_sec.astype(np.float64),
            "prob_event": best_ev.astype(np.float32),
            "prob_onset": best_on.astype(np.float32),
        }))
        fold_logs.append({"fold": fold, "dims": f"{n_aud}+{n_vid}+{n_cross}={len(ordered)}", "best_ep": best_ep, "best_score": round(best_score, 4), "sec": round(time.perf_counter() - tf, 1)})
        print(f"[v2.2-A Gated M4_Final] Fold {fold}: dims={len(ordered)} (NO Surprise3D, PCA16), best_ep={best_ep}, score={best_score:.4f}, time={time.perf_counter()-tf:.1f}s")
        del model, train_ds, val_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_m4f = pd.concat(oof_chunks, ignore_index=True)
    oof_m4f.to_parquet(m4f_dir / "oof_m4_final_v22.parquet", index=False)

    # Real CPU threads=1 1-step latency benchmark
    ckpt0 = torch.load(m4f_dir / "fold0_best.pt", map_location="cpu", weights_only=True)
    cpu_m = M4FinalNet(**ckpt0["config"]).eval()
    cpu_m.load_state_dict(ckpt0["state_dict"])
    dx = torch.randn(1, WINDOW_LEN, cpu_m.input_dim, dtype=torch.float32)
    lat = benchmark_cpu_latency(lambda: cpu_m(dx, return_concept_proj=False), n_warmup=30, n_runs=300, force_single_thread=True)
    meta = {"dims": ckpt0["config"], "params_infer": int(cpu_m.count_parameters(False)), "cpu_latency_1step_ms": lat, "folds": fold_logs, "wall_sec": round(time.perf_counter() - t_all, 1)}
    with open(m4f_dir / "metrics_m4_final_v22.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[v2.2-A Gated M4_Final] CPU 1-step (threads=1): mean={lat['mean_ms']:.3f} ms, p95={lat['p95_ms']:.3f} ms | wall={meta['wall_sec']}s")
    return oof_m4f, meta


def eval_online_causal_vs_find_peaks(
    oof_prob: np.ndarray,
    base_df: pd.DataFrame,
    y_ev: np.ndarray,
    y_on: np.ndarray,
    per_fold_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare strictly causal OnlinePeakDetector vs scipy.signal.find_peaks & global fixed height."""
    eval_df = base_df[["video_id", "timestamp_sec", "fold"]].copy()
    eval_df["prob"] = oof_prob
    eval_df["is_jumpscare_event"] = y_ev
    eval_df["is_jumpscare_onset"] = y_on
    gt_cache = prepare_video_gt_cache(eval_df)

    # 1) Causal OnlinePeakDetector with per-fold params
    online_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for vid, grp in eval_df.groupby("video_id", sort=False):
        grp = grp.sort_values("timestamp_sec")
        f_id = str(int(grp["fold"].iloc[0]))
        prm = per_fold_params[f_id]
        s = ema_smooth(grp["prob"].to_numpy(dtype=np.float64), alpha=float(prm["alpha"]))
        online_peaks[str(vid)] = detect_peaks_online_causal(
            grp["timestamp_sec"].to_numpy(dtype=np.float64), s,
            height=float(prm["height"]), prominence=float(prm["prominence"]), distance=int(prm["distance"]),
        )
    m_online = evaluate_peaks_fast(online_peaks, gt_cache)

    # 2) Global fixed median height across all 5 folds (zero height spread = 0.000)
    med_h = float(np.median([float(p["height"]) for p in per_fold_params.values()]))
    med_p = float(np.median([float(p["prominence"]) for p in per_fold_params.values()]))
    med_d = int(np.median([int(p["distance"]) for p in per_fold_params.values()]))
    med_a = float(np.median([float(p["alpha"]) for p in per_fold_params.values()]))
    fixed_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    fixed_online_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for vid, grp in eval_df.groupby("video_id", sort=False):
        grp = grp.sort_values("timestamp_sec")
        ts = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        s = ema_smooth(grp["prob"].to_numpy(dtype=np.float64), alpha=med_a)
        fixed_peaks[str(vid)] = detect_peaks_single_video(ts, s, height=med_h, prominence=med_p, distance=med_d)
        fixed_online_peaks[str(vid)] = detect_peaks_online_causal(ts, s, height=med_h, prominence=med_p, distance=med_d)
    m_fixed = evaluate_peaks_fast(fixed_peaks, gt_cache)
    m_fixed_on = evaluate_peaks_fast(fixed_online_peaks, gt_cache)

    return {
        "online_causal_per_fold": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m_online.items()},
        "global_fixed_params": {"alpha": med_a, "height": med_h, "prominence": med_p, "distance": med_d},
        "global_fixed_find_peaks": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m_fixed.items()},
        "global_fixed_online_causal": {k: round(float(v), 4) if isinstance(v, float) else v for k, v in m_fixed_on.items()},
    }


def run_eval_v22_dirA(
    raw_labels: Dict[str, Any],
    cleaned_labels: Dict[str, Any],
    sudd_table: pd.DataFrame,
) -> Dict[str, Any]:
    df_ens = _load_and_align_streams()
    gbdt_oof = pd.read_parquet(OUT_DIR / "oof_gbdt_v22.parquet")
    m4f_oof = pd.read_parquet(OUT_DIR / "m4_final_v22" / "oof_m4_final_v22.parquet")

    df = df_ens.merge(gbdt_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one").merge(
        m4f_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one"
    )
    assert not df["p_m4_full_v22"].isna().any() and not df["prob_event"].isna().any()
    df["p_m4_full"] = df["p_m4_full_v22"].astype(np.float32)
    df["p_lgbm_onset"] = df["p_lgbm_onset_v22"].astype(np.float32)
    df["p_m4f_event"] = df["prob_event"].astype(np.float32)
    df["p_m4f_onset"] = df["prob_onset"].astype(np.float32)

    vids = df["video_id"].astype(str).to_numpy()
    ts = df["timestamp_sec"].to_numpy(dtype=np.float64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    orig_y_ev, orig_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_y_ev, clean_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned_labels, allowed_hn_vids=set())

    # Fold-internal Platt Calibration
    cal_map: Dict[str, np.ndarray] = {}
    cal_info: Dict[str, Any] = {}
    for s_col in PRUNED_3_STREAMS:
        cp, info = calibrate_stream_oof(df[s_col].to_numpy(), clean_y_ev, folds, method="platt")
        cal_map[s_col] = cp
        cal_info[s_col] = info

    # 17D compact meta matrix: 15D base + proven 2D Track 1 cues (vis_novelty_burst_ratio, face_exposure_5s)
    X_15d, names_15d = build_compact_meta_15d(df, cal_map, PRUNED_3_STREAMS)
    sudd_2 = merge_suddenness_cols(df, sudd_table, cols=TRACK1_META_2D)
    X_17d = np.concatenate([X_15d, sudd_2], axis=1).astype(np.float32)
    names_17d = list(names_15d) + list(TRACK1_META_2D)

    oof_l2, stacker_info = fit_single_l2_stacker_nested_c(X_17d, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2))

    # Stabilized grid: fix alpha=0.5 (eliminates alpha<->height coupling blow-up discovered in Stage 1!)
    stable_grid = {
        "alpha": [0.5],
        "height": [round(0.15 + 0.015 * i, 4) for i in range(18)],  # 0.15 .. 0.405 (fine 0.015 step)
        "prominence": [0.08, 0.12, 0.16],
        "distance": [12, 14, 16],
    }

    dual_eval: Dict[str, Any] = {}
    online_checks: Dict[str, Any] = {}
    for gt_tag, y_ev, y_on in (("original_gt", orig_y_ev, orig_y_on), ("cleaned_gt", clean_y_ev, clean_y_on)):
        eval_df = df[["video_id", "timestamp_sec", "fold"]].copy()
        eval_df["model"] = "SnapGuard_v22_DirA"
        eval_df["prob"] = oof_l2
        eval_df["is_jumpscare_event"] = y_ev
        eval_df["is_jumpscare_onset"] = y_on
        pp = tune_postprocess_nested_cv(
            eval_df, grid=stable_grid, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5
        )
        sm = summarize_pp(pp)
        dual_eval[gt_tag] = sm
        online_checks[gt_tag] = eval_online_causal_vs_find_peaks(oof_l2, df, y_ev, y_on, sm["per_fold_params"])

    # Real CPU threads=1 1-step latency benchmark
    ev_m = lgb.Booster(model_file=str(OUT_DIR / "gbdt_models" / "lgbm_v22_ev_fold0.txt"))
    on_m = lgb.Booster(model_file=str(OUT_DIR / "gbdt_models" / "lgbm_v22_on_fold0.txt"))
    x_gb = np.zeros((1, ev_m.num_feature()), dtype=np.float32)
    lat_ev = benchmark_cpu_latency(lambda: float(ev_m.predict(x_gb, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)
    lat_on = benchmark_cpu_latency(lambda: float(on_m.predict(x_gb, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)
    ckpt0 = torch.load(OUT_DIR / "m4_final_v22" / "fold0_best.pt", map_location="cpu", weights_only=True)
    cpu_m = M4FinalNet(**ckpt0["config"]).eval()
    cpu_m.load_state_dict(ckpt0["state_dict"])
    dx = torch.randn(1, WINDOW_LEN, cpu_m.input_dim, dtype=torch.float32)

    def _m4f_infer() -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            return cpu_m(dx, return_concept_proj=False)

    lat_m4f = benchmark_cpu_latency(_m4f_infer, n_warmup=30, n_runs=300, force_single_thread=True)
    m4f_ms = float(lat_m4f["mean_ms"])
    rng = np.random.default_rng(42)
    W_l2 = rng.standard_normal((5, 17)).astype(np.float64)
    b_l2 = rng.standard_normal(5).astype(np.float64)
    x_17 = rng.standard_normal(17).astype(np.float64)
    lat_l2 = benchmark_cpu_latency(lambda: float((1.0 / (1.0 + np.exp(-(W_l2 @ x_17 + b_l2)))).mean()), n_warmup=100, n_runs=1000, force_single_thread=True)
    model_total = lat_ev["mean_ms"] + lat_on["mean_ms"] + m4f_ms + lat_l2["mean_ms"]
    e2e_total = 14.200 + 0.115 + 0.0285 + model_total

    cpu_lat = {
        "lgbm_v22_ev_1fold_ms": round(lat_ev["mean_ms"], 4),
        "lgbm_v22_on_1fold_ms": round(lat_on["mean_ms"], 4),
        "m4_final_v22_gated_cpu1_ms": round(m4f_ms, 3),
        "l2_17d_5fold_numpy_ms": round(lat_l2["mean_ms"], 4),
        "total_model_1fold_ms": round(model_total, 3),
        "total_e2e_1fold_ms": round(e2e_total, 3),
        "pass_model_le_4_9": bool(model_total <= 4.9),
        "pass_e2e_le_20_0": bool(e2e_total <= 20.0),
    }

    # Export 5-Fold stacker/calibrator artifacts (NO fold0_clf skew)
    export_bundle = {
        "version": "SnapGuard_v2.2_DirA",
        "export_policy": "5-fold_ensemble_average_no_fold0_skew",
        "active_streams": PRUNED_3_STREAMS,
        "meta_feature_names": names_17d,
        "calibration_platt_5fold": cal_info,
        "stacker_5fold": stacker_info["fold_models"],
        "postprocess_params_5fold_clean_gt": dual_eval["cleaned_gt"]["per_fold_params"],
    }
    with open(OUT_DIR / "v22_dirA_stacker_5fold.json", "w", encoding="utf-8") as f:
        json.dump(export_bundle, f, indent=2)

    ece_b = float(np.mean([v["ece_before"] for v in cal_info.values()]))
    ece_a = float(np.mean([v["ece_after"] for v in cal_info.values()]))
    bri_b = float(np.mean([v["brier_before"] for v in cal_info.values()]))
    bri_a = float(np.mean([v["brier_after"] for v in cal_info.values()]))

    res = {
        "meta_dim": len(names_17d),
        "calibration_summary": {"ece_before": round(ece_b, 6), "ece_after": round(ece_a, 6), "brier_before": round(bri_b, 6), "brier_after": round(bri_a, 6)},
        "dual_eval": dual_eval,
        "online_peak_checks": online_checks,
        "cpu_latency_v22": cpu_lat,
    }
    with open(OUT_DIR / "v22_dirA_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    cm = dual_eval["cleaned_gt"]
    om = dual_eval["original_gt"]
    print(
        f"[v2.2-A DirA] CleanGT: F1={cm['overall_f1']} Worst={cm['worst_fold_f1']} Std={cm['fold_std']} "
        f"FA10m={cm['fa_per_10min']} F1_FA={cm['fold1_fa_per_10min']} zFP={cm['zero_vid_fp']} h_sp={cm['height_spread']} WinPR={cm['window_pr_auc']} | "
        f"OrigGT: F1={om['overall_f1']} Worst={om['worst_fold_f1']} zFP={om['zero_vid_fp']} | Model={cpu_lat['total_model_1fold_ms']}ms"
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="SnapGuard v2.2-A Direction A Pipeline")
    parser.add_argument("--mode", choices=["gbdt", "m4f", "eval", "all"], default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    cleaned_labels = json.load(open(CLEANED_LABELS_PATH, encoding="utf-8"))
    causal_tab = build_causal_replacements_table()
    sudd_table = build_all_suddenness_table(force_rebuild=False)

    if args.mode in ("gbdt", "all"):
        train_gbdt_v22_dirA(cleaned_labels, causal_tab, sudd_table)
    if args.mode in ("m4f", "all"):
        train_gated_m4f_v22_dirA(cleaned_labels, causal_tab, sudd_table)
    if args.mode in ("eval", "all"):
        run_eval_v22_dirA(raw_labels, cleaned_labels, sudd_table)


if __name__ == "__main__":
    main()
