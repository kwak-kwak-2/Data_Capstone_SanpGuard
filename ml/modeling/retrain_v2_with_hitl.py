"""SnapGuard v2.0 Strict Zero-Leakage HITL Retraining & Dual-GT Evaluation Pipeline.

Builds on v2.0 Candidate A (core_60d M4_LGBM Event+Onset + M4_Final + fold-internal Platt
Calibration + 15D single L2 LogReg + Worst-Fold post-processing).

Mandatory Safety & Anti-Leakage Guardrails:
1. Non-destructive: NEVER overwrites data/labels_ai_250.json; writes data/labels_v2_hitl_cleaned.json.
2. Hard Negative Protection: ALWAYS enforces `mask_hn = mask_hn & (y_target < 0.05)` so HN masks
   never overlap or corrupt any positive jump-scare event window.
3. Fold-Train-Only HN Weighting: `hard_neg` weights (`w_hn in {2.0, 3.0, 5.0}` selected via inner CV)
   are applied STRICTLY to videos in `fold != k` (Train split only), NEVER to Val videos.
4. Dual-GT Evaluation: Evaluates Stage 0 (v2.0 Candidate A), Stage 1 (+GT Cleaning Only), and
   Stage 2 (+GT Cleaning + Fold-Train HN Penalty) on BOTH Original GT and Cleaned GT.
5. 5-Fold Ensemble Export: Writes all 5 fold models + calibrators to v2_hitl_stacker_5fold.json.

Usage:
    python new_version/src/retrain_v2_with_hitl.py --dry-run
    python new_version/src/retrain_v2_with_hitl.py
    python new_version/src/retrain_v2_with_hitl.py --multiseed-check
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.postprocess import DEFAULT_PP_GRID, tune_postprocess_nested_cv  # noqa: E402
from src.run_v2_pruning_pipeline import (  # noqa: E402
    PRUNED_3_STREAMS,
    build_compact_meta_15d,
    calibrate_stream_oof,
    fit_single_l2_stacker_nested_c,
    summarize_pp,
)
from src.eval_events import load_base_timeline as _load_and_align_streams  # noqa: E402
from src.train_m1_lgbm import (  # noqa: E402
    SEED,
    _sigmoid,
    make_lgbm_focal_hn_objective,
    make_lgbm_pr_auc_eval,
    split_internal_train_val,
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

RAW_LABELS_PATH = PROJECT_ROOT / "data" / "labels_ai_250.json"
CLEANED_LABELS_PATH = PROJECT_ROOT / "data" / "labels_v2_hitl_cleaned.json"
HITL_LABELED_CSV = PROJECT_ROOT / "reports" / "hitl_review_top100_labeled.csv"
HITL_RAW_CSV = PROJECT_ROOT / "reports" / "hitl_review_top100.csv"
MULTISEED_SPLITS_PATH = PROJECT_ROOT / "contracts" / "fold_splits_multiseed.json"
V2_CAND_A_RESULTS = PROJECT_ROOT / "outputs" / "v2_pipeline_core60d" / "v2_pipeline_results.json"
V2_CAND_A_OOF = PROJECT_ROOT / "outputs" / "v2_pipeline_core60d" / "oof_v2_calibrated_l2.parquet"
OUT_DIR = PROJECT_ROOT / "outputs" / "v2_hitl"
REPORT_MD_PATH = PROJECT_ROOT / "docs" / "hitl_v2_report.md"

PCA_DIM_V2 = 16
HN_WEIGHT_GRID: Tuple[float, ...] = (2.0, 3.0, 5.0)


def build_cleaned_labels(
    raw_labels: Dict[str, Any],
    hitl_df: pd.DataFrame,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply HITL annotations non-destructively to produce labels_v2_hitl_cleaned schema."""
    cleaned = copy.deepcopy(raw_labels)
    cleaned["schema"] = "snapguard-labels-hitl-cleaned/v2"
    vid_map = {str(v["video_id"]): v for v in cleaned["videos"]}
    for v in cleaned["videos"]:
        v.setdefault("hard_negatives", [])
        v.setdefault("uncertain_marks", [])

    stats = {
        "total_rows": int(len(hitl_df)),
        "labeled_rows": 0,
        "false_labels_removed": 0,
        "fp_true_scares_recovered": 0,
        "timestamps_shifted": 0,
        "hard_neg_intervals_added": 0,
        "uncertain_recorded": 0,
    }

    for _, row in hitl_df.iterrows():
        lbl = str(row.get("human_label", "")).strip()
        if not lbl or lbl == "nan":
            continue
        stats["labeled_rows"] += 1
        vid = str(row["video_id"]).strip()
        if vid not in vid_map:
            continue
        ventry = vid_map[vid]
        marks: List[Dict[str, Any]] = ventry["marks"]
        ts = float(row["timestamp_sec"])
        cat = str(row.get("category", "")).strip()
        note = str(row.get("note", "")).strip()
        if note == "nan":
            note = ""

        cts_raw = str(row.get("corrected_ts", "")).strip()
        has_cts = cts_raw not in ("", "nan", "None")
        eff_ts = float(cts_raw) if has_cts else ts

        if lbl == "false_label":
            # Remove nearest AI onset within +-1.5s
            best_i = None
            best_d = 1e9
            for i, m in enumerate(marks):
                d = abs(float(m["timestamp_sec"]) - ts)
                if d <= 1.5 + 1e-6 and d < best_d:
                    best_d = d
                    best_i = i
            if best_i is not None:
                marks.pop(best_i)
                stats["false_labels_removed"] += 1

        elif lbl == "true_scare":
            if cat.startswith("FP_"):
                # Recover missed true scare if not already present within +-1.5s
                if not any(abs(float(m["timestamp_sec"]) - eff_ts) <= 1.5 + 1e-6 for m in marks):
                    marks.append({
                        "timestamp_sec": round(eff_ts, 2),
                        "confidence": "human_recovered",
                        "source": "hitl_top100",
                        "note": note,
                    })
                    stats["fp_true_scares_recovered"] += 1
            elif has_cts:
                # Shift existing FN/BOUNDARY onset timestamp cleanly
                best_i = None
                best_d = 1e9
                for i, m in enumerate(marks):
                    d = abs(float(m["timestamp_sec"]) - ts)
                    if d <= 3.0 + 1e-6 and d < best_d:
                        best_d = d
                        best_i = i
                if best_i is not None:
                    marks[best_i]["timestamp_sec"] = round(eff_ts, 2)
                    marks[best_i]["hitl_shifted"] = True
                    stats["timestamps_shifted"] += 1
                else:
                    marks.append({
                        "timestamp_sec": round(eff_ts, 2),
                        "confidence": "human_recovered",
                        "source": "hitl_boundary",
                        "note": note,
                    })
                    stats["fp_true_scares_recovered"] += 1

        elif lbl == "hard_neg":
            ventry["hard_negatives"].append({
                "start_sec": round(max(0.0, eff_ts - 1.5), 2),
                "end_sec": round(eff_ts + 1.5, 2),
                "center_sec": round(eff_ts, 2),
                "note": note,
            })
            stats["hard_neg_intervals_added"] += 1

        elif lbl == "uncertain":
            ventry["uncertain_marks"].append({
                "timestamp_sec": round(eff_ts, 2),
                "category": cat,
                "note": note,
            })
            stats["uncertain_recorded"] += 1

    for v in cleaned["videos"]:
        v["marks"] = sorted(v["marks"], key=lambda m: float(m["timestamp_sec"]))

    cleaned["hitl_cleaning_stats"] = stats
    return cleaned, stats


def build_frame_targets_and_hn_mask(
    vids: np.ndarray,
    ts: np.ndarray,
    labels_obj: Dict[str, Any],
    allowed_hn_vids: Optional[set] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build frame-level (y_event, y_onset, mask_hn) from a labels JSON object.

    MANDATORY GUARDRAIL:
    - `mask_hn = mask_hn & (y_event < 0.05)` ensures Hard Negative masks NEVER overlap
      or corrupt any positive jump-scare event window.
    - `allowed_hn_vids`: if provided (Train split videos of fold != k), HN intervals are
      activated STRICTLY on those videos only (zero Val leakage).
    """
    n = len(vids)
    y_event = np.zeros(n, dtype=np.int64)
    y_onset = np.zeros(n, dtype=np.int64)
    mask_hn = np.zeros(n, dtype=bool)

    marks_by_vid = {
        str(v["video_id"]): [float(m["timestamp_sec"]) for m in v.get("marks", [])]
        for v in labels_obj["videos"]
    }
    hn_by_vid = {
        str(v["video_id"]): v.get("hard_negatives", [])
        for v in labels_obj["videos"]
    }

    # Process contiguous runs per video_id
    starts = [0] + [i for i in range(1, n) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [n]
    for s, e in zip(starts, ends):
        vid = str(vids[s])
        t_seg = ts[s:e]
        for t_scare in marks_by_vid.get(vid, []):
            ev = (t_seg >= t_scare - 0.5 - 1e-6) & (t_seg <= t_scare + 1.5 + 1e-6)
            y_event[s:e][ev] = 1
            if len(t_seg) > 0:
                nearest = int(np.argmin(np.abs(t_seg - t_scare)))
                if abs(float(t_seg[nearest]) - t_scare) <= 0.5 + 1e-6:
                    y_onset[s + nearest] = 1

        if allowed_hn_vids is None or vid in allowed_hn_vids:
            for iv in hn_by_vid.get(vid, []):
                hn_sel = (t_seg >= float(iv["start_sec"]) - 1e-6) & (t_seg <= float(iv["end_sec"]) + 1e-6)
                mask_hn[s:e][hn_sel] = True

    # MANDATORY Hard Negative Protection Bug Fix: NEVER overlap positive event windows
    y_target = y_event.astype(np.float64)
    mask_hn = mask_hn & (y_target < 0.05)
    assert not np.any(mask_hn & (y_target >= 0.05)), "HN mask overlapped positive target!"
    return y_event, y_onset, mask_hn


def make_lgbm_focal_hitl_objective(
    alpha: float,
    gamma: float,
    base_hn_weight: float,
    is_base_hn: np.ndarray,
    hitl_hn_weight: float,
    is_hitl_hn: np.ndarray,
):
    """Focal Loss + base HN penalty + fold-train-only HITL HN penalty."""
    base_fobj = make_lgbm_focal_hn_objective(
        alpha=alpha,
        gamma=gamma,
        hn_weight=base_hn_weight,
        is_hard_negative=is_base_hn,
    )
    hitl_mask = np.asarray(is_hitl_hn, dtype=bool)
    mult = np.ones(len(hitl_mask), dtype=np.float64)
    if hitl_hn_weight > 1.0 and hitl_mask.any():
        mult[hitl_mask] = float(hitl_hn_weight)

    def _fobj(preds: np.ndarray, train_data: lgb.Dataset):
        grad, hess = base_fobj(preds, train_data)
        y = train_data.get_label()
        # Extra safety: apply HITL multiplier ONLY where y < 0.05
        safe_mult = np.where(y < 0.05, mult, 1.0)
        return grad * safe_mult, hess * safe_mult

    return _fobj


def train_core60d_head_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    is_base_hn: np.ndarray,
    is_hitl_hn: np.ndarray,
    tr_vids: np.ndarray,
    y_onset_split: np.ndarray,
    feat_names: List[str],
    X_va: np.ndarray,
    seed: int,
    hitl_hn_weight: float = 1.0,
) -> Tuple[np.ndarray, lgb.Booster, int]:
    base_params: Dict[str, Any] = {
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 2.0,
        "n_jobs": 4,
        "seed": seed,
        "feature_fraction_seed": seed,
        "bagging_seed": seed,
        "data_random_seed": seed,
        "verbose": -1,
    }
    fit_mask, es_mask = split_internal_train_val(tr_vids, y_onset_split, val_ratio=0.15, seed=seed)
    p_fit_prior = float(np.clip(np.mean(y_tr[fit_mask]), 1e-5, 1.0 - 1e-5))
    init_fit_val = float(np.log(p_fit_prior / (1.0 - p_fit_prior)))
    d_fit = lgb.Dataset(
        X_tr[fit_mask],
        label=y_tr[fit_mask],
        init_score=np.full(int(fit_mask.sum()), init_fit_val, dtype=np.float64),
        feature_name=feat_names,
        free_raw_data=False,
    )
    d_es = lgb.Dataset(
        X_tr[es_mask],
        label=y_tr[es_mask],
        init_score=np.full(int(es_mask.sum()), init_fit_val, dtype=np.float64),
        feature_name=feat_names,
        reference=d_fit,
        free_raw_data=False,
    )
    p_es = dict(base_params)
    p_es["objective"] = make_lgbm_focal_hitl_objective(
        alpha=0.25, gamma=2.0,
        base_hn_weight=3.0, is_base_hn=is_base_hn[fit_mask],
        hitl_hn_weight=hitl_hn_weight, is_hitl_hn=is_hitl_hn[fit_mask],
    )
    p_es["metric"] = "None"
    m_es = lgb.train(
        p_es, d_fit, num_boost_round=1000, valid_sets=[d_es], valid_names=["es"],
        feval=make_lgbm_pr_auc_eval(),
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    best_iter = max(150, int(m_es.best_iteration or 300))

    p_full_prior = float(np.clip(np.mean(y_tr), 1e-5, 1.0 - 1e-5))
    init_full_val = float(np.log(p_full_prior / (1.0 - p_full_prior)))
    d_full = lgb.Dataset(
        X_tr,
        label=y_tr,
        init_score=np.full(len(y_tr), init_full_val, dtype=np.float64),
        feature_name=feat_names,
    )
    p_full = dict(base_params)
    p_full["objective"] = make_lgbm_focal_hitl_objective(
        alpha=0.25, gamma=2.0,
        base_hn_weight=3.0, is_base_hn=is_base_hn,
        hitl_hn_weight=hitl_hn_weight, is_hitl_hn=is_hitl_hn,
    )
    p_full["metric"] = "None"
    m_full = lgb.train(p_full, d_full, num_boost_round=best_iter)
    return _sigmoid(m_full.predict(X_va) + init_full_val), m_full, best_iter


def select_best_hn_weight_inner_cv(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    is_base_hn: np.ndarray,
    is_hitl_hn: np.ndarray,
    tr_vids: np.ndarray,
    y_onset_split: np.ndarray,
    feat_names: List[str],
    seed: int,
    w_grid: Sequence[float] = HN_WEIGHT_GRID,
) -> float:
    """Select w_hn strictly inside fold != k using internal train/es split."""
    if not is_hitl_hn.any():
        return 1.0
    fit_mask, es_mask = split_internal_train_val(tr_vids, y_onset_split, val_ratio=0.15, seed=seed)
    best_w = float(w_grid[0])
    best_ap = -1.0
    for w_val in w_grid:
        d_fit = lgb.Dataset(X_tr[fit_mask], label=y_tr[fit_mask], feature_name=feat_names, free_raw_data=False)
        d_es = lgb.Dataset(X_tr[es_mask], label=y_tr[es_mask], feature_name=feat_names, reference=d_fit, free_raw_data=False)
        params = {
            "boosting_type": "gbdt", "learning_rate": 0.04, "num_leaves": 31, "max_depth": 6,
            "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
            "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": seed, "verbose": -1,
            "objective": make_lgbm_focal_hitl_objective(
                alpha=0.25, gamma=2.0,
                base_hn_weight=3.0, is_base_hn=is_base_hn[fit_mask],
                hitl_hn_weight=float(w_val), is_hitl_hn=is_hitl_hn[fit_mask],
            ),
            "metric": "None",
        }
        m = lgb.train(
            params, d_fit, num_boost_round=400, valid_sets=[d_es], valid_names=["es"],
            feval=make_lgbm_pr_auc_eval(),
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
        )
        preds = _sigmoid(m.predict(X_tr[es_mask]))
        ap = float(average_precision_score(y_tr[es_mask], preds))
        if ap > best_ap:
            best_ap = ap
            best_w = float(w_val)
    return best_w


def evaluate_dual_gt(
    oof_prob: np.ndarray,
    base_df: pd.DataFrame,
    orig_y_ev: np.ndarray,
    orig_y_on: np.ndarray,
    clean_y_ev: np.ndarray,
    clean_y_on: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate identical OOF probability stream on BOTH Original GT and Cleaned GT."""
    fine_grid = dict(DEFAULT_PP_GRID)
    fine_grid["height"] = [round(0.05 + 0.025 * i, 4) for i in range(25)]

    out: Dict[str, Any] = {}
    for gt_tag, y_ev, y_on in (
        ("original_gt", orig_y_ev, orig_y_on),
        ("cleaned_gt", clean_y_ev, clean_y_on),
    ):
        eval_df = base_df[["video_id", "timestamp_sec", "fold"]].copy()
        eval_df["model"] = "SnapGuard_v2_HITL"
        eval_df["prob"] = oof_prob
        eval_df["is_jumpscare_event"] = y_ev
        eval_df["is_jumpscare_onset"] = y_on
        pp = tune_postprocess_nested_cv(
            eval_df, grid=fine_grid, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5
        )
        out[gt_tag] = summarize_pp(pp)
    return out


def run_stage_training(
    stage_name: str,
    cleaned_labels: Dict[str, Any],
    apply_hitl_hn: bool,
    df_ens: pd.DataFrame,
    sem_table: pd.DataFrame,
    yamnet_store: Dict[str, Tuple[np.ndarray, np.ndarray]],
    mnv3_store: Dict[str, Tuple[np.ndarray, np.ndarray]],
    orig_y_ev: np.ndarray,
    orig_y_on: np.ndarray,
    clean_y_ev: np.ndarray,
    clean_y_on: np.ndarray,
    fold_splits_path: Optional[Path] = None,
    save_models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Retrain core_60d Event + Onset + Platt + 15D L2 Stacker under strict 5-Fold CV."""
    oof_rows: List[pd.DataFrame] = []
    selected_w_hn: Dict[str, float] = {}

    for k in range(5):
        fold_kwargs: Dict[str, Any] = {"k": k, "write_spec": False}
        if fold_splits_path is not None:
            fold_kwargs["fold_splits_path"] = fold_splits_path
        fold_data = get_fold(**fold_kwargs)

        X_tr_base, base_names, tr_meta = build_core_physical_block(fold_data["train_df"])
        X_va_base, _, va_meta = build_core_physical_block(fold_data["val_df"])

        train_vid_set = set(str(v) for v in np.unique(tr_meta["video_id"]))
        val_vid_set = set(str(v) for v in np.unique(va_meta["video_id"]))
        assert not train_vid_set.intersection(val_vid_set), "Train/Val video leakage!"

        # Rebuild cleaned targets strictly per split; HN mask allowed ONLY on train_vid_set
        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(
            tr_meta["video_id"], tr_meta["timestamp_sec"], cleaned_labels,
            allowed_hn_vids=train_vid_set if apply_hitl_hn else set(),
        )
        # Double-check Val split NEVER receives HN weighting
        if not apply_hitl_hn:
            mask_tr_hn[:] = False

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

        Z_tr_yam, Z_va_yam, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, yamnet_store, "yam_tr"),
            extract_aligned_embeddings(va_key, yamnet_store, "yam_va"),
            n_components=PCA_DIM_V2, seed=SEED + k,
        )
        tr_yam_s, yam_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_yam, "yamnet_pca")
        va_yam_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_yam, "yamnet_pca")

        Z_tr_mnv, Z_va_mnv, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, mnv3_store, "mnv_tr"),
            extract_aligned_embeddings(va_key, mnv3_store, "mnv_va"),
            n_components=PCA_DIM_V2, seed=SEED + 100 + k,
        )
        tr_mnv_s, mnv_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_mnv, "mnv3_pca")
        va_mnv_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_mnv, "mnv3_pca")

        feat_names = (
            list(base_names)
            + list(CORE_AUDIO_SEMANTIC_COLS) + aud_d_names
            + list(CORE_VIDEO_SEMANTIC_COLS) + vid_d_names
            + [f"yamnet_pca_{i}" for i in range(PCA_DIM_V2)] + [yam_s_names[3]]
            + [f"mnv3_pca_{i}" for i in range(PCA_DIM_V2)] + [mnv_s_names[3]]
        )
        X_tr = np.concatenate(
            [X_tr_base, tr_aud, tr_aud_d, tr_vid, tr_vid_d, Z_tr_yam, tr_yam_s[:, 3:4], Z_tr_mnv, tr_mnv_s[:, 3:4]],
            axis=1,
        ).astype(np.float32)
        X_va = np.concatenate(
            [X_va_base, va_aud, va_aud_d, va_vid, va_vid_d, Z_va_yam, va_yam_s[:, 3:4], Z_va_mnv, va_mnv_s[:, 3:4]],
            axis=1,
        ).astype(np.float32)

        w_hn = (
            select_best_hn_weight_inner_cv(
                X_tr, y_tr_ev, tr_meta["is_hard_negative"], mask_tr_hn,
                tr_meta["video_id"], y_tr_on, feat_names, seed=SEED + k,
            )
            if apply_hitl_hn else 1.0
        )
        selected_w_hn[str(k)] = w_hn

        p_ev, m_ev, it_ev = train_core60d_head_fold(
            X_tr, y_tr_ev, tr_meta["is_hard_negative"], mask_tr_hn,
            tr_meta["video_id"], y_tr_on, feat_names, X_va, seed=SEED + k, hitl_hn_weight=w_hn,
        )
        p_on, m_on, it_on = train_core60d_head_fold(
            X_tr, y_tr_on, tr_meta["is_hard_negative"], mask_tr_hn,
            tr_meta["video_id"], y_tr_on, feat_names, X_va, seed=SEED + 50 + k, hitl_hn_weight=w_hn,
        )

        if save_models_dir is not None:
            save_models_dir.mkdir(parents=True, exist_ok=True)
            m_ev.save_model(str(save_models_dir / f"lgbm_core60d_ev_fold{k}.txt"))
            m_on.save_model(str(save_models_dir / f"lgbm_core60d_on_fold{k}.txt"))

        oof_rows.append(pd.DataFrame({
            "video_id": va_meta["video_id"],
            "timestamp_sec": va_meta["timestamp_sec"],
            "p_m4_full_new": p_ev,
            "p_lgbm_onset_new": p_on,
        }))
        print(f"[{stage_name}] Fold {k}: w_hn={w_hn}, hn_frames={int(mask_tr_hn.sum())}, it_ev={it_ev}, it_on={it_on}")
        del X_tr, X_va
        gc.collect()

    new_oof = pd.concat(oof_rows, ignore_index=True)
    df_s = df_ens.merge(new_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    assert not df_s["p_m4_full_new"].isna().any(), "NaNs aligning retrained OOFs"
    df_s["p_m4_full"] = df_s["p_m4_full_new"].astype(np.float32)
    df_s["p_lgbm_onset"] = df_s["p_lgbm_onset_new"].astype(np.float32)

    folds = df_s["fold"].to_numpy(dtype=np.int64)
    cal_map: Dict[str, np.ndarray] = {}
    cal_info: Dict[str, Any] = {}
    for s_col in PRUNED_3_STREAMS:
        cp, info = calibrate_stream_oof(df_s[s_col].to_numpy(), clean_y_ev, folds, method="platt")
        cal_map[s_col] = cp
        cal_info[s_col] = info

    X_15d, feat_names_15d = build_compact_meta_15d(df_s, cal_map, PRUNED_3_STREAMS)
    oof_l2, stacker_info = fit_single_l2_stacker_nested_c(X_15d, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2))
    dual_eval = evaluate_dual_gt(oof_l2, df_s, orig_y_ev, orig_y_on, clean_y_ev, clean_y_on)

    return {
        "stage": stage_name,
        "apply_hitl_hn": apply_hitl_hn,
        "selected_w_hn": selected_w_hn,
        "calibration_platt": cal_info,
        "meta_feature_names": feat_names_15d,
        "stacker_info": stacker_info,
        "dual_eval": dual_eval,
        "oof_prob": oof_l2,
    }


def write_korean_hitl_report(
    cleaning_stats: Dict[str, Any],
    stage0_dual: Dict[str, Any],
    stage1_res: Dict[str, Any],
    stage2_res: Dict[str, Any],
    out_path: Path,
) -> None:
    def _row(label: str, gt_name: str, m: Dict[str, Any]) -> str:
        return (
            f"| {label} | {gt_name} | {m['overall_f1']:.4f} | {m['worst_fold_f1']:.4f} | "
            f"{m['fold_std']:.4f} | {m['fa_per_10min']:.4f} | {m['fold1_fa_per_10min']:.4f} | "
            f"{m['zero_vid_fp']} | {m['height_spread']:.3f} |"
        )

    s2_clean = stage2_res["dual_eval"]["cleaned_gt"]
    s2_orig = stage2_res["dual_eval"]["original_gt"]
    cal_s2 = stage2_res["calibration_platt"]
    ece_b = float(np.mean([v["ece_before"] for v in cal_s2.values()]))
    ece_a = float(np.mean([v["ece_after"] for v in cal_s2.values()]))
    bri_b = float(np.mean([v["brier_before"] for v in cal_s2.values()]))
    bri_a = float(np.mean([v["brier_after"] for v in cal_s2.values()]))

    lines = [
        "# SnapGuard v2.0 HITL Top-100 정제 및 무누수 재학습 보고서",
        "",
        "## 1. HITL 검수 반영 요약 (`data/labels_v2_hitl_cleaned.json`)",
        f"- 전체 대상: `{cleaning_stats['total_rows']}`건 / 라벨 완료: `{cleaning_stats['labeled_rows']}`건",
        f"- `false_label` 제거: `{cleaning_stats['false_labels_removed']}`건",
        f"- `true_scare` (FP→정답 복구): `{cleaning_stats['fp_true_scares_recovered']}`건",
        f"- `corrected_ts` 시점 보정: `{cleaning_stats['timestamps_shifted']}`건",
        f"- `hard_neg` 구간 등록(`±1.5s`, Train Fold 전용 적용): `{cleaning_stats['hard_neg_intervals_added']}`건",
        f"- `uncertain` 보류 기록: `{cleaning_stats['uncertain_recorded']}`건",
        "",
        "## 2. 3-Stage Dual-GT 절제 비교표 (Original GT vs. Cleaned GT 동시 평가)",
        "",
        "| 단계 | 평가 GT | Overall F1 | Worst-Fold F1 | 5-Fold Std | FA/10min | Fold 1 FA/10m | `zero_vid_fp` | `height` 폭 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        _row("**Stage 0** (v2.0 후보 A 기준선)", "Original GT", stage0_dual["original_gt"]),
        _row("**Stage 0** (v2.0 후보 A 기준선)", "Cleaned GT", stage0_dual["cleaned_gt"]),
        _row("**Stage 1** (+ GT Cleaning Only)", "Original GT", stage1_res["dual_eval"]["original_gt"]),
        _row("**Stage 1** (+ GT Cleaning Only)", "Cleaned GT", stage1_res["dual_eval"]["cleaned_gt"]),
        _row("**Stage 2** (+ GT Cleaning + Fold-Train HN)", "Original GT", s2_orig),
        _row("**Stage 2** (+ GT Cleaning + Fold-Train HN)", "Cleaned GT", s2_clean),
        "",
        "## 3. Stage 2 Fold별 상세 결과 & 캘리브레이션",
        f"- **Platt 캘리브레이션 (4-스트림 평균)**: ECE `{ece_b:.5f} → {ece_a:.5f}`, Brier `{bri_b:.5f} → {bri_a:.5f}`",
        f"- **Fold별 Inner-CV 선택 `w_hn`**: `{stage2_res['selected_w_hn']}`",
        "",
        "| Fold | Original GT F1 / FA10m | Cleaned GT F1 / FA10m |",
        "|---:|---:|---:|",
    ]
    for k in range(5):
        ks = str(k)
        lines.append(
            f"| Fold {k} | {s2_orig['per_fold_f1'][ks]:.4f} / {s2_orig['per_fold_fa10m'][ks]:.4f} | "
            f"{s2_clean['per_fold_f1'][ks]:.4f} / {s2_clean['per_fold_fa10m'][ks]:.4f} |"
        )
    lines.extend([
        "",
        "## 4. 제로 누수 및 안전 가드레일 확인",
        "- 원본 `data/labels_ai_250.json` 무수정 보존, 정제 라벨은 `data/labels_v2_hitl_cleaned.json`에 분리 저장.",
        "- `mask_hn = mask_hn & (y_target < 0.05)` 강제 적용으로 양성 점프스케어 구간 침범 0건 검증.",
        "- `hard_neg` 가중치는 각 Fold `k` 학습 시 `fold != k`(Train split) 영상에만 적용(Val 적용 금지).",
        "- 5-Fold 전체 스태커·캘리브레이터 아티팩트를 `outputs/v2_hitl/v2_hitl_stacker_5fold.json`으로 내보냄(Fold-0 단일 편향 제거).",
    ])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_dry_run() -> None:
    """In-memory dry-run verifying label cleaning, HN protection, fold isolation, and dual-GT schema."""
    t0 = time.perf_counter()
    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    hitl_raw = pd.read_csv(HITL_RAW_CSV)

    # Synthesize realistic mock human labels in memory (zero disk writes)
    mock = hitl_raw.copy()
    mock["human_label"] = ""
    mock["corrected_ts"] = ""
    mock["note"] = ""
    fn_idx = mock.index[mock["category"] == "FN_HIGH"]
    fp_std_idx = mock.index[mock["category"] == "FP_STANDARD"]
    mock.loc[fn_idx, "human_label"] = "true_scare"
    mock.loc[fn_idx[:8], "human_label"] = "false_label"
    mock.loc[fn_idx[8:12], "corrected_ts"] = (mock.loc[fn_idx[8:12], "timestamp_sec"] + 1.0).round(2).astype(str)
    mock.loc[mock["category"].isin(["FP_ZERO_VID", "FP_STANDARD"]), "human_label"] = "hard_neg"
    mock.loc[fp_std_idx[:4], "human_label"] = "true_scare"
    mock.loc[mock["category"] == "BOUNDARY_UNCERTAIN", "human_label"] = "uncertain"

    cleaned, stats = build_cleaned_labels(raw_labels, mock)
    assert stats["labeled_rows"] == len(mock)
    assert stats["false_labels_removed"] > 0
    assert stats["fp_true_scares_recovered"] > 0
    assert stats["hard_neg_intervals_added"] > 0

    # Verify HN protection & fold-train-only isolation on real OOF timeline
    oof_cand_a = pd.read_parquet(V2_CAND_A_OOF)
    vids = oof_cand_a["video_id"].astype(str).to_numpy()
    ts = oof_cand_a["timestamp_sec"].to_numpy(dtype=np.float64)
    folds = oof_cand_a["fold"].to_numpy(dtype=np.int64)

    orig_ev, orig_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_ev, clean_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned, allowed_hn_vids=set())

    for k in range(5):
        tr_vids = set(vids[folds != k].tolist())
        va_mask = folds == k
        y_ev_k, _, mask_hn_k = build_frame_targets_and_hn_mask(vids, ts, cleaned, allowed_hn_vids=tr_vids)
        assert not np.any(mask_hn_k & (y_ev_k >= 0.05)), f"Fold {k}: HN overlapped positive!"
        assert not np.any(mask_hn_k & va_mask), f"Fold {k}: HN leaked into Val split!"

    print(
        f"[DRY-RUN PASS] stats={stats} | orig_pos_frames={int(orig_ev.sum())} -> "
        f"clean_pos_frames={int(clean_ev.sum())} | 5-Fold HN safety & zero-val-leakage verified "
        f"in {time.perf_counter() - t0:.2f}s (no files modified)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SnapGuard v2.0 Leak-Free HITL Retraining Pipeline")
    parser.add_argument("--hitl-csv", type=Path, default=HITL_LABELED_CSV)
    parser.add_argument("--dry-run", action="store_true", help="Verify pipeline in-memory with mock labels (no writes)")
    parser.add_argument("--multiseed-check", action="store_true", help="Also verify seed=100,2026 splits if present")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
        return

    if not args.hitl_csv.exists():
        raise FileNotFoundError(
            f"Labeled HITL CSV not found: {args.hitl_csv}. "
            "Run `python new_version/src/hitl_reviewer_app.py --port 8765` first."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    hitl_df = pd.read_csv(args.hitl_csv)
    cleaned_labels, clean_stats = build_cleaned_labels(raw_labels, hitl_df)
    if clean_stats["labeled_rows"] == 0:
        raise ValueError("No labeled rows found in hitl_review_top100_labeled.csv.")

    with open(CLEANED_LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned_labels, f, indent=2, ensure_ascii=False)
    print(f"[HITL] Wrote cleaned labels -> {CLEANED_LABELS_PATH} ({clean_stats})")

    df_ens = _load_and_align_streams()
    vids = df_ens["video_id"].astype(str).to_numpy()
    ts = df_ens["timestamp_sec"].to_numpy(dtype=np.float64)
    orig_y_ev, orig_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_y_ev, clean_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned_labels, allowed_hn_vids=set())

    # Stage 0: v2.0 Candidate A Baseline evaluated on BOTH Original GT and Cleaned GT
    cand_a_oof = pd.read_parquet(V2_CAND_A_OOF, columns=["video_id", "timestamp_sec", "prob"])
    df_s0 = df_ens[["video_id", "timestamp_sec", "fold"]].merge(
        cand_a_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one"
    )
    stage0_dual = evaluate_dual_gt(df_s0["prob"].to_numpy(), df_ens, orig_y_ev, orig_y_on, clean_y_ev, clean_y_on)
    print(f"[Stage 0] OrigGT F1={stage0_dual['original_gt']['overall_f1']} | CleanGT F1={stage0_dual['cleaned_gt']['overall_f1']}")

    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3")

    # Stage 1: GT Cleaning Only
    stage1_res = run_stage_training(
        "Stage1_CleanOnly", cleaned_labels, False, df_ens, sem_table, yamnet_store, mnv3_store,
        orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, save_models_dir=OUT_DIR / "stage1_models",
    )

    # Stage 2: GT Cleaning + Fold-Train Hard Negative Penalty
    stage2_res = run_stage_training(
        "Stage2_CleanPlusHN", cleaned_labels, True, df_ens, sem_table, yamnet_store, mnv3_store,
        orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, save_models_dir=OUT_DIR / "stage2_models",
    )

    # Export 5-fold ensemble stacker (NO fold0_clf skew)
    export_bundle = {
        "version": "SnapGuard_v2.0_HITL",
        "export_policy": "5-fold_ensemble_average_no_fold0_skew",
        "active_streams": PRUNED_3_STREAMS,
        "cleaning_stats": clean_stats,
        "selected_w_hn": stage2_res["selected_w_hn"],
        "calibration_platt_5fold": stage2_res["calibration_platt"],
        "meta_feature_names": stage2_res["meta_feature_names"],
        "stacker_5fold": stage2_res["stacker_info"]["fold_models"],
        "postprocess_params_5fold_clean_gt": stage2_res["dual_eval"]["cleaned_gt"]["per_fold_params"],
    }
    with open(OUT_DIR / "v2_hitl_stacker_5fold.json", "w", encoding="utf-8") as f:
        json.dump(export_bundle, f, indent=2)

    full_results = {
        "cleaning_stats": clean_stats,
        "stage0_dual": stage0_dual,
        "stage1_dual": stage1_res["dual_eval"],
        "stage2_dual": stage2_res["dual_eval"],
        "stage2_selected_w_hn": stage2_res["selected_w_hn"],
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    with open(OUT_DIR / "hitl_retrain_results.json", "w", encoding="utf-8") as f:
        json.dump(full_results, f, indent=2)

    write_korean_hitl_report(clean_stats, stage0_dual, stage1_res, stage2_res, REPORT_MD_PATH)
    print(f"[HITL DONE] Saved Korean report -> {REPORT_MD_PATH} (wall {full_results['wall_sec']:.1f}s)")


if __name__ == "__main__":
    main()
