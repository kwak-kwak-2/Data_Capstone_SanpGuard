"""Shared event-level and frame-level evaluation utilities for SnapGuard.

Implements the locked SWARM_CONTRACT.md evaluation protocol:
- 1:1 greedy event matching inside [t_scare - 1.5s, t_scare + 2.0s] against `is_jumpscare_onset`.
- Mandatory metrics: Event F1, Precision, Recall, Window & Onset PR-AUC / AUROC,
  FA/hr, FA/10min, `zero_vid_fp` (FP count on zero-JS videos), plus intro/outro FP diagnostics.
- Strict OOF parquet schema validation per contracts/SCHEMAS.md.
- Single-threaded CPU 1-step latency benchmarking.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MATCH_TOL_BEFORE_SEC = 1.5
MATCH_TOL_AFTER_SEC = 2.0
STEP_SEC = 0.5
INTRO_SEC = 15.0
OUTRO_SEC = 20.0
EXPECTED_OOF_ROWS = 284081
EXPECTED_N_VIDEOS = 250

OOF_REQUIRED_COLS: Tuple[str, ...] = (
    "video_id",
    "timestamp_sec",
    "fold",
    "model",
    "prob",
    "prob_ema",
    "is_jumpscare_event",
    "is_jumpscare_onset",
)


def match_events_single_video(
    gt_times: np.ndarray,
    pred_times: np.ndarray,
    pred_scores: Optional[np.ndarray] = None,
    tol_before_sec: float = MATCH_TOL_BEFORE_SEC,
    tol_after_sec: float = MATCH_TOL_AFTER_SEC,
) -> Dict[str, Any]:
    """1:1 greedy event matching within [t_scare - tol_before, t_scare + tol_after].

    Pairs are prioritized by smallest |pred_time - gt_time|, tie-breaking by
    higher pred_score, then gt_idx, then pred_idx.
    """
    gt = np.asarray(gt_times, dtype=np.float64)
    pred = np.asarray(pred_times, dtype=np.float64)
    if pred_scores is None:
        scores = np.ones(len(pred), dtype=np.float64)
    else:
        scores = np.asarray(pred_scores, dtype=np.float64)

    n_gt = int(gt.size)
    n_pred = int(pred.size)

    if n_gt == 0 or n_pred == 0:
        return {
            "tp": 0,
            "fp": n_pred,
            "fn": n_gt,
            "matched_pairs": [],
            "fp_indices": np.arange(n_pred, dtype=np.int64),
            "fn_indices": np.arange(n_gt, dtype=np.int64),
            "lead_times_sec": np.empty((0,), dtype=np.float64),
        }

    # Build candidate pairs inside [t_scare - tol_before, t_scare + tol_after]
    candidates: List[Tuple[float, float, int, int]] = []
    for g_idx, t_gt in enumerate(gt):
        lo = t_gt - tol_before_sec - 1e-9
        hi = t_gt + tol_after_sec + 1e-9
        for p_idx, t_pr in enumerate(pred):
            if lo <= t_pr <= hi:
                candidates.append((abs(t_pr - t_gt), -float(scores[p_idx]), g_idx, p_idx))

    candidates.sort()

    matched_gt = set()
    matched_pred = set()
    matched_pairs: List[Tuple[int, int]] = []
    lead_times: List[float] = []

    for _dist, _neg_s, g_idx, p_idx in candidates:
        if g_idx in matched_gt or p_idx in matched_pred:
            continue
        matched_gt.add(g_idx)
        matched_pred.add(p_idx)
        matched_pairs.append((g_idx, p_idx))
        # Positive lead time means detection occurred before onset
        lead_times.append(float(gt[g_idx] - pred[p_idx]))

    fp_indices = np.array([i for i in range(n_pred) if i not in matched_pred], dtype=np.int64)
    fn_indices = np.array([i for i in range(n_gt) if i not in matched_gt], dtype=np.int64)

    return {
        "tp": len(matched_pairs),
        "fp": int(fp_indices.size),
        "fn": int(fn_indices.size),
        "matched_pairs": matched_pairs,
        "fp_indices": fp_indices,
        "fn_indices": fn_indices,
        "lead_times_sec": np.asarray(lead_times, dtype=np.float64),
    }


def _safe_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        return 0.0
    return float(average_precision_score(y, y_score))


def _safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        return 0.0
    return float(roc_auc_score(y, y_score))


def prepare_video_gt_cache(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Pre-extract per-video timestamps, durations, and GT onset times for fast evaluation."""
    cache: Dict[str, Dict[str, Any]] = {}
    for vid, grp in df.groupby("video_id", sort=False):
        ts = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        onsets = grp["is_jumpscare_onset"].to_numpy(dtype=np.int64)
        gt_times = ts[onsets == 1]
        max_t = float(ts[-1]) if ts.size > 0 else 0.0
        duration_sec = float(ts.size) * STEP_SEC
        cache[str(vid)] = {
            "gt_times": gt_times,
            "is_zero_js": bool(gt_times.size == 0),
            "duration_sec": duration_sec,
            "max_t": max_t,
        }
    return cache


def evaluate_peaks_fast(
    peaks_by_video: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    gt_cache: Mapping[str, Dict[str, Any]],
    tol_before_sec: float = MATCH_TOL_BEFORE_SEC,
    tol_after_sec: float = MATCH_TOL_AFTER_SEC,
) -> Dict[str, float]:
    """Fast event-only metric computation using a precomputed gt_cache (for grid search)."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_duration_sec = 0.0
    zero_vid_fp = 0
    zero_vid_with_fp = 0
    n_zero_js = 0
    intro_fp = 0
    outro_fp = 0
    lead_times_all: List[float] = []

    for vid, info in gt_cache.items():
        total_duration_sec += info["duration_sec"]
        gt_times = info["gt_times"]
        is_zero = info["is_zero_js"]
        if is_zero:
            n_zero_js += 1

        pred_times, pred_scores = peaks_by_video.get(
            vid, (np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64))
        )
        res = match_events_single_video(
            gt_times=gt_times,
            pred_times=pred_times,
            pred_scores=pred_scores,
            tol_before_sec=tol_before_sec,
            tol_after_sec=tol_after_sec,
        )
        total_tp += res["tp"]
        total_fp += res["fp"]
        total_fn += res["fn"]
        if res["lead_times_sec"].size > 0:
            lead_times_all.extend(res["lead_times_sec"].tolist())

        if is_zero:
            zero_vid_fp += res["fp"]
            if res["fp"] > 0:
                zero_vid_with_fp += 1

        if res["fp"] > 0:
            fp_times = np.asarray(pred_times, dtype=np.float64)[res["fp_indices"]]
            intro_fp += int(np.sum(fp_times <= INTRO_SEC + 1e-9))
            outro_fp += int(np.sum(fp_times >= info["max_t"] - OUTRO_SEC - 1e-9))

    precision = float(total_tp) / float(total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = float(total_tp) / float(total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    event_f1 = (
        2.0 * precision * recall / (precision + recall) if (precision + recall) > 0.0 else 0.0
    )

    total_hours = total_duration_sec / 3600.0 if total_duration_sec > 0 else 1e-9
    total_10min = total_duration_sec / 600.0 if total_duration_sec > 0 else 1e-9

    return {
        "event_f1": float(event_f1),
        "precision": float(precision),
        "recall": float(recall),
        "tp": int(total_tp),
        "fp": int(total_fp),
        "fn": int(total_fn),
        "n_gt_onsets": int(total_tp + total_fn),
        "n_pred_peaks": int(total_tp + total_fp),
        "total_duration_sec": float(total_duration_sec),
        "total_duration_hr": float(total_hours),
        "fa_per_hr": float(total_fp) / float(total_hours),
        "fa_per_10min": float(total_fp) / float(total_10min),
        "zero_vid_fp": int(zero_vid_fp),
        "n_zero_js_videos": int(n_zero_js),
        "zero_vid_with_fp": int(zero_vid_with_fp),
        "zero_vid_fp_rate": float(zero_vid_with_fp) / float(n_zero_js) if n_zero_js > 0 else 0.0,
        "intro_fp": int(intro_fp),
        "outro_fp": int(outro_fp),
        "mean_lead_sec": float(np.mean(lead_times_all)) if lead_times_all else 0.0,
    }


def evaluate_oof_predictions(
    oof_df: pd.DataFrame,
    peaks_by_video: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    prob_col: str = "prob",
    ema_col: str = "prob_ema",
    tol_before_sec: float = MATCH_TOL_BEFORE_SEC,
    tol_after_sec: float = MATCH_TOL_AFTER_SEC,
) -> Dict[str, Any]:
    """Compute all mandatory event-level and frame-level metrics on full-video OOF DataFrame."""
    gt_cache = prepare_video_gt_cache(oof_df)
    metrics = evaluate_peaks_fast(
        peaks_by_video=peaks_by_video,
        gt_cache=gt_cache,
        tol_before_sec=tol_before_sec,
        tol_after_sec=tol_after_sec,
    )

    y_event = oof_df["is_jumpscare_event"].to_numpy(dtype=np.int64)
    y_onset = oof_df["is_jumpscare_onset"].to_numpy(dtype=np.int64)
    raw_prob = oof_df[prob_col].to_numpy(dtype=np.float64)

    metrics["window_pr_auc"] = _safe_pr_auc(y_event, raw_prob)
    metrics["window_auroc"] = _safe_auroc(y_event, raw_prob)
    metrics["onset_pr_auc"] = _safe_pr_auc(y_onset, raw_prob)
    metrics["onset_auroc"] = _safe_auroc(y_onset, raw_prob)

    if ema_col in oof_df.columns:
        ema_prob = oof_df[ema_col].to_numpy(dtype=np.float64)
        metrics["window_pr_auc_ema"] = _safe_pr_auc(y_event, ema_prob)
        metrics["window_auroc_ema"] = _safe_auroc(y_event, ema_prob)
        metrics["onset_pr_auc_ema"] = _safe_pr_auc(y_onset, ema_prob)
        metrics["onset_auroc_ema"] = _safe_auroc(y_onset, ema_prob)

    metrics["n_frames"] = int(len(oof_df))
    metrics["n_videos"] = int(len(gt_cache))
    return metrics


def validate_oof_schema(
    oof_df: pd.DataFrame,
    expected_rows: int = EXPECTED_OOF_ROWS,
    expected_n_videos: int = EXPECTED_N_VIDEOS,
) -> Dict[str, Any]:
    """Validate OOF DataFrame strictly against contracts/SCHEMAS.md."""
    missing = [c for c in OOF_REQUIRED_COLS if c not in oof_df.columns]
    if missing:
        raise ValueError(f"OOF DataFrame missing required columns: {missing}")

    n_rows = int(len(oof_df))
    if expected_rows > 0 and n_rows != expected_rows:
        raise ValueError(f"OOF row count mismatch: expected {expected_rows}, got {n_rows}")

    n_videos = int(oof_df["video_id"].nunique())
    if expected_n_videos > 0 and n_videos != expected_n_videos:
        raise ValueError(f"OOF video count mismatch: expected {expected_n_videos}, got {n_videos}")

    n_models = int(oof_df["model"].nunique())
    if n_models != 1:
        raise ValueError(f"Expected exactly 1 model name in OOF file, got {n_models}")

    if oof_df.duplicated(subset=["video_id", "timestamp_sec"]).any():
        raise ValueError("Duplicate (video_id, timestamp_sec) rows detected in OOF DataFrame")

    for col in ("prob", "prob_ema"):
        vals = oof_df[col].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"Non-finite (NaN/Inf) values in OOF column '{col}'")
        if vals.min() < -1e-6 or vals.max() > 1.0 + 1e-6:
            raise ValueError(
                f"OOF column '{col}' out of [0, 1] range: [{vals.min()}, {vals.max()}]"
            )

    folds = sorted(int(f) for f in oof_df["fold"].unique())
    if folds != [0, 1, 2, 3, 4]:
        raise ValueError(f"Expected folds [0, 1, 2, 3, 4], got {folds}")

    return {
        "n_rows": n_rows,
        "n_videos": n_videos,
        "model": str(oof_df["model"].iloc[0]),
        "folds": folds,
    }


def save_oof_parquet(
    oof_df: pd.DataFrame,
    output_path: Path | str,
    expected_rows: int = EXPECTED_OOF_ROWS,
    expected_n_videos: int = EXPECTED_N_VIDEOS,
) -> Path:
    """Validate and save OOF predictions parquet strictly per contracts/SCHEMAS.md."""
    out_df = oof_df.loc[:, list(OOF_REQUIRED_COLS)].copy()
    out_df["video_id"] = out_df["video_id"].astype(str)
    out_df["timestamp_sec"] = out_df["timestamp_sec"].astype(np.float64)
    out_df["fold"] = out_df["fold"].astype(np.int64)
    out_df["model"] = out_df["model"].astype(str)
    out_df["prob"] = np.clip(out_df["prob"].to_numpy(dtype=np.float64), 0.0, 1.0).astype(
        np.float32
    )
    out_df["prob_ema"] = np.clip(out_df["prob_ema"].to_numpy(dtype=np.float64), 0.0, 1.0).astype(
        np.float32
    )
    out_df["is_jumpscare_event"] = out_df["is_jumpscare_event"].astype(np.int64)
    out_df["is_jumpscare_onset"] = out_df["is_jumpscare_onset"].astype(np.int64)

    validate_oof_schema(out_df, expected_rows=expected_rows, expected_n_videos=expected_n_videos)

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(path, index=False)
    return path


def benchmark_cpu_latency(
    step_fn: Callable[[], Any],
    n_warmup: int = 20,
    n_runs: int = 200,
    force_single_thread: bool = True,
) -> Dict[str, float]:
    """Measure 1-step CPU forward latency (ms/frame) with torch.set_num_threads(1)."""
    prev_threads: Optional[int] = None
    if force_single_thread:
        try:
            import torch

            prev_threads = torch.get_num_threads()
            torch.set_num_threads(1)
        except Exception:
            prev_threads = None

    try:
        for _ in range(n_warmup):
            step_fn()

        times_ms = np.empty(n_runs, dtype=np.float64)
        for i in range(n_runs):
            t0 = time.perf_counter()
            step_fn()
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
    finally:
        if prev_threads is not None:
            try:
                import torch

                torch.set_num_threads(prev_threads)
            except Exception:
                pass

    return {
        "mean_ms": float(np.mean(times_ms)),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)),
        "n_runs": int(n_runs),
    }


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Numerically stable log-odds transform."""
    arr = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def load_base_timeline() -> pd.DataFrame:
    """Load strictly aligned 284,081-row base timeline + fold + context directly from data/ & contracts/."""
    import json

    root = Path(__file__).resolve().parent.parent
    base_df = pd.read_csv(
        root / "data" / "trainGPU_v2.csv",
        usecols=["video_id", "timestamp_sec", "is_jumpscare_event", "is_jumpscare_onset", "visual_shock"],
    )
    base_df["video_id"] = base_df["video_id"].astype(str)
    base_df["ts_key"] = np.rint(base_df["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)

    sem_df = pd.read_csv(
        root / "data" / "trainGPU_v2_semantic.csv",
        usecols=["video_id", "timestamp_sec", "yamnet_music"],
    )
    sem_df["video_id"] = sem_df["video_id"].astype(str)
    sem_df["ts_key"] = np.rint(sem_df["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
    sem_df = sem_df.drop(columns=["timestamp_sec"])

    splits = json.load(open(root / "contracts" / "fold_splits.json", encoding="utf-8"))
    vid_to_fold: Dict[str, int] = {}
    for entry in splits["folds"]:
        fk = int(entry["fold"])
        for v in entry["val_video_ids"]:
            vid_to_fold[str(v)] = fk

    df = base_df.merge(sem_df, on=["video_id", "ts_key"], how="left", validate="one_to_one")
    df["fold"] = df["video_id"].map(vid_to_fold).astype(np.int64)
    if df.isna().any().any():
        raise ValueError("NaNs detected while loading base timeline!")
    df = df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
    assert len(df) == EXPECTED_OOF_ROWS, f"Expected {EXPECTED_OOF_ROWS} rows, got {len(df)}"
    return df.drop(columns=["ts_key"])

