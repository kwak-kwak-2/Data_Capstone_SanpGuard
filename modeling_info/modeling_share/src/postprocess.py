"""Shared post-processing (causal EMA + scipy.signal.find_peaks) and leakage-free
nested-CV hyperparameter tuning for SnapGuard.

Hard Rule (SWARM_CONTRACT.md):
- Post-processing parameters for fold k MUST be tuned ONLY on the other 4 folds'
  OOF predictions (never on fold-k labels).
- Peak detection uses scipy.signal.find_peaks with prominence + distance in 12-16 steps
  (6.0s - 8.0s cooldown at 2 FPS).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.eval_events import (
    MATCH_TOL_AFTER_SEC,
    MATCH_TOL_BEFORE_SEC,
    evaluate_oof_predictions,
    evaluate_peaks_fast,
    prepare_video_gt_cache,
)

DEFAULT_PP_GRID: Dict[str, List[Any]] = {
    "alpha": [0.3, 0.5, 0.7, 1.0],
    "height": [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    "prominence": [0.08, 0.12, 0.16, 0.20, 0.25],
    "distance": [12, 14, 16],
}


def ema_smooth(probs: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Strictly causal 1D exponential moving average: s[t] = alpha*p[t] + (1-alpha)*s[t-1]."""
    p = np.asarray(probs, dtype=np.float64)
    n = p.size
    if n == 0:
        return p.copy()
    if alpha >= 1.0:
        return p.copy()
    if alpha <= 0.0:
        raise ValueError(f"EMA alpha must be in (0, 1], got {alpha}")

    out = np.empty(n, dtype=np.float64)
    out[0] = p[0]
    one_minus = 1.0 - alpha
    for i in range(1, n):
        out[i] = alpha * p[i] + one_minus * out[i - 1]
    return out


def apply_ema_by_video(
    df: pd.DataFrame,
    alpha: float = 0.5,
    prob_col: str = "prob",
) -> np.ndarray:
    """Compute per-video causal EMA aligned to df's row order."""
    out = np.empty(len(df), dtype=np.float64)
    pos_map = pd.Series(np.arange(len(df), dtype=np.int64), index=df.index)
    for _vid, grp in df.groupby("video_id", sort=False):
        order = np.argsort(grp["timestamp_sec"].to_numpy(dtype=np.float64), kind="mergesort")
        raw = grp[prob_col].to_numpy(dtype=np.float64)[order]
        smoothed = ema_smooth(raw, alpha=alpha)
        orig_positions = pos_map.loc[grp.index].to_numpy(dtype=np.int64)[order]
        out[orig_positions] = smoothed
    return out


def detect_peaks_single_video(
    timestamps: np.ndarray,
    probs_ema: np.ndarray,
    height: float = 0.30,
    prominence: float = 0.05,
    distance: int = 14,
    intro_guard_sec: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run scipy.signal.find_peaks on a single video's EMA probability curve."""
    ts = np.asarray(timestamps, dtype=np.float64)
    s = np.asarray(probs_ema, dtype=np.float64)
    if s.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    peak_idx, _props = find_peaks(
        s,
        height=float(height),
        prominence=float(prominence),
        distance=int(distance),
    )
    if peak_idx.size == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    peak_times = ts[peak_idx]
    peak_scores = s[peak_idx]

    if intro_guard_sec > 0.0:
        keep = peak_times >= float(intro_guard_sec) - 1e-9
        peak_times = peak_times[keep]
        peak_scores = peak_scores[keep]

    return peak_times, peak_scores


def detect_peaks_online_causal(
    timestamps: np.ndarray,
    probs_ema: np.ndarray,
    height: float = 0.30,
    prominence: float = 0.08,
    distance: int = 14,
    past_window: int = 16,
    intro_guard_sec: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal online 1-step peak detector (zero full-video future lookahead).

    At step t, checks whether t-1 is a local maximum (s[t-1] >= s[t-2] and s[t-1] > s[t])
    exceeding `height`, with causal prominence `s[t-1] - min(s[max(0, t-1-past_window):t]) >= prominence`,
    and respecting cooldown `>= distance` steps from the last emitted peak.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    s = np.asarray(probs_ema, dtype=np.float64)
    n = s.size
    if n < 3:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    out_t: List[float] = []
    out_s: List[float] = []
    last_emit = -distance - 1

    for t in range(2, n):
        idx = t - 1
        val = float(s[idx])
        if val < height:
            continue
        if (idx - last_emit) < distance:
            continue
        if val >= float(s[idx - 1]) and val > float(s[t]):
            lo = max(0, idx - past_window)
            base_min = float(np.min(s[lo:idx])) if idx > lo else 0.0
            if (val - base_min) >= prominence:
                pt = float(ts[idx])
                if intro_guard_sec <= 0.0 or pt >= float(intro_guard_sec) - 1e-9:
                    out_t.append(pt)
                    out_s.append(val)
                    last_emit = idx

    return np.asarray(out_t, dtype=np.float64), np.asarray(out_s, dtype=np.float64)


def extract_peaks_from_df(
    df: pd.DataFrame,
    height: float,
    prominence: float,
    distance: int = 14,
    alpha: Optional[float] = None,
    prob_col: str = "prob",
    ema_col: str = "prob_ema",
    intro_guard_sec: float = 0.0,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Extract peak (times, scores) per video_id from a DataFrame."""
    peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for vid, grp in df.groupby("video_id", sort=False):
        ts = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        order = np.argsort(ts, kind="mergesort")
        ts = ts[order]
        if alpha is not None:
            raw = grp[prob_col].to_numpy(dtype=np.float64)[order]
            s = ema_smooth(raw, alpha=float(alpha))
        elif ema_col in grp.columns:
            s = grp[ema_col].to_numpy(dtype=np.float64)[order]
        else:
            s = grp[prob_col].to_numpy(dtype=np.float64)[order]

        peaks[str(vid)] = detect_peaks_single_video(
            timestamps=ts,
            probs_ema=s,
            height=height,
            prominence=prominence,
            distance=distance,
            intro_guard_sec=intro_guard_sec,
        )
    return peaks


def _grid_search_single_split(
    video_arrays: Mapping[str, Tuple[np.ndarray, np.ndarray]],
    gt_cache: Mapping[str, Dict[str, Any]],
    video_ids: Sequence[str],
    grid: Mapping[str, Sequence[Any]],
    max_fa_per_10min: Optional[float] = None,
    intro_guard_sec: float = 0.0,
    tol_before_sec: float = MATCH_TOL_BEFORE_SEC,
    tol_after_sec: float = MATCH_TOL_AFTER_SEC,
    video_fold: Optional[Mapping[str, int]] = None,
    objective: str = "mean_f1",
    fa_penalty_lambda: float = 0.5,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Search post-processing grid strictly on the given subset of video_ids."""
    sub_gt = {v: gt_cache[v] for v in video_ids}
    inner_fold_vids: Optional[Dict[int, List[str]]] = None
    inner_fold_gts: Optional[Dict[int, Dict[str, Dict[str, Any]]]] = None
    if objective == "worst_fold" and video_fold is not None:
        inner_fold_vids = {}
        for v in video_ids:
            inner_fold_vids.setdefault(int(video_fold[v]), []).append(v)
        inner_fold_gts = {
            f: {v: gt_cache[v] for v in vids} for f, vids in inner_fold_vids.items()
        }

    alphas = [float(a) for a in grid["alpha"]]
    heights = [float(h) for h in grid["height"]]
    prominences = [float(p) for p in grid["prominence"]]
    distances = [int(d) for d in grid["distance"]]

    best_any_key: Optional[Tuple[float, float, float]] = None
    best_any_params: Optional[Dict[str, Any]] = None
    best_any_metrics: Optional[Dict[str, float]] = None

    best_constr_key: Optional[Tuple[float, float, float]] = None
    best_constr_params: Optional[Dict[str, Any]] = None
    best_constr_metrics: Optional[Dict[str, float]] = None

    for alpha in alphas:
        smoothed_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for vid in video_ids:
            ts, raw = video_arrays[vid]
            smoothed_cache[vid] = (ts, ema_smooth(raw, alpha=alpha))

        for dist in distances:
            for prom in prominences:
                # Pre-run find_peaks with min height to prune candidates quickly
                min_h = min(heights)
                base_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                for vid in video_ids:
                    ts, s = smoothed_cache[vid]
                    base_peaks[vid] = detect_peaks_single_video(
                        timestamps=ts,
                        probs_ema=s,
                        height=min_h,
                        prominence=prom,
                        distance=dist,
                        intro_guard_sec=intro_guard_sec,
                    )

                for h in heights:
                    if h == min_h:
                        peaks_h = base_peaks
                    else:
                        peaks_h = {}
                        for vid, (pt, ps) in base_peaks.items():
                            if ps.size == 0:
                                peaks_h[vid] = (pt, ps)
                            else:
                                keep = ps >= h
                                peaks_h[vid] = (pt[keep], ps[keep])

                    m = evaluate_peaks_fast(
                        peaks_by_video=peaks_h,
                        gt_cache=sub_gt,
                        tol_before_sec=tol_before_sec,
                        tol_after_sec=tol_after_sec,
                    )
                    if objective == "worst_fold" and inner_fold_vids is not None and inner_fold_gts is not None:
                        inner_f1s = []
                        for f_id, f_vids in inner_fold_vids.items():
                            f_peaks = {v: peaks_h[v] for v in f_vids}
                            fm = evaluate_peaks_fast(
                                peaks_by_video=f_peaks,
                                gt_cache=inner_fold_gts[f_id],
                                tol_before_sec=tol_before_sec,
                                tol_after_sec=tol_after_sec,
                            )
                            inner_f1s.append(float(fm["event_f1"]))
                        mean_f1_in = float(np.mean(inner_f1s))
                        worst_f1_in = float(np.min(inner_f1s))
                        fa_pen = float(fa_penalty_lambda) * max(0.0, float(m["fa_per_10min"]) - 0.50)
                        obj_score = 0.5 * mean_f1_in + 0.5 * worst_f1_in - fa_pen
                        key = (obj_score, -m["fa_per_10min"], m["precision"])
                    else:
                        # Maximize Event F1, tie-break by lower FA/10min, then higher precision
                        key = (m["event_f1"], -m["fa_per_10min"], m["precision"])
                    params = {
                        "alpha": alpha,
                        "height": h,
                        "prominence": prom,
                        "distance": dist,
                        "intro_guard_sec": float(intro_guard_sec),
                    }

                    if best_any_key is None or key > best_any_key:
                        best_any_key = key
                        best_any_params = params
                        best_any_metrics = m

                    if max_fa_per_10min is not None and m["fa_per_10min"] <= max_fa_per_10min + 1e-12:
                        if best_constr_key is None or key > best_constr_key:
                            best_constr_key = key
                            best_constr_params = params
                            best_constr_metrics = m

    if max_fa_per_10min is not None and best_constr_params is not None and best_constr_metrics is not None:
        return best_constr_params, best_constr_metrics

    assert best_any_params is not None and best_any_metrics is not None
    return best_any_params, best_any_metrics


def tune_postprocess_nested_cv(
    oof_df: pd.DataFrame,
    grid: Optional[Mapping[str, Sequence[Any]]] = None,
    prob_col: str = "prob",
    max_fa_per_10min: Optional[float] = None,
    intro_guard_sec: float = 0.0,
    tol_before_sec: float = MATCH_TOL_BEFORE_SEC,
    tol_after_sec: float = MATCH_TOL_AFTER_SEC,
    objective: str = "mean_f1",
    fa_penalty_lambda: float = 0.5,
) -> Dict[str, Any]:
    """Leakage-free nested-CV post-processing tuning.

    For each fold k:
      1. Tune (alpha, height, prominence, distance) STRICTLY on OOF frames where fold != k.
      2. Apply fold k's selected parameters to fold k's validation videos.
      3. Record fold k's out-of-fold `prob_ema`, peaks, and metrics.

    Returns dict with keys:
      - overall_metrics: full 5-fold unbiased OOF metrics (event + frame PR-AUC/AUROC)
      - per_fold_params: {fold: params_dict}
      - per_fold_train_metrics: {fold: metrics on the 4 tuning folds}
      - per_fold_val_metrics: {fold: unbiased metrics on fold k}
      - oof_prob_ema: np.ndarray aligned with oof_df rows
      - oof_peaks: {video_id: (peak_times, peak_scores)}
    """
    active_grid = DEFAULT_PP_GRID if grid is None else grid
    folds = sorted(int(f) for f in oof_df["fold"].unique())

    gt_cache = prepare_video_gt_cache(oof_df)

    # Pre-cache per-video sorted timestamps, raw probs, and fold id
    video_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    video_fold: Dict[str, int] = {}
    video_row_positions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    pos_series = pd.Series(np.arange(len(oof_df), dtype=np.int64), index=oof_df.index)

    for vid, grp in oof_df.groupby("video_id", sort=False):
        ts = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        order = np.argsort(ts, kind="mergesort")
        ts_sorted = ts[order]
        raw_sorted = grp[prob_col].to_numpy(dtype=np.float64)[order]
        orig_pos = pos_series.loc[grp.index].to_numpy(dtype=np.int64)[order]
        vid_str = str(vid)
        video_arrays[vid_str] = (ts_sorted, raw_sorted)
        video_fold[vid_str] = int(grp["fold"].iloc[0])
        video_row_positions[vid_str] = (orig_pos, order)

    per_fold_params: Dict[int, Dict[str, Any]] = {}
    per_fold_train_metrics: Dict[int, Dict[str, float]] = {}
    per_fold_val_metrics: Dict[int, Dict[str, float]] = {}
    oof_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    oof_prob_ema = np.empty(len(oof_df), dtype=np.float64)

    for k in folds:
        train_vids = [v for v, f in video_fold.items() if f != k]
        val_vids = [v for v, f in video_fold.items() if f == k]

        best_params, train_metrics = _grid_search_single_split(
            video_arrays=video_arrays,
            gt_cache=gt_cache,
            video_ids=train_vids,
            grid=active_grid,
            max_fa_per_10min=max_fa_per_10min,
            intro_guard_sec=intro_guard_sec,
            tol_before_sec=tol_before_sec,
            tol_after_sec=tol_after_sec,
            video_fold=video_fold,
            objective=objective,
            fa_penalty_lambda=fa_penalty_lambda,
        )
        per_fold_params[k] = best_params
        per_fold_train_metrics[k] = train_metrics

        val_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for vid in val_vids:
            ts_sorted, raw_sorted = video_arrays[vid]
            s = ema_smooth(raw_sorted, alpha=best_params["alpha"])
            orig_pos, _order = video_row_positions[vid]
            oof_prob_ema[orig_pos] = s

            pt, ps = detect_peaks_single_video(
                timestamps=ts_sorted,
                probs_ema=s,
                height=best_params["height"],
                prominence=best_params["prominence"],
                distance=best_params["distance"],
                intro_guard_sec=intro_guard_sec,
            )
            val_peaks[vid] = (pt, ps)
            oof_peaks[vid] = (pt, ps)

        sub_val_gt = {v: gt_cache[v] for v in val_vids}
        per_fold_val_metrics[k] = evaluate_peaks_fast(
            peaks_by_video=val_peaks,
            gt_cache=sub_val_gt,
            tol_before_sec=tol_before_sec,
            tol_after_sec=tol_after_sec,
        )

    eval_df = oof_df.copy()
    eval_df["prob_ema"] = oof_prob_ema
    overall_metrics = evaluate_oof_predictions(
        oof_df=eval_df,
        peaks_by_video=oof_peaks,
        prob_col=prob_col,
        ema_col="prob_ema",
        tol_before_sec=tol_before_sec,
        tol_after_sec=tol_after_sec,
    )

    return {
        "overall_metrics": overall_metrics,
        "per_fold_params": per_fold_params,
        "per_fold_train_metrics": per_fold_train_metrics,
        "per_fold_val_metrics": per_fold_val_metrics,
        "oof_prob_ema": oof_prob_ema,
        "oof_peaks": oof_peaks,
    }
