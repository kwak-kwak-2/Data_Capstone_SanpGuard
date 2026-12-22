"""SnapGuard v2.0 Robustness & Pruning Pipeline (EXP-03 Meta <=15D + EXP-04 Calibration/L2 + EXP-05 Conditional).

Strictly Zero-Leakage:
- All causal contrasts use past-only windows (no bfill, no centered windows).
- All Temperature/Platt calibrators, StandardScalers, L2 LogisticRegression (inner-CV C),
  and post-processing params are fit STRICTLY on `fold != k`.
- Validation folds are ALWAYS evaluated on 100% full-video timelines.
- Exports ALL 5 fold models + calibrators (eliminates fold-0-only train-serve skew).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval_events import _logit, benchmark_cpu_latency, evaluate_oof_predictions, load_base_timeline as _load_and_align_streams  # noqa: E402
from src.postprocess import DEFAULT_PP_GRID, tune_postprocess_nested_cv  # noqa: E402

SEED = 42
PRUNED_3_STREAMS: List[str] = ["p_m4_full", "p_lgbm_onset", "p_m4f_event", "p_m4f_onset"]
CORE_CONTEXT_COLS: List[str] = [
    "visual_shock",
    "abs_darkness_deriv",
    "max_face_area_ratio",
    "is_shot_cut",
    "yamnet_music",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _rolling_past_quantile(arr: np.ndarray, window: int, q: float) -> np.ndarray:
    """Strictly causal rolling past quantile over [max(0, t-window+1)..t] (no future peek)."""
    s = pd.Series(np.asarray(arr, dtype=np.float64))
    return s.rolling(window=window, min_periods=1).quantile(q).to_numpy(dtype=np.float32)


def _rolling_past_median(arr: np.ndarray, window: int) -> np.ndarray:
    return _rolling_past_quantile(arr, window=window, q=0.50)


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibrate_stream_oof(
    raw_prob: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    method: str = "platt",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Strictly fold-internal probability calibration ('temp_scale' or 'platt')."""
    p = np.clip(np.asarray(raw_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    z = np.log(p / (1.0 - p))
    y_f = np.asarray(y, dtype=np.float64)
    uniq_folds = sorted(int(f) for f in np.unique(folds))

    cal_prob = np.zeros_like(p)
    fold_params: Dict[str, Dict[str, float]] = {}

    for k in uniq_folds:
        tr = folds != k
        va = folds == k
        z_tr, y_tr = z[tr], y_f[tr]

        if method == "temp_scale":
            def nll(params: np.ndarray) -> float:
                log_t = float(params[0])
                t = np.exp(np.clip(log_t, -3.0, 3.0))
                pr = _sigmoid(z_tr / t)
                pr = np.clip(pr, 1e-7, 1.0 - 1e-7)
                return float(-np.mean(y_tr * np.log(pr) + (1.0 - y_tr) * np.log(1.0 - pr)))

            res = minimize(nll, x0=np.array([0.0]), method="BFGS")
            t_opt = float(np.exp(np.clip(res.x[0], -3.0, 3.0)))
            cal_prob[va] = _sigmoid(z[va] / t_opt)
            fold_params[str(k)] = {"T": round(t_opt, 6), "a": round(1.0 / t_opt, 6), "b": 0.0}
        elif method == "platt":
            # L2-regularized Platt scaling: sigmoid(a * logit(p) + b)
            clf = LogisticRegression(C=1.0, max_iter=300, random_state=SEED + k)
            clf.fit(z_tr.reshape(-1, 1), y_tr.astype(np.int64))
            a_opt = float(clf.coef_[0, 0])
            b_opt = float(clf.intercept_[0])
            cal_prob[va] = _sigmoid(a_opt * z[va] + b_opt)
            fold_params[str(k)] = {"a": round(a_opt, 6), "b": round(b_opt, 6)}
        else:
            raise ValueError(f"Unknown calibration method: {method}")

    info = {
        "method": method,
        "ece_before": round(compute_ece(p, y_f), 6),
        "ece_after": round(compute_ece(cal_prob, y_f), 6),
        "brier_before": round(float(brier_score_loss(y_f, p)), 6),
        "brier_after": round(float(brier_score_loss(y_f, cal_prob)), 6),
        "fold_params": fold_params,
    }
    return cal_prob, info


def build_compact_meta_15d(
    df: pd.DataFrame,
    cal_streams: Dict[str, np.ndarray],
    stream_cols: Sequence[str] = PRUNED_3_STREAMS,
) -> Tuple[np.ndarray, List[str]]:
    """Build strictly causal <=15D meta features with multi-scale contrast (60s p25 + 10s median)."""
    n = len(df)
    vids = df["video_id"].to_numpy()
    starts = [0] + [i for i in range(1, n) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [n]
    bounds = list(zip(starts, ends))

    cols: Dict[str, np.ndarray] = {}

    # 1) Calibrated logits (4D)
    for c in stream_cols:
        cols[f"{c}_cal_logit"] = _logit(cal_streams[c].astype(np.float32))

    # 2) Multi-scale causal contrast on primary event streams (4D: past_60s_p25 + past_10s_med)
    for c in ("p_m4_full", "p_m4f_event"):
        if c not in cal_streams:
            continue
        p = cal_streams[c].astype(np.float32)
        p60_25 = np.empty(n, dtype=np.float32)
        med10 = np.empty(n, dtype=np.float32)
        for s, e in bounds:
            seg = p[s:e]
            p60_25[s:e] = _rolling_past_quantile(seg, window=120, q=0.25)
            med10[s:e] = _rolling_past_median(seg, window=20)
        cols[f"{c}_minus_p60_25"] = p - p60_25
        cols[f"{c}_minus_med10"] = p - med10

    # 3) Interactions (2D)
    gbdt_ev = cal_streams["p_m4_full"].astype(np.float32)
    dl_ev = cal_streams["p_m4f_event"].astype(np.float32)
    onset_ens = 0.5 * (
        cal_streams["p_lgbm_onset"].astype(np.float32) + cal_streams["p_m4f_onset"].astype(np.float32)
    )
    cols["gbdt_x_dl"] = gbdt_ev * dl_ev
    cols["event_x_onset"] = 0.5 * (gbdt_ev + dl_ev) * onset_ens

    # 4) Core context (5D)
    for c in CORE_CONTEXT_COLS:
        arr = df[c].to_numpy(dtype=np.float32)
        if c == "visual_shock":
            arr = np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)
        cols[f"ctx_{c}"] = arr

    names = list(cols.keys())
    assert len(names) <= 15, f"Expected <=15D meta features, got {len(names)}"
    X = np.stack([cols[k] for k in names], axis=1).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in 15D meta feature matrix")
    return X, names


def fit_single_l2_stacker_nested_c(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    c_grid: Sequence[float] = (0.01, 0.05, 0.2),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Single regularized L2 LogReg stacker with inner-CV C selection strictly on fold != k."""
    from sklearn.metrics import average_precision_score

    uniq_folds = sorted(int(f) for f in np.unique(folds))
    oof_prob = np.zeros(len(y), dtype=np.float64)
    fold_models: Dict[str, Dict[str, Any]] = {}
    fold_clfs: List[Tuple[StandardScaler, LogisticRegression]] = []

    for k in uniq_folds:
        tr = folds != k
        va = folds == k
        inner_folds = [f for f in uniq_folds if f != k]

        # Inner CV to choose C strictly inside fold != k
        best_c = float(c_grid[0])
        best_score = -1.0
        c_scores: Dict[str, float] = {}
        for c_val in c_grid:
            inner_preds = np.zeros(int(tr.sum()), dtype=np.float64)
            tr_idx = np.where(tr)[0]
            for inner_k in inner_folds:
                in_tr = (folds != k) & (folds != inner_k)
                in_va = folds == inner_k
                sc_in = StandardScaler().fit(X[in_tr])
                clf_in = LogisticRegression(C=float(c_val), max_iter=500, random_state=SEED + k)
                clf_in.fit(sc_in.transform(X[in_tr]), y[in_tr])
                in_va_local = folds[tr_idx] == inner_k
                inner_preds[in_va_local] = clf_in.predict_proba(sc_in.transform(X[in_va]))[:, 1]
            ap = float(average_precision_score(y[tr], inner_preds))
            c_scores[str(c_val)] = round(ap, 6)
            if ap > best_score:
                best_score = ap
                best_c = float(c_val)

        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=best_c, max_iter=500, random_state=SEED + k)
        clf.fit(sc.transform(X[tr]), y[tr])
        oof_prob[va] = clf.predict_proba(sc.transform(X[va]))[:, 1]
        fold_clfs.append((sc, clf))
        fold_models[str(k)] = {
            "selected_C": best_c,
            "inner_cv_pr_auc": c_scores,
            "scaler_mean": [round(float(v), 6) for v in sc.mean_],
            "scaler_scale": [round(float(v), 6) for v in sc.scale_],
            "coef": [round(float(v), 6) for v in clf.coef_[0]],
            "intercept": round(float(clf.intercept_[0]), 6),
        }

    # Benchmark 5-fold ensemble average 1-step CPU latency (threads=1)
    sample_row = X[:1].astype(np.float64)

    def _infer_5fold_avg() -> float:
        s = 0.0
        for sc_k, clf_k in fold_clfs:
            s += float(clf_k.predict_proba(sc_k.transform(sample_row))[0, 1])
        return s / len(fold_clfs)

    latency = benchmark_cpu_latency(_infer_5fold_avg, n_warmup=50, n_runs=500)
    return oof_prob, {"fold_models": fold_models, "cpu_latency_5fold_avg_ms": latency}


def summarize_pp(pp_res: Dict[str, Any]) -> Dict[str, Any]:
    om = pp_res["overall_metrics"]
    pf = pp_res["per_fold_val_metrics"]
    params = pp_res["per_fold_params"]
    f1s = [float(pf[k]["event_f1"]) for k in sorted(pf.keys())]
    heights = [float(params[k]["height"]) for k in sorted(params.keys())]
    return {
        "overall_f1": round(float(om["event_f1"]), 4),
        "precision": round(float(om["precision"]), 4),
        "recall": round(float(om["recall"]), 4),
        "mean_fold_f1": round(float(np.mean(f1s)), 4),
        "worst_fold_f1": round(float(np.min(f1s)), 4),
        "best_fold_f1": round(float(np.max(f1s)), 4),
        "fold_gap": round(float(np.max(f1s) - np.min(f1s)), 4),
        "fold_std": round(float(np.std(f1s, ddof=1)), 4),
        "fa_per_10min": round(float(om["fa_per_10min"]), 4),
        "fold1_fa_per_10min": round(float(pf[1]["fa_per_10min"]), 4) if 1 in pf else None,
        "fold0_recall": round(float(pf[0]["recall"]), 4) if 0 in pf else None,
        "zero_vid_fp": int(om["zero_vid_fp"]),
        "zero_vid_with_fp": int(om["zero_vid_with_fp"]),
        "intro_fp": int(om["intro_fp"]),
        "outro_fp": int(om["outro_fp"]),
        "window_pr_auc": round(float(om["window_pr_auc"]), 4),
        "window_auroc": round(float(om["window_auroc"]), 4),
        "height_min": round(float(np.min(heights)), 4),
        "height_max": round(float(np.max(heights)), 4),
        "height_spread": round(float(np.max(heights) - np.min(heights)), 4),
        "per_fold_f1": {str(k): round(float(pf[k]["event_f1"]), 4) for k in sorted(pf.keys())},
        "per_fold_recall": {str(k): round(float(pf[k]["recall"]), 4) for k in sorted(pf.keys())},
        "per_fold_fa10m": {str(k): round(float(pf[k]["fa_per_10min"]), 4) for k in sorted(pf.keys())},
        "per_fold_params": {str(k): params[k] for k in sorted(params.keys())},
    }


def apply_asymmetric_gating_oof(
    base_prob: np.ndarray,
    df: pd.DataFrame,
    folds: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """EXP-05 (Conditional): 2-scalar asymmetric modality gating fit strictly on fold != k."""
    z = _logit(np.clip(base_prob, 1e-6, 1.0 - 1e-6)).astype(np.float64)
    vis_shock = np.log1p(np.clip(df["visual_shock"].to_numpy(dtype=np.float64), 0.0, None))
    dark_d = df["abs_darkness_deriv"].to_numpy(dtype=np.float64)
    face = df["max_face_area_ratio"].to_numpy(dtype=np.float64)
    cut = df["is_shot_cut"].to_numpy(dtype=np.float64)
    music = df["yamnet_music"].to_numpy(dtype=np.float64)
    speech = df["yamnet_speech"].to_numpy(dtype=np.float64) if "yamnet_speech" in df.columns else np.zeros_like(music)
    ts = df["timestamp_sec"].to_numpy(dtype=np.float64)
    vids = df["video_id"].to_numpy()

    # Causal face delta + per-video intro/outro flags
    face_delta = np.zeros_like(face)
    is_intro = (ts <= 15.0 + 1e-9).astype(np.float64)
    is_outro = np.zeros_like(is_intro)
    starts = [0] + [i for i in range(1, len(df)) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [len(df)]
    for s, e in zip(starts, ends):
        if e - s > 1:
            face_delta[s + 1:e] = np.maximum(0.0, face[s + 1:e] - face[s:e - 1])
        dur = ts[e - 1]
        is_outro[s:e] = ((dur - ts[s:e]) <= 20.0 + 1e-9).astype(np.float64)

    y_ev = df["is_jumpscare_event"].to_numpy(dtype=np.int64)
    uniq_folds = sorted(int(f) for f in np.unique(folds))
    gated_prob = np.zeros_like(base_prob, dtype=np.float64)
    fold_betas: Dict[str, Dict[str, float]] = {}

    from sklearn.metrics import average_precision_score

    for k in uniq_folds:
        tr = folds != k
        va = folds == k

        # Fold-internal medians/thresholds (STRICTLY on fold != k)
        vis_med = float(np.median(vis_shock[tr]))
        dark_med = float(np.median(dark_d[tr]))
        dark_p85 = float(np.percentile(dark_d[tr], 85))
        face_p85 = float(np.percentile(face_delta[tr], 85))
        mus_p75 = float(np.percentile(music[tr], 75))
        sp_p75 = float(np.percentile(speech[tr], 75))

        low_vis = (vis_shock <= vis_med) & (dark_d <= dark_med) & (face_delta <= 1e-6)
        aud_fp_ctx = (music >= mus_p75) | (speech >= sp_p75) | (is_intro > 0.5) | (is_outro > 0.5)
        pen_mask = (low_vis & aud_fp_ctx).astype(np.float64)
        boost_mask = ((dark_d >= dark_p85) & ((cut > 0.5) | (face_delta >= face_p85))).astype(np.float64)

        best_ap = -1.0
        best_pair = (0.0, 0.0)
        for b_aud in (0.0, 0.3, 0.6, 1.0):
            for b_vis in (0.0, 0.2, 0.4, 0.6):
                z_try = z[tr] - b_aud * pen_mask[tr] + b_vis * boost_mask[tr]
                ap = float(average_precision_score(y_ev[tr], _sigmoid(z_try)))
                if ap > best_ap:
                    best_ap = ap
                    best_pair = (b_aud, b_vis)

        b_aud, b_vis = best_pair
        gated_prob[va] = _sigmoid(z[va] - b_aud * pen_mask[va] + b_vis * boost_mask[va])
        fold_betas[str(k)] = {"beta_aud": b_aud, "beta_vis": b_vis}

    return gated_prob, {"fold_betas": fold_betas}


def main() -> None:
    parser = argparse.ArgumentParser(description="SnapGuard v2.0 Pruning & Calibration Pipeline")
    parser.add_argument(
        "--m4-lgbm-oof",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "m4_lgbm_core_60d" / "oof_full.parquet",
        help="Path to core_60d M4_LGBM OOF parquet (falls back to contracts if missing)",
    )
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "v2_pipeline")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    df = _load_and_align_streams()
    used_core60 = False
    if args.m4_lgbm_oof.exists():
        core_df = pd.read_parquet(args.m4_lgbm_oof, columns=["video_id", "timestamp_sec", "prob"])
        core_df = core_df.rename(columns={"prob": "p_m4_full_core60"})
        df = df.merge(core_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        assert not df["p_m4_full_core60"].isna().any(), "NaNs aligning core_60d OOF"
        df["p_m4_full_v1"] = df["p_m4_full"]
        df["p_m4_full"] = df["p_m4_full_core60"].astype(np.float32)
        used_core60 = True
        print(f"[v2] Replaced p_m4_full with core_60d OOF from {args.m4_lgbm_oof}")

    y = df["is_jumpscare_event"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)

    # Fine height grid around calibrated range for threshold stability measurement
    fine_grid = dict(DEFAULT_PP_GRID)
    fine_grid["height"] = [round(0.05 + 0.025 * i, 4) for i in range(25)]  # 0.05 .. 0.65

    results: Dict[str, Any] = {
        "used_core60d_m4_lgbm": used_core60,
        "active_streams": PRUNED_3_STREAMS,
        "calibration": {},
        "experiments": {},
    }

    # Compare temp_scale vs platt calibration
    best_cal_method = "platt"
    best_cal_brier = 1e9
    cal_streams_by_method: Dict[str, Dict[str, np.ndarray]] = {}
    for method in ("temp_scale", "platt"):
        cal_map: Dict[str, np.ndarray] = {}
        cal_info: Dict[str, Any] = {}
        briers = []
        for s_col in PRUNED_3_STREAMS:
            cp, info = calibrate_stream_oof(df[s_col].to_numpy(), y, folds, method=method)
            cal_map[s_col] = cp
            cal_info[s_col] = info
            briers.append(info["brier_after"])
        mean_brier = float(np.mean(briers))
        results["calibration"][method] = {
            "mean_brier_after": round(mean_brier, 6),
            "streams": cal_info,
        }
        cal_streams_by_method[method] = cal_map
        if mean_brier < best_cal_brier:
            best_cal_brier = mean_brier
            best_cal_method = method

    print(f"[v2] Best calibration method: {best_cal_method} (mean Brier={best_cal_brier:.6f})")
    cal_streams = cal_streams_by_method[best_cal_method]

    # Build 15D compact meta features (EXP-03)
    X_15d, feat_names_15d = build_compact_meta_15d(df, cal_streams, PRUNED_3_STREAMS)
    results["meta_n_features"] = len(feat_names_15d)
    results["meta_feature_names"] = feat_names_15d
    print(f"[v2] Built compact meta matrix: {X_15d.shape} -> {feat_names_15d}")

    # Single L2 LogReg stacker (EXP-04)
    oof_l2, stacker_info = fit_single_l2_stacker_nested_c(X_15d, y, folds, c_grid=(0.01, 0.05, 0.2))
    results["stacker_info"] = stacker_info

    # Evaluate post-processing: mean_f1 vs worst_fold objective
    base_eval_df = df[["video_id", "timestamp_sec", "fold", "is_jumpscare_event", "is_jumpscare_onset"]].copy()
    base_eval_df["model"] = "SnapGuard_v2_L2"
    base_eval_df["prob"] = oof_l2

    pp_mean = tune_postprocess_nested_cv(
        base_eval_df, grid=fine_grid, max_fa_per_10min=0.50, objective="mean_f1"
    )
    pp_worst = tune_postprocess_nested_cv(
        base_eval_df, grid=fine_grid, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5
    )

    sum_mean = summarize_pp(pp_mean)
    sum_worst = summarize_pp(pp_worst)
    results["experiments"]["exp04_l2_mean_obj"] = sum_mean
    results["experiments"]["exp04_l2_worst_fold_obj"] = sum_worst

    print(
        f"[v2:EXP-04 mean_f1]    Overall F1={sum_mean['overall_f1']} | Worst={sum_mean['worst_fold_f1']} | "
        f"Std={sum_mean['fold_std']} | FA/10m={sum_mean['fa_per_10min']} | F1_FA={sum_mean['fold1_fa_per_10min']} | "
        f"zero_fp={sum_mean['zero_vid_fp']} | h_spread={sum_mean['height_spread']}"
    )
    print(
        f"[v2:EXP-04 worst_fold] Overall F1={sum_worst['overall_f1']} | Worst={sum_worst['worst_fold_f1']} | "
        f"Std={sum_worst['fold_std']} | FA/10m={sum_worst['fa_per_10min']} | F1_FA={sum_worst['fold1_fa_per_10min']} | "
        f"zero_fp={sum_worst['zero_vid_fp']} | h_spread={sum_worst['height_spread']}"
    )

    # Pick better EXP-04 operating mode (prioritize Worst-Fold F1, then Std)
    selected_exp04 = sum_worst if (
        sum_worst["worst_fold_f1"], -sum_worst["fold_std"], sum_worst["overall_f1"]
    ) >= (
        sum_mean["worst_fold_f1"], -sum_mean["fold_std"], sum_mean["overall_f1"]
    ) else sum_mean
    selected_pp = pp_worst if selected_exp04 is sum_worst else pp_mean
    results["selected_exp04_mode"] = "worst_fold" if selected_exp04 is sum_worst else "mean_f1"

    # EXP-05 Conditional Trigger Check
    f0_rec = selected_exp04["fold0_recall"] or 0.0
    f1_fa = selected_exp04["fold1_fa_per_10min"] or 0.0
    io_fp = selected_exp04["intro_fp"] + selected_exp04["outro_fp"]
    trigger_exp05 = (f0_rec < 0.35) or (f1_fa > 0.60) or (io_fp > 2)
    results["exp05_triggered"] = trigger_exp05
    results["exp05_trigger_values"] = {"fold0_recall": f0_rec, "fold1_fa10m": f1_fa, "intro_outro_fp": io_fp}

    final_prob = oof_l2
    final_pp = selected_pp
    final_summary = selected_exp04

    if trigger_exp05:
        print(f"[v2:EXP-05] Triggered ({results['exp05_trigger_values']}); running 2-scalar gating...")
        gated_prob, gate_info = apply_asymmetric_gating_oof(oof_l2, df, folds)
        gate_df = base_eval_df.copy()
        gate_df["prob"] = gated_prob
        pp_gate = tune_postprocess_nested_cv(
            gate_df, grid=fine_grid, max_fa_per_10min=0.50,
            objective=results["selected_exp04_mode"], fa_penalty_lambda=0.5,
        )
        sum_gate = summarize_pp(pp_gate)
        results["experiments"]["exp05_gated"] = sum_gate
        results["exp05_gate_info"] = gate_info
        # Adopt only if it improves Worst-Fold F1 or reduces zero_vid_fp without hurting overall F1 > 0.01
        adopt = (
            sum_gate["worst_fold_f1"] >= selected_exp04["worst_fold_f1"]
            and sum_gate["overall_f1"] >= selected_exp04["overall_f1"] - 0.01
            and (sum_gate["zero_vid_fp"] < selected_exp04["zero_vid_fp"] or sum_gate["worst_fold_f1"] > selected_exp04["worst_fold_f1"])
        )
        results["exp05_adopted"] = adopt
        print(
            f"[v2:EXP-05 gated] Overall F1={sum_gate['overall_f1']} | Worst={sum_gate['worst_fold_f1']} | "
            f"Std={sum_gate['fold_std']} | zero_fp={sum_gate['zero_vid_fp']} | adopted={adopt}"
        )
        if adopt:
            final_prob = gated_prob
            final_pp = pp_gate
            final_summary = sum_gate
    else:
        results["exp05_adopted"] = False
        print("[v2:EXP-05] HOLD (Not Needed)")

    # Save OOF parquet + 5-fold export JSON (NO fold-0-only skew)
    out_oof = base_eval_df.copy()
    out_oof["prob"] = final_prob
    out_oof["prob_ema"] = final_pp["oof_prob_ema"]
    out_oof.to_parquet(args.out_dir / "oof_v2_calibrated_l2.parquet", index=False)

    export_bundle = {
        "version": "SnapGuard_v2.0",
        "export_policy": "5-fold_ensemble_average_no_fold0_skew",
        "used_core60d_m4_lgbm": used_core60,
        "active_streams": PRUNED_3_STREAMS,
        "calibration_method": best_cal_method,
        "calibration_params_5fold": results["calibration"][best_cal_method]["streams"],
        "meta_feature_names": feat_names_15d,
        "stacker_5fold": stacker_info["fold_models"],
        "postprocess_params_5fold": final_summary["per_fold_params"],
    }
    with open(args.out_dir / "v2_stacker_5fold.json", "w", encoding="utf-8") as f:
        json.dump(export_bundle, f, indent=2)

    results["final_summary"] = final_summary
    results["wall_sec"] = round(time.perf_counter() - t0, 2)
    with open(args.out_dir / "v2_pipeline_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"[v2] Saved results to {args.out_dir} in {results['wall_sec']:.1f}s")


if __name__ == "__main__":
    main()
