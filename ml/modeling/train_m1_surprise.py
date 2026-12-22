"""Gate 3 (Track B-1): M1_LGBM + Self-Supervised Surprise 3D (M1_Surprise).

Trains 5-fold LightGBM combining Gate-1 43D features with per-fold leakage-free
Surprise 3D (`surprise_aud`, `surprise_vis`, `surprise_joint` from
`contracts/surprise_fold{k}.parquet`) + strictly bounded causal & lookahead
rolling statistics (future <= 8 steps = 4.0s buffer B).

Compliance (SWARM_CONTRACT.md):
- Reuses read-only Gate 1 (`src/dataset_lookahead.py`) and shared modules
  (`src/postprocess.py`, `src/eval_events.py`, `src/loss.py`).
- Left-merges `contracts/surprise_fold{k}.parquet` strictly per fold k on
  `(video_id, timestamp_sec)`; fits `log1p + RobustScaler` on fold-k Train crop
  frames ONLY, clips to [-5.0, 5.0], transform-only on Val.
- Internal train-only early stopping (Val fold k never touched).
- Nested-CV post-processing tuned strictly on the other 4 folds' OOF.
- Saves `contracts/oof_predictions_m1_surprise.parquet` and `outputs/m1_surprise/metrics.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.dataset_lookahead import build_video_sequences, get_fold, load_raw_dataset
from src.eval_events import (
    benchmark_cpu_latency,
    match_events_single_video,
    prepare_video_gt_cache,
    save_oof_parquet,
)
from src.postprocess import tune_postprocess_nested_cv
from src.train_m1_lgbm import (
    CONTRAST_COLS as BASE_CONTRAST_COLS,
    LAG_LEAD_COLS as BASE_LAG_LEAD_COLS,
    MAX_FUTURE_STEPS,
    ROLLING_COLS as BASE_ROLLING_COLS,
    SEED,
    _rolling_future_stats,
    _rolling_past_stats,
    _shift_segment,
    _sigmoid,
    make_lgbm_focal_hn_objective,
    make_lgbm_pr_auc_eval,
    split_internal_train_val,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONTRACTS_DIR = PROJECT_ROOT / "contracts"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "m1_surprise"
OOF_PATH = CONTRACTS_DIR / "oof_predictions_m1_surprise.parquet"
M1_BASELINE_OOF_PATH = CONTRACTS_DIR / "oof_predictions_m1_lgbm.parquet"
M1_BASELINE_METRICS_PATH = PROJECT_ROOT / "outputs" / "m1_lgbm" / "metrics.json"
MODEL_NAME = "M1_Surprise"

SURPRISE_COLS: Tuple[str, ...] = (
    "surprise_aud",
    "surprise_vis",
    "surprise_joint",
)

LAG_LEAD_COLS: Tuple[str, ...] = BASE_LAG_LEAD_COLS + SURPRISE_COLS
ROLLING_COLS: Tuple[str, ...] = BASE_ROLLING_COLS + SURPRISE_COLS
CONTRAST_COLS: Tuple[str, ...] = BASE_CONTRAST_COLS + SURPRISE_COLS


def merge_and_scale_surprise(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fold: int,
    clip_range: Tuple[float, float] = (-5.0, 5.0),
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Left-merge contracts/surprise_fold{k}.parquet and fit train-only RobustScaler."""
    sp_path = CONTRACTS_DIR / f"surprise_fold{int(fold)}.parquet"
    if not sp_path.exists():
        raise FileNotFoundError(f"Missing surprise parquet: {sp_path}")

    sp_df = pd.read_parquet(
        sp_path,
        columns=["video_id", "timestamp_sec", *SURPRISE_COLS],
    )
    sp_df["video_id"] = sp_df["video_id"].astype(str)
    sp_df["timestamp_sec"] = sp_df["timestamp_sec"].astype(np.float64)

    tr = train_df.copy()
    va = val_df.copy()
    tr["video_id"] = tr["video_id"].astype(str)
    va["video_id"] = va["video_id"].astype(str)

    tr = tr.merge(sp_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    va = va.merge(sp_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

    if tr[list(SURPRISE_COLS)].isna().any().any() or va[list(SURPRISE_COLS)].isna().any().any():
        raise ValueError(f"NaNs detected after left-merge of surprise_fold{fold}.parquet")

    # Sign-safe log1p + RobustScaler fitted STRICTLY on fold-k train crop frames
    X_tr_raw = np.log1p(np.clip(tr[list(SURPRISE_COLS)].to_numpy(dtype=np.float64), 0.0, None))
    X_va_raw = np.log1p(np.clip(va[list(SURPRISE_COLS)].to_numpy(dtype=np.float64), 0.0, None))

    scaler = RobustScaler()
    X_tr_sc = np.clip(scaler.fit_transform(X_tr_raw), clip_range[0], clip_range[1]).astype(
        np.float32
    )
    X_va_sc = np.clip(scaler.transform(X_va_raw), clip_range[0], clip_range[1]).astype(np.float32)

    if not np.isfinite(X_tr_sc).all() or not np.isfinite(X_va_sc).all():
        raise ValueError(f"Non-finite surprise features after scaling in fold {fold}")

    for idx, col in enumerate(SURPRISE_COLS):
        tr[col] = X_tr_sc[:, idx]
        va[col] = X_va_sc[:, idx]

    scaler_info = {
        "cols": list(SURPRISE_COLS),
        "center": [float(v) for v in scaler.center_],
        "scale": [float(v) for v in scaler.scale_],
        "clip": [float(clip_range[0]), float(clip_range[1])],
    }
    return tr, va, scaler_info


def build_surprise_temporal_feature_names(base_cols: Sequence[str]) -> List[str]:
    """Return deterministic ordered list of 46D base + bounded temporal feature names."""
    names: List[str] = list(base_cols)
    for col in LAG_LEAD_COLS:
        for k in (1, 2, 4):
            names.append(f"{col}_lag{k}")
        for k in (1, 2, 4, 6, 8):
            names.append(f"{col}_lead{k}")
    for col in ROLLING_COLS:
        names.extend(
            [
                f"{col}_past6_mean",
                f"{col}_past6_max",
                f"{col}_past12_mean",
                f"{col}_past12_std",
                f"{col}_fut3_mean",
                f"{col}_fut3_max",
                f"{col}_fut8_mean",
                f"{col}_fut8_max",
            ]
        )
    for col in CONTRAST_COLS:
        names.extend(
            [
                f"{col}_cur_minus_past6",
                f"{col}_fut3max_minus_past6",
                f"{col}_fut3max_minus_fut8mean",
            ]
        )
    return names


def build_surprise_temporal_features(
    df: pd.DataFrame,
    base_cols: Sequence[str],
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Build 46D + causal/lookahead rolling stats (future <= 8 steps) per contiguous segment."""
    col_to_idx = {c: i for i, c in enumerate(base_cols)}
    for c in set(LAG_LEAD_COLS) | set(ROLLING_COLS) | set(CONTRAST_COLS):
        if c not in col_to_idx:
            raise KeyError(f"Required column '{c}' missing from base_cols")

    feat_names = build_surprise_temporal_feature_names(base_cols)
    sequences = build_video_sequences(df, input_cols=base_cols)

    x_blocks: List[np.ndarray] = []
    y_ev_blocks: List[np.ndarray] = []
    y_on_blocks: List[np.ndarray] = []
    hn_blocks: List[np.ndarray] = []
    vid_blocks: List[np.ndarray] = []
    ts_blocks: List[np.ndarray] = []

    for seg in sequences:
        X_base = seg["X"]
        T = X_base.shape[0]
        if T == 0:
            continue

        extras: List[np.ndarray] = [X_base]
        past6_mean_cache: Dict[str, np.ndarray] = {}
        fut3_max_cache: Dict[str, np.ndarray] = {}
        fut8_mean_cache: Dict[str, np.ndarray] = {}

        for col in LAG_LEAD_COLS:
            arr = X_base[:, col_to_idx[col]]
            for k in (1, 2, 4):
                extras.append(_shift_segment(arr, k)[:, None])
            for k in (1, 2, 4, 6, 8):
                extras.append(_shift_segment(arr, -k)[:, None])

        for col in ROLLING_COLS:
            arr = X_base[:, col_to_idx[col]]
            p6_mean, p6_max, _ = _rolling_past_stats(arr, window=6)
            p12_mean, _, p12_std = _rolling_past_stats(arr, window=12)
            f3_mean, f3_max = _rolling_future_stats(arr, horizon=3)
            f8_mean, f8_max = _rolling_future_stats(arr, horizon=8)

            past6_mean_cache[col] = p6_mean
            fut3_max_cache[col] = f3_max
            fut8_mean_cache[col] = f8_mean

            extras.extend(
                [
                    p6_mean[:, None],
                    p6_max[:, None],
                    p12_mean[:, None],
                    p12_std[:, None],
                    f3_mean[:, None],
                    f3_max[:, None],
                    f8_mean[:, None],
                    f8_max[:, None],
                ]
            )

        for col in CONTRAST_COLS:
            arr = X_base[:, col_to_idx[col]]
            extras.extend(
                [
                    (arr - past6_mean_cache[col])[:, None],
                    (fut3_max_cache[col] - past6_mean_cache[col])[:, None],
                    (fut3_max_cache[col] - fut8_mean_cache[col])[:, None],
                ]
            )

        X_seg_full = np.concatenate(extras, axis=1).astype(np.float32, copy=False)
        x_blocks.append(X_seg_full)
        y_ev_blocks.append(seg["y_event"])
        y_on_blocks.append(seg["y_onset"])
        hn_blocks.append(seg["is_hard_negative"])
        vid_blocks.append(np.full(T, seg["video_id"], dtype=object))
        ts_blocks.append(seg["timestamps"])

    X_all = np.concatenate(x_blocks, axis=0)
    if not np.isfinite(X_all).all():
        raise ValueError("Non-finite values detected in M1_Surprise temporal features")

    meta = {
        "y_event": np.concatenate(y_ev_blocks, axis=0),
        "y_onset": np.concatenate(y_on_blocks, axis=0),
        "is_hard_negative": np.concatenate(hn_blocks, axis=0),
        "video_id": np.concatenate(vid_blocks, axis=0),
        "timestamp_sec": np.concatenate(ts_blocks, axis=0),
    }
    return X_all, feat_names, meta


def analyze_unseen_shock_recall(
    m1_oof_df: pd.DataFrame,
    m1_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]],
    surp_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """Compare onset-level recall between M1_LGBM and M1_Surprise, sliced by physical shock."""
    raw_df, _ = load_raw_dataset(use_cache=True)
    onset_rows = raw_df.loc[
        raw_df["is_jumpscare_onset"] == 1,
        ["video_id", "timestamp_sec", "rms_surge", "visual_shock", "av_shock_prod"],
    ].copy()
    onset_rows["video_id"] = onset_rows["video_id"].astype(str)

    # Define "unseen / subtle shock" as onsets below median av_shock_prod (and bottom quartile)
    med_shock = float(onset_rows["av_shock_prod"].median())
    q25_shock = float(onset_rows["av_shock_prod"].quantile(0.25))

    gt_cache = prepare_video_gt_cache(m1_oof_df)

    def _get_matched_onset_set(
        peaks_map: Dict[str, Tuple[np.ndarray, np.ndarray]]
    ) -> set[Tuple[str, float]]:
        caught: set[Tuple[str, float]] = set()
        for vid, info in gt_cache.items():
            gt_times = info["gt_times"]
            if gt_times.size == 0:
                continue
            pt, ps = peaks_map.get(
                vid, (np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64))
            )
            res = match_events_single_video(gt_times, pt, ps)
            for g_idx, _p_idx in res["matched_pairs"]:
                caught.add((vid, float(gt_times[g_idx])))
        return caught

    m1_caught = _get_matched_onset_set(m1_peaks)
    surp_caught = _get_matched_onset_set(surp_peaks)

    newly_caught = sorted(surp_caught - m1_caught)
    lost = sorted(m1_caught - surp_caught)

    def _subset_recall(mask: pd.Series) -> Dict[str, Any]:
        sub = onset_rows.loc[mask]
        keys = {(str(r.video_id), float(r.timestamp_sec)) for r in sub.itertuples(index=False)}
        n_tot = len(keys)
        n_m1 = len(keys & m1_caught)
        n_sp = len(keys & surp_caught)
        return {
            "n_onsets": n_tot,
            "m1_tp": n_m1,
            "m1_recall": float(n_m1) / float(n_tot) if n_tot else 0.0,
            "surprise_tp": n_sp,
            "surprise_recall": float(n_sp) / float(n_tot) if n_tot else 0.0,
            "delta_recall": (float(n_sp) - float(n_m1)) / float(n_tot) if n_tot else 0.0,
        }

    return {
        "total_onsets": int(len(onset_rows)),
        "m1_tp": int(len(m1_caught)),
        "surprise_tp": int(len(surp_caught)),
        "newly_caught_count": int(len(newly_caught)),
        "lost_count": int(len(lost)),
        "net_tp_delta": int(len(surp_caught) - len(m1_caught)),
        "low_shock_below_median": _subset_recall(onset_rows["av_shock_prod"] <= med_shock),
        "high_shock_above_median": _subset_recall(onset_rows["av_shock_prod"] > med_shock),
        "subtle_shock_bottom_q25": _subset_recall(onset_rows["av_shock_prod"] <= q25_shock),
        "av_shock_prod_median": med_shock,
        "av_shock_prod_q25": q25_shock,
    }


def train_and_evaluate_m1_surprise(
    alpha: float = 0.25,
    gamma: float = 2.0,
    hn_weight: float = 3.0,
) -> Dict[str, Any]:
    """Train 5-fold M1_Surprise, run nested-CV postprocess, save OOF & delta vs M1_LGBM."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    oof_chunks: List[pd.DataFrame] = []
    feat_names_ref: List[str] = []
    gain_imp: np.ndarray | None = None
    fold_train_info: List[Dict[str, Any]] = []
    surprise_scalers: Dict[str, Any] = {}
    sample_val_row: np.ndarray | None = None
    fold0_model: lgb.Booster | None = None

    base_params: Dict[str, Any] = {
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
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
        train_df, val_df, sp_scaler_info = merge_and_scale_surprise(
            fold_data["train_df"], fold_data["val_df"], fold=k
        )
        surprise_scalers[str(k)] = sp_scaler_info
        all_base_cols = base_43_cols + list(SURPRISE_COLS)

        X_tr_all, feat_names, tr_meta = build_surprise_temporal_features(train_df, all_base_cols)
        X_va, _, va_meta = build_surprise_temporal_features(val_df, all_base_cols)

        if not feat_names_ref:
            feat_names_ref = feat_names
            gain_imp = np.zeros(len(feat_names), dtype=np.float64)
            sample_val_row = X_va[:1].copy()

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
        best_iter = max(150, int(model_es.best_iteration or 280))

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
        model_full.save_model(str(OUTPUT_DIR / f"lgbm_surprise_fold{k}.txt"))

        assert gain_imp is not None
        gain_imp += model_full.feature_importance(importance_type="gain") / 5.0
        if k == 0:
            fold0_model = model_full

        val_prob = _sigmoid(model_full.predict(X_va))
        fold_oof = pd.DataFrame(
            {
                "video_id": va_meta["video_id"].astype(str),
                "timestamp_sec": va_meta["timestamp_sec"].astype(np.float64),
                "fold": np.full(len(X_va), k, dtype=np.int64),
                "model": np.full(len(X_va), MODEL_NAME, dtype=object),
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
                "n_val_rows": int(len(X_va)),
                "n_features": int(len(feat_names)),
                "best_iter": best_iter,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"[M1_Surprise] Fold {k}: train={len(X_tr_all)}, val={len(X_va)}, "
            f"n_feat={len(feat_names)}, best_iter={best_iter}, time={elapsed:.1f}s"
        )

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    oof_df = oof_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(
        drop=True
    )

    pp_unconstrained = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=None)
    pp_fa_gate = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=0.50)

    m_unc = pp_unconstrained["overall_metrics"]
    m_con = pp_fa_gate["overall_metrics"]
    if m_con["event_f1"] >= m_unc["event_f1"] - 0.01:
        selected_pp = pp_fa_gate
        selected_mode = "fa_le_0.50_constrained"
    else:
        selected_pp = pp_unconstrained
        selected_mode = "unconstrained_f1_optimal"

    oof_df["prob_ema"] = selected_pp["oof_prob_ema"]
    saved_path = save_oof_parquet(oof_df, OOF_PATH)

    # Single-thread CPU 1-step latency benchmark
    assert fold0_model is not None and sample_val_row is not None

    def _one_step_predict() -> float:
        return float(_sigmoid(fold0_model.predict(sample_val_row, num_threads=1))[0])

    latency = benchmark_cpu_latency(_one_step_predict, n_warmup=30, n_runs=300)

    # Compare vs M1_LGBM baseline (both FA<=0.50 and unconstrained)
    delta_vs_m1: Dict[str, Any] = {}
    unseen_shock_analysis: Dict[str, Any] = {}
    if M1_BASELINE_METRICS_PATH.exists() and M1_BASELINE_OOF_PATH.exists():
        with open(M1_BASELINE_METRICS_PATH, "r", encoding="utf-8") as f:
            m1_meta = json.load(f)
        m1_fa = m1_meta["fa_constrained_metrics"]
        m1_unc = m1_meta["unconstrained_metrics"]

        delta_vs_m1 = {
            "fa_le_0.50_delta": {
                "event_f1": m_con["event_f1"] - m1_fa["event_f1"],
                "precision": m_con["precision"] - m1_fa["precision"],
                "recall": m_con["recall"] - m1_fa["recall"],
                "window_pr_auc": m_con["window_pr_auc"] - m1_fa["window_pr_auc"],
                "window_auroc": m_con["window_auroc"] - m1_fa["window_auroc"],
                "onset_pr_auc": m_con["onset_pr_auc"] - m1_fa["onset_pr_auc"],
                "fa_per_10min": m_con["fa_per_10min"] - m1_fa["fa_per_10min"],
                "zero_vid_fp": int(m_con["zero_vid_fp"] - m1_fa["zero_vid_fp"]),
                "intro_fp": int(m_con["intro_fp"] - m1_fa["intro_fp"]),
                "outro_fp": int(m_con["outro_fp"] - m1_fa["outro_fp"]),
            },
            "unconstrained_delta": {
                "event_f1": m_unc["event_f1"] - m1_unc["event_f1"],
                "precision": m_unc["precision"] - m1_unc["precision"],
                "recall": m_unc["recall"] - m1_unc["recall"],
                "fa_per_10min": m_unc["fa_per_10min"] - m1_unc["fa_per_10min"],
                "zero_vid_fp": int(m_unc["zero_vid_fp"] - m1_unc["zero_vid_fp"]),
            },
        }

        m1_oof_df = pd.read_parquet(M1_BASELINE_OOF_PATH)
        m1_pp_fa = tune_postprocess_nested_cv(m1_oof_df, max_fa_per_10min=0.50)
        unseen_shock_analysis = analyze_unseen_shock_recall(
            m1_oof_df=m1_oof_df,
            m1_peaks=m1_pp_fa["oof_peaks"],
            surp_peaks=pp_fa_gate["oof_peaks"],
        )

    assert gain_imp is not None
    total_gain = float(np.sum(gain_imp))
    surprise_mask = np.array([name.startswith("surprise_") for name in feat_names_ref], dtype=bool)
    surprise_gain_share = float(np.sum(gain_imp[surprise_mask])) / total_gain if total_gain > 0 else 0.0

    top_idx = np.argsort(-gain_imp)[:25]
    top_features = [
        {"feature": feat_names_ref[i], "gain": float(gain_imp[i])} for i in top_idx
    ]
    top_surprise_idx = [i for i in np.argsort(-gain_imp) if feat_names_ref[i].startswith("surprise_")][:10]
    top_surprise_features = [
        {"feature": feat_names_ref[i], "gain": float(gain_imp[i])} for i in top_surprise_idx
    ]

    summary = {
        "model": MODEL_NAME,
        "oof_path": str(saved_path),
        "n_features": len(feat_names_ref),
        "hyperparams": {
            "alpha": alpha,
            "gamma": gamma,
            "hn_weight": hn_weight,
            "max_future_steps": MAX_FUTURE_STEPS,
            "buffer_sec": 4.0,
        },
        "selected_operating_mode": selected_mode,
        "overall_metrics": selected_pp["overall_metrics"],
        "unconstrained_metrics": m_unc,
        "fa_constrained_metrics": m_con,
        "delta_vs_m1_lgbm": delta_vs_m1,
        "unseen_shock_recall_analysis": unseen_shock_analysis,
        "surprise_gain_share": surprise_gain_share,
        "top_10_surprise_features": top_surprise_features,
        "top_25_features": top_features,
        "per_fold_params": {str(k): v for k, v in selected_pp["per_fold_params"].items()},
        "per_fold_val_metrics": {
            str(k): v for k, v in selected_pp["per_fold_val_metrics"].items()
        },
        "fold_train_info": fold_train_info,
        "surprise_scalers": surprise_scalers,
        "cpu_latency_1step": latency,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== M1_Surprise Nested-CV OOF Summary ===")
    print(f"Selected mode: {selected_mode} | Surprise gain share: {surprise_gain_share*100:.2f}%")
    om = selected_pp["overall_metrics"]
    print(
        f"Event F1={om['event_f1']:.4f} | P={om['precision']:.4f} | R={om['recall']:.4f} | "
        f"TP={om['tp']} FP={om['fp']} FN={om['fn']}"
    )
    print(
        f"Window PR-AUC={om['window_pr_auc']:.4f} AUROC={om['window_auroc']:.4f} | "
        f"Onset PR-AUC={om['onset_pr_auc']:.4f} AUROC={om['onset_auroc']:.4f}"
    )
    print(
        f"FA/hr={om['fa_per_hr']:.3f} | FA/10min={om['fa_per_10min']:.4f} | "
        f"zero_vid_fp={om['zero_vid_fp']} ({om['zero_vid_with_fp']}/{om['n_zero_js_videos']} vids)"
    )
    print(
        f"intro_fp={om['intro_fp']} | outro_fp={om['outro_fp']} | "
        f"mean_lead={om['mean_lead_sec']:.2f}s | CPU 1-step={latency['mean_ms']:.3f} ms"
    )
    print(
        f"[Alt Unconstrained] F1={m_unc['event_f1']:.4f}, FA/10min={m_unc['fa_per_10min']:.4f}, "
        f"zero_vid_fp={m_unc['zero_vid_fp']}"
    )
    print(
        f"[Alt FA<=0.50]      F1={m_con['event_f1']:.4f}, FA/10min={m_con['fa_per_10min']:.4f}, "
        f"zero_vid_fp={m_con['zero_vid_fp']}"
    )
    if delta_vs_m1:
        d = delta_vs_m1["fa_le_0.50_delta"]
        print(
            f"[Delta vs M1_LGBM @FA<=0.50] dF1={d['event_f1']:+.4f}, "
            f"dWinPRAUC={d['window_pr_auc']:+.4f}, dFA10={d['fa_per_10min']:+.4f}, "
            f"dZeroFP={d['zero_vid_fp']:+d}"
        )
    if unseen_shock_analysis:
        ls = unseen_shock_analysis["low_shock_below_median"]
        q25 = unseen_shock_analysis["subtle_shock_bottom_q25"]
        print(
            f"[Unseen Shock Recall] Low-Shock(<med): {ls['m1_recall']:.4f} -> {ls['surprise_recall']:.4f} "
            f"({ls['delta_recall']:+.4f}) | Subtle(Q25): {q25['m1_recall']:.4f} -> {q25['surprise_recall']:.4f} "
            f"({q25['delta_recall']:+.4f}) | Newly caught={unseen_shock_analysis['newly_caught_count']}, "
            f"Lost={unseen_shock_analysis['lost_count']}"
        )
    return summary


if __name__ == "__main__":
    train_and_evaluate_m1_surprise()
