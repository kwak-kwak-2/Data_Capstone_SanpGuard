"""M1_LGBM: Lookahead-Buffered LightGBM with Focal+Hard-Negative Loss for SnapGuard.

Trains 5-fold LightGBM on 43D Gate-1 preprocessed features + strictly bounded
causal & lookahead rolling statistics (future <= 8 steps = 4.0s buffer B).

Key compliance rules (SWARM_CONTRACT.md):
- Data loaded strictly via `src.dataset_lookahead.get_fold(k)` (columns by NAME, no iloc).
- Train on Train crops (+-60s onset + 10-20% Hard Negatives); Val on 100% FULL timelines.
- Loss: Custom Binary Focal Loss + Hard-Negative multiplier (no large pos_weight).
- Early stopping uses an internal train-only video split (Val fold k is never touched).
- Post-processing (EMA + scipy.signal.find_peaks, distance 12-16) tuned via nested CV
  strictly on the other 4 folds' OOF (`src.postprocess.tune_postprocess_nested_cv`).
- Saves `contracts/oof_predictions_m1_lgbm.parquet` (284,081 rows, SCHEMAS.md compliant)
  and `outputs/m1_lgbm/metrics.json`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.dataset_lookahead import (
    AUX_TARGET_COL,
    PRIMARY_TARGET_COL,
    build_video_sequences,
    get_fold,
)
from src.eval_events import (
    benchmark_cpu_latency,
    save_oof_parquet,
)
from src.postprocess import tune_postprocess_nested_cv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "m1_lgbm"
OOF_PATH = PROJECT_ROOT / "contracts" / "oof_predictions_m1_lgbm.parquet"
MODEL_NAME = "M1_LGBM"
SEED = 42
MAX_FUTURE_STEPS = 8  # 4.0s at 2 FPS (strict buffer B limit)

# Feature subsets selected strictly by NAME for temporal rolling/lag/lead stats
LAG_LEAD_COLS: Tuple[str, ...] = (
    "rms_surge",
    "hf_scream",
    "bass_punch",
    "ewma_diff_rms",
    "visual_shock",
    "abs_darkness_deriv",
    "ewma_diff_flow",
    "av_shock_prod",
    "av_flash_scream",
    "jcut_proxy_aud_drop_lead",
)

ROLLING_COLS: Tuple[str, ...] = (
    "rms",
    "rms_surge",
    "hf_scream",
    "bass_punch",
    "visual_shock",
    "flow_mag",
    "abs_darkness_deriv",
    "darkness",
    "av_shock_prod",
    "av_flash_scream",
    "jcut_proxy_aud_drop_lead",
)

CONTRAST_COLS: Tuple[str, ...] = (
    "rms_surge",
    "hf_scream",
    "visual_shock",
    "av_shock_prod",
    "av_flash_scream",
)


def _rolling_past_stats(arr: np.ndarray, window: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal rolling [t - window + 1 .. t] mean, max, std over a 1D segment."""
    n = arr.shape[0]
    if n == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty, empty
    s = pd.Series(arr, dtype=np.float64)
    r = s.rolling(window=window, min_periods=1)
    mean = r.mean().to_numpy(dtype=np.float32)
    mx = r.max().to_numpy(dtype=np.float32)
    std = r.std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    return mean, mx, std


def _rolling_future_stats(arr: np.ndarray, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bounded lookahead rolling [t + 1 .. t + horizon] mean and max (horizon <= 8)."""
    if horizon < 1 or horizon > MAX_FUTURE_STEPS:
        raise ValueError(f"Future horizon {horizon} exceeds buffer B max ({MAX_FUTURE_STEPS})")
    n = arr.shape[0]
    if n == 0:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty
    if n == 1:
        zeros = np.zeros((1,), dtype=np.float32)
        return zeros, zeros

    # Shift left by 1 so index t sees arr[t+1], then reverse-roll causal window of size `horizon`
    shifted = np.empty(n, dtype=np.float64)
    shifted[:-1] = arr[1:]
    shifted[-1] = arr[-1]  # edge pad last step

    rev = pd.Series(shifted[::-1], dtype=np.float64)
    r = rev.rolling(window=horizon, min_periods=1)
    fut_mean = r.mean().to_numpy(dtype=np.float32)[::-1].copy()
    fut_max = r.max().to_numpy(dtype=np.float32)[::-1].copy()
    return fut_mean, fut_max


def _shift_segment(arr: np.ndarray, steps: int) -> np.ndarray:
    """Shift 1D segment: steps > 0 is past lag (t - steps), steps < 0 is future lead (t + |steps|)."""
    if steps < -MAX_FUTURE_STEPS:
        raise ValueError(f"Lead {-steps} exceeds buffer B max ({MAX_FUTURE_STEPS})")
    n = arr.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    out = np.empty(n, dtype=np.float32)
    if steps > 0:
        if steps >= n:
            out[:] = arr[0]
        else:
            out[:steps] = arr[0]
            out[steps:] = arr[:-steps]
    elif steps < 0:
        lead = -steps
        if lead >= n:
            out[:] = arr[-1]
        else:
            out[:-lead] = arr[lead:]
            out[-lead:] = arr[-1]
    else:
        out[:] = arr
    return out


def build_temporal_feature_names(base_cols: Sequence[str]) -> List[str]:
    """Return deterministic ordered list of base + engineered temporal feature names."""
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


def build_temporal_features(
    df: pd.DataFrame,
    base_cols: Sequence[str],
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray]]:
    """Build 43D + causal/lookahead rolling features strictly per contiguous segment.

    Never stitches across video boundaries or disjoint train crop gaps.
    All future lookahead operations stay strictly <= 8 steps (4.0s buffer B).
    """
    col_to_idx = {c: i for i, c in enumerate(base_cols)}
    for c in set(LAG_LEAD_COLS) | set(ROLLING_COLS) | set(CONTRAST_COLS):
        if c not in col_to_idx:
            raise KeyError(f"Required base column '{c}' missing from input_cols")

    feat_names = build_temporal_feature_names(base_cols)
    sequences = build_video_sequences(df, input_cols=base_cols)

    x_blocks: List[np.ndarray] = []
    y_ev_blocks: List[np.ndarray] = []
    y_on_blocks: List[np.ndarray] = []
    hn_blocks: List[np.ndarray] = []
    vid_blocks: List[np.ndarray] = []
    ts_blocks: List[np.ndarray] = []

    for seg in sequences:
        X_base = seg["X"]  # (T, 43)
        T = X_base.shape[0]
        if T == 0:
            continue

        extras: List[np.ndarray] = [X_base]
        past6_mean_cache: Dict[str, np.ndarray] = {}
        fut3_max_cache: Dict[str, np.ndarray] = {}
        fut8_mean_cache: Dict[str, np.ndarray] = {}

        # 1. Causal lags (-0.5s, -1.0s, -2.0s) and bounded leads (+0.5s, +1.0s, +2.0s, +3.0s, +4.0s)
        for col in LAG_LEAD_COLS:
            arr = X_base[:, col_to_idx[col]]
            for k in (1, 2, 4):
                extras.append(_shift_segment(arr, k)[:, None])
            for k in (1, 2, 4, 6, 8):
                extras.append(_shift_segment(arr, -k)[:, None])

        # 2. Past causal rolling (3s=6 steps, 6s=12 steps) + future buffer rolling (1.5s=3, 4.0s=8)
        for col in ROLLING_COLS:
            arr = X_base[:, col_to_idx[col]]
            p6_mean, p6_max, _p6_std = _rolling_past_stats(arr, window=6)
            p12_mean, _p12_max, p12_std = _rolling_past_stats(arr, window=12)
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

        # 3. Local peakiness / pre-post contrast within buffer B
        for col in CONTRAST_COLS:
            arr = X_base[:, col_to_idx[col]]
            p6_mean = past6_mean_cache[col]
            f3_max = fut3_max_cache[col]
            f8_mean = fut8_mean_cache[col]
            extras.extend(
                [
                    (arr - p6_mean)[:, None],
                    (f3_max - p6_mean)[:, None],
                    (f3_max - f8_mean)[:, None],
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
        raise ValueError("Non-finite values detected in M1_LGBM temporal features")

    meta = {
        "y_event": np.concatenate(y_ev_blocks, axis=0),
        "y_onset": np.concatenate(y_on_blocks, axis=0),
        "is_hard_negative": np.concatenate(hn_blocks, axis=0),
        "video_id": np.concatenate(vid_blocks, axis=0),
        "timestamp_sec": np.concatenate(ts_blocks, axis=0),
    }
    return X_all, feat_names, meta


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def make_lgbm_focal_hn_objective(
    alpha: float = 0.25,
    gamma: float = 2.0,
    hn_weight: float = 3.0,
    is_hard_negative: np.ndarray | None = None,
) -> Callable[[np.ndarray, lgb.Dataset], Tuple[np.ndarray, np.ndarray]]:
    """Custom LightGBM Binary Focal Loss + Hard-Negative multiplier (exact grad & hess)."""

    def _fobj(preds: np.ndarray, train_data: lgb.Dataset) -> Tuple[np.ndarray, np.ndarray]:
        y = train_data.get_label().astype(np.float64)
        p = _sigmoid(preds.astype(np.float64))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)

        # Signed margin formulation for clean exact derivatives:
        # z = (2y - 1) * logit, p_t = sigmoid(z), loss = -alpha_t * (1 - p_t)^gamma * log(p_t)
        sign = 2.0 * y - 1.0
        p_t = np.where(y > 0.5, p, 1.0 - p)
        alpha_t = np.where(y > 0.5, alpha, 1.0 - alpha)
        q = 1.0 - p_t  # 1 - p_t
        log_pt = np.log(p_t)

        # u = q^gamma * (gamma * p_t * log(p_t) - q)  (dL/dz = alpha_t * u)
        u = np.power(q, gamma) * (gamma * p_t * log_pt - q)
        grad = alpha_t * sign * u

        # Second derivative d2L/dz2 = alpha_t * p_t * q * du/dp_t
        # du/dp_t = q^(gamma-1) * [ gamma * (-gamma*p_t*log_pt + q) + q*(gamma*log_pt + gamma + 1) ]
        # Simplified positive-definite hessian:
        q_gm1 = np.power(q, max(gamma - 1.0, 0.0)) if gamma >= 1.0 else np.power(q, gamma - 1.0)
        du_dpt = q_gm1 * (
            -gamma * gamma * p_t * log_pt
            + gamma * q
            + q * (gamma * log_pt + gamma + 1.0)
        )
        hess = alpha_t * p_t * q * du_dpt
        hess = np.maximum(hess, 1e-6)

        if is_hard_negative is not None and hn_weight > 1.0:
            hn_neg = (is_hard_negative > 0) & (y < 0.5)
            mult = np.where(hn_neg, hn_weight, 1.0)
            grad = grad * mult
            hess = hess * mult

        return grad, hess

    return _fobj


def make_lgbm_pr_auc_eval() -> Callable[[np.ndarray, lgb.Dataset], Tuple[str, float, bool]]:
    """Custom PR-AUC evaluator on sigmoid(raw_margin) for Focal objective."""
    from sklearn.metrics import average_precision_score

    def _feval(preds: np.ndarray, val_data: lgb.Dataset) -> Tuple[str, float, bool]:
        y = val_data.get_label()
        p = _sigmoid(preds)
        if y.sum() == 0 or y.sum() == len(y):
            return "pr_auc", 0.0, True
        return "pr_auc", float(average_precision_score(y, p)), True

    return _feval


def split_internal_train_val(
    video_ids: np.ndarray,
    y_onset: np.ndarray,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified group split strictly inside a fold's train videos."""
    unique_vids = np.unique(video_ids)
    vid_has_js = {
        str(v): int(np.any(y_onset[video_ids == v] == 1)) for v in unique_vids
    }
    pos_vids = sorted([v for v, flag in vid_has_js.items() if flag == 1])
    neg_vids = sorted([v for v, flag in vid_has_js.items() if flag == 0])

    rng = np.random.default_rng(seed)
    rng.shuffle(pos_vids)
    rng.shuffle(neg_vids)

    n_val_pos = max(1, int(round(len(pos_vids) * val_ratio)))
    n_val_neg = max(1, int(round(len(neg_vids) * val_ratio))) if neg_vids else 0
    val_set = set(pos_vids[:n_val_pos] + neg_vids[:n_val_neg])

    is_val = np.array([str(v) in val_set for v in video_ids], dtype=bool)
    return ~is_val, is_val


def train_and_evaluate_m1(
    alpha: float = 0.25,
    gamma: float = 2.0,
    hn_weight: float = 3.0,
    onset_blend_weight: float = 0.0,
) -> Dict[str, Any]:
    """Train 5-fold M1_LGBM (event + aux onset head), run nested-CV postprocess, save OOF."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    oof_chunks: List[pd.DataFrame] = []
    feat_names_ref: List[str] = []
    gain_imp_event: np.ndarray | None = None
    fold_train_info: List[Dict[str, Any]] = []
    sample_val_row: np.ndarray | None = None
    fold0_event_model: lgb.Booster | None = None
    fold0_onset_model: lgb.Booster | None = None
    fold0_init_ev: float = 0.0
    fold0_init_on: float = 0.0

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

    def _prior_logit(y: np.ndarray) -> float:
        rate = float(np.clip(np.mean(y), 1e-5, 1.0 - 1e-5))
        return float(np.log(rate / (1.0 - rate)))

    for k in range(5):
        t_fold = time.perf_counter()
        fold_data = get_fold(k=k, write_spec=False)
        input_cols = fold_data["input_cols"]
        train_df = fold_data["train_df"]
        val_df = fold_data["val_df"]

        X_tr_all, feat_names, tr_meta = build_temporal_features(train_df, input_cols)
        X_va, _, va_meta = build_temporal_features(val_df, input_cols)

        if not feat_names_ref:
            feat_names_ref = feat_names
            gain_imp_event = np.zeros(len(feat_names), dtype=np.float64)
            sample_val_row = X_va[:1].copy()

        # Internal train-only early stopping split (Val fold k is NEVER touched during training)
        fit_mask, es_mask = split_internal_train_val(
            tr_meta["video_id"], tr_meta["y_onset"], val_ratio=0.15, seed=SEED + k
        )

        # 1) Primary Event Model (`is_jumpscare_event`) with Focal + HN objective
        init_ev_fit = 0.0
        d_fit_ev = lgb.Dataset(
            X_tr_all[fit_mask],
            label=tr_meta["y_event"][fit_mask],
            feature_name=feat_names,
            free_raw_data=False,
        )
        d_es_ev = lgb.Dataset(
            X_tr_all[es_mask],
            label=tr_meta["y_event"][es_mask],
            feature_name=feat_names,
            reference=d_fit_ev,
            free_raw_data=False,
        )
        ev_fobj = make_lgbm_focal_hn_objective(
            alpha=alpha,
            gamma=gamma,
            hn_weight=hn_weight,
            is_hard_negative=tr_meta["is_hard_negative"][fit_mask],
        )
        params_k = dict(base_params)
        params_k["objective"] = ev_fobj
        params_k["metric"] = "None"

        model_ev = lgb.train(
            params_k,
            d_fit_ev,
            num_boost_round=1200,
            valid_sets=[d_es_ev],
            valid_names=["internal_es"],
            feval=make_lgbm_pr_auc_eval(),
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        best_iter_ev = max(150, int(model_ev.best_iteration or 280))

        # Refit on 100% of fold k's train crops for best_iter_ev rounds
        init_ev_full = 0.0
        d_full_ev = lgb.Dataset(
            X_tr_all,
            label=tr_meta["y_event"],
            feature_name=feat_names,
        )
        ev_fobj_full = make_lgbm_focal_hn_objective(
            alpha=alpha,
            gamma=gamma,
            hn_weight=hn_weight,
            is_hard_negative=tr_meta["is_hard_negative"],
        )
        params_full_ev = dict(base_params)
        params_full_ev["objective"] = ev_fobj_full
        params_full_ev["metric"] = "None"
        model_ev_full = lgb.train(
            params_full_ev,
            d_full_ev,
            num_boost_round=best_iter_ev,
        )
        model_ev_full.save_model(str(OUTPUT_DIR / f"lgbm_event_fold{k}.txt"))
        assert gain_imp_event is not None
        gain_imp_event += model_ev_full.feature_importance(importance_type="gain") / 5.0

        val_prob_ev = _sigmoid(model_ev_full.predict(X_va) + init_ev_full)

        # 2) Auxiliary Onset Model (`is_jumpscare_onset`) with Focal + HN objective + prior init_score
        if onset_blend_weight > 0.0:
            init_on_fit = _prior_logit(tr_meta["y_onset"][fit_mask])
            d_fit_on = lgb.Dataset(
                X_tr_all[fit_mask],
                label=tr_meta["y_onset"][fit_mask],
                init_score=np.full(int(fit_mask.sum()), init_on_fit, dtype=np.float64),
                feature_name=feat_names,
                free_raw_data=False,
            )
            d_es_on = lgb.Dataset(
                X_tr_all[es_mask],
                label=tr_meta["y_onset"][es_mask],
                init_score=np.full(int(es_mask.sum()), init_on_fit, dtype=np.float64),
                feature_name=feat_names,
                reference=d_fit_on,
                free_raw_data=False,
            )
            on_fobj = make_lgbm_focal_hn_objective(
                alpha=alpha,
                gamma=gamma,
                hn_weight=hn_weight,
                is_hard_negative=tr_meta["is_hard_negative"][fit_mask],
            )
            params_on = dict(base_params)
            params_on["objective"] = on_fobj
            params_on["metric"] = "None"
            model_on = lgb.train(
                params_on,
                d_fit_on,
                num_boost_round=1200,
                valid_sets=[d_es_on],
                valid_names=["internal_es"],
                feval=make_lgbm_pr_auc_eval(),
                callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
            )
            best_iter_on = max(50, int(model_on.best_iteration or 150))

            init_on_full = _prior_logit(tr_meta["y_onset"])
            d_full_on = lgb.Dataset(
                X_tr_all,
                label=tr_meta["y_onset"],
                init_score=np.full(len(X_tr_all), init_on_full, dtype=np.float64),
                feature_name=feat_names,
            )
            on_fobj_full = make_lgbm_focal_hn_objective(
                alpha=alpha,
                gamma=gamma,
                hn_weight=hn_weight,
                is_hard_negative=tr_meta["is_hard_negative"],
            )
            params_full_on = dict(base_params)
            params_full_on["objective"] = on_fobj_full
            params_full_on["metric"] = "None"
            model_on_full = lgb.train(
                params_full_on,
                d_full_on,
                num_boost_round=best_iter_on,
            )
            model_on_full.save_model(str(OUTPUT_DIR / f"lgbm_onset_fold{k}.txt"))
            val_prob_on = _sigmoid(model_on_full.predict(X_va) + init_on_full)
            val_prob = (1.0 - onset_blend_weight) * val_prob_ev + onset_blend_weight * val_prob_on
        else:
            best_iter_on = 0
            init_on_full = 0.0
            model_on_full = None
            val_prob = val_prob_ev

        if k == 0:
            fold0_event_model = model_ev_full
            fold0_onset_model = model_on_full
            fold0_init_ev = init_ev_full
            fold0_init_on = init_on_full

        fold_oof = pd.DataFrame(
            {
                "video_id": va_meta["video_id"].astype(str),
                "timestamp_sec": va_meta["timestamp_sec"].astype(np.float64),
                "fold": np.full(len(X_va), k, dtype=np.int64),
                "model": np.full(len(X_va), MODEL_NAME, dtype=object),
                "prob": val_prob.astype(np.float64),
                "prob_ema": val_prob.astype(np.float64),  # filled after nested-CV postprocess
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
                "best_iter_event": best_iter_ev,
                "best_iter_onset": best_iter_on,
                "elapsed_sec": round(elapsed, 2),
            }
        )
        print(
            f"[M1_LGBM] Fold {k}: train={len(X_tr_all)}, val={len(X_va)}, "
            f"iter_ev={best_iter_ev}, iter_on={best_iter_on}, time={elapsed:.1f}s"
        )

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    oof_df = oof_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(
        drop=True
    )

    # Leakage-free nested-CV post-processing tuning (fold k tuned ONLY on fold != k)
    pp_unconstrained = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=None)
    pp_fa_gate = tune_postprocess_nested_cv(oof_df, max_fa_per_10min=0.50)

    # Choose operating point: if FA-constrained meets/beats unconstrained or reduces FA cleanly,
    # record both and use the unconstrained F1-optimal (or FA<=0.50 if F1 is within 0.01) for OOF prob_ema.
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
    assert fold0_event_model is not None and sample_val_row is not None

    def _one_step_predict() -> float:
        p_ev = float(_sigmoid(fold0_event_model.predict(sample_val_row, num_threads=1) + fold0_init_ev)[0])
        if fold0_onset_model is not None and onset_blend_weight > 0.0:
            p_on = float(_sigmoid(fold0_onset_model.predict(sample_val_row, num_threads=1) + fold0_init_on)[0])
            return (1.0 - onset_blend_weight) * p_ev + onset_blend_weight * p_on
        return p_ev

    latency = benchmark_cpu_latency(_one_step_predict, n_warmup=30, n_runs=300)

    assert gain_imp_event is not None
    top_idx = np.argsort(-gain_imp_event)[:25]
    top_features = [
        {"feature": feat_names_ref[i], "gain": float(gain_imp_event[i])} for i in top_idx
    ]

    summary = {
        "model": MODEL_NAME,
        "oof_path": str(saved_path),
        "n_features": len(feat_names_ref),
        "hyperparams": {
            "alpha": alpha,
            "gamma": gamma,
            "hn_weight": hn_weight,
            "onset_blend_weight": onset_blend_weight,
            "max_future_steps": MAX_FUTURE_STEPS,
            "buffer_sec": 4.0,
        },
        "selected_operating_mode": selected_mode,
        "overall_metrics": selected_pp["overall_metrics"],
        "unconstrained_metrics": m_unc,
        "fa_constrained_metrics": m_con,
        "per_fold_params": {str(k): v for k, v in selected_pp["per_fold_params"].items()},
        "per_fold_val_metrics": {
            str(k): v for k, v in selected_pp["per_fold_val_metrics"].items()
        },
        "fold_train_info": fold_train_info,
        "cpu_latency_1step": latency,
        "top_25_features": top_features,
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
    }

    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== M1_LGBM Nested-CV OOF Summary ===")
    print(f"Selected mode: {selected_mode}")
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
    return summary


if __name__ == "__main__":
    train_and_evaluate_m1()
