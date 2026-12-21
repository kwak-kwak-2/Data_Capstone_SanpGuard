"""Option 1 Baseline: Causal Lagged-Window + LightGBM for Real-Time Jump Scare Detection.

Trains and evaluates two causal configurations via 5-fold StratifiedGroupKFold (grouped by video_id):
  1) Strict Causal (0.0s lookahead): uses only past/current frames [-3.0s, 0.0s]
  2) Lookahead Buffer (+0.5s): uses [-3.0s, +0.5s] simulating a 0.5s player lookahead buffer

Saves:
  - models/lgbm_causal_0s.txt
  - models/lgbm_lookahead_05s.txt
  - docs/modeling_report_lgbm.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    BASE_AUDIO_COLS,
    BASE_VIDEO_COLS,
    add_level1_interactions,
    add_pre_silence_contrast,
)


def build_features(df: pd.DataFrame, lookahead_05s: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """Build strictly causal (or +0.5s lookahead) engineered features per video."""
    work = df.sort_values(["video_id", "timestamp_sec"]).reset_index(drop=True).copy()
    g = work.groupby("video_id", sort=False)

    # 1. Non-linear & cross-modal synergy features (at current frame t)
    add_level1_interactions(work)

    # 2. Causal pre-silence contrast: [-3.0s, -0.5s] = shift(1).rolling(6)
    add_pre_silence_contrast(work, g, mean_suffix="_mean")

    # 3. Causal lags (-0.5s, -1.0s, -1.5s) for core dynamic signals
    lag_targets = [
        "rms_surge",
        "ewma_diff_rms",
        "hf_scream",
        "bass_punch",
        "visual_shock",
        "ewma_diff_flow",
        "abs_darkness_deriv",
        "av_shock_prod",
    ]
    for col in lag_targets:
        for k in (1, 2, 3):
            work[f"{col}_lag{k}"] = g[col].shift(k).fillna(0.0)

    # 4. Causal 1.0s rolling max [-1.0s, 0.0s]
    for col in ("rms_surge", "visual_shock", "abs_darkness_deriv", "av_shock_prod"):
        work[f"{col}_rmax3"] = g[col].transform(lambda s: s.rolling(3, min_periods=1).max())

    # 5. Optional +0.5s Lookahead Buffer (shift(-1) only)
    if lookahead_05s:
        lead_targets = [
            "rms_surge",
            "ewma_diff_rms",
            "hf_scream",
            "visual_shock",
            "ewma_diff_flow",
            "abs_darkness_deriv",
            "av_shock_prod",
        ]
        for col in lead_targets:
            work[f"{col}_lead1"] = g[col].shift(-1).fillna(0.0)

    exclude = {"video_id", "timestamp_sec", "is_jumpscare", "is_jumpscare_onset"}
    feat_cols = [c for c in work.columns if c not in exclude]
    return work, feat_cols


def postprocess_video_probs(
    timestamps: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    cooldown_sec: float = 4.0,
) -> List[float]:
    """Causal streaming trigger with cooldown suppression."""
    triggers: List[float] = []
    last_trigger = -1e9
    for ts, p in zip(timestamps, probs):
        if p >= threshold and (ts - last_trigger) >= cooldown_sec:
            triggers.append(float(ts))
            last_trigger = float(ts)
    return triggers


def evaluate_events(
    df: pd.DataFrame,
    oof_probs: np.ndarray,
    threshold: float,
    cooldown_sec: float = 4.0,
    match_tol_sec: float = 1.5,
) -> Dict[str, float]:
    """Evaluate event-level Precision, Recall, F1, and False Alarms / 10min on OOF predictions."""
    total_tp = 0
    total_fp = 0
    total_fn = 0
    zero_vid_fp = 0
    total_dur_sec = 0.0

    temp = df[["video_id", "timestamp_sec", "is_jumpscare_onset"]].copy()
    temp["prob"] = oof_probs

    for _, vdf in temp.groupby("video_id", sort=False):
        ts_arr = vdf["timestamp_sec"].to_numpy()
        p_arr = vdf["prob"].to_numpy()
        gt_onsets = vdf.loc[vdf["is_jumpscare_onset"] == 1, "timestamp_sec"].to_numpy().tolist()
        total_dur_sec += float(ts_arr[-1] + 0.5)

        preds = postprocess_video_probs(ts_arr, p_arr, threshold=threshold, cooldown_sec=cooldown_sec)

        matched_gt = set()
        tp_v = 0
        fp_v = 0
        for pt in preds:
            best_idx = None
            best_dist = 1e9
            for idx, gt_t in enumerate(gt_onsets):
                if idx in matched_gt:
                    continue
                d = abs(pt - gt_t)
                if d <= match_tol_sec and d < best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx is not None:
                matched_gt.add(best_idx)
                tp_v += 1
            else:
                fp_v += 1

        total_tp += tp_v
        total_fp += fp_v
        total_fn += len(gt_onsets) - len(matched_gt)
        if len(gt_onsets) == 0:
            zero_vid_fp += fp_v

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    fa_per_10m = total_fp / (total_dur_sec / 600.0)
    return {
        "threshold": threshold,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fa_per_10min": fa_per_10m,
        "zero_vid_fp": zero_vid_fp,
    }


def run_cv_experiment(
    df_raw: pd.DataFrame,
    lookahead_05s: bool,
    model_out_path: Path,
) -> Dict[str, object]:
    """Run 5-fold StratifiedGroupKFold LightGBM training, OOF evaluation, and final model save."""
    t0 = time.perf_counter()
    work, feat_cols = build_features(df_raw, lookahead_05s=lookahead_05s)
    feat_time = time.perf_counter() - t0

    X = work[feat_cols].to_numpy(dtype=np.float32)
    y = work["is_jumpscare"].to_numpy(dtype=np.int32)
    y_onset = work["is_jumpscare_onset"].to_numpy(dtype=np.int32)
    groups = work["video_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros(len(work), dtype=np.float64)
    feat_imp = np.zeros(len(feat_cols), dtype=np.float64)
    best_iters: List[int] = []

    params = {
        "objective": "binary",
        "metric": "average_precision",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "scale_pos_weight": 20.0,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": -1,
        "random_state": 42,
        "verbose": -1,
    }

    t_train_start = time.perf_counter()
    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X, y, groups), start=1):
        dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx], feature_name=feat_cols)
        dval = lgb.Dataset(X[va_idx], label=y[va_idx], feature_name=feat_cols, reference=dtrain)

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=1500,
            valid_sets=[dval],
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )
        oof_probs[va_idx] = model.predict(X[va_idx], num_iteration=model.best_iteration)
        feat_imp += model.feature_importance(importance_type="gain") / 5.0
        best_iters.append(model.best_iteration)
    cv_time = time.perf_counter() - t_train_start

    # Train final deployable model on full data using median best_iteration
    final_rounds = max(50, int(np.median(best_iters)))
    dfull = lgb.Dataset(X, label=y, feature_name=feat_cols)
    final_model = lgb.train(params, dfull, num_boost_round=final_rounds)
    model_out_path.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(model_out_path))

    # Measure CPU inference latency on 1,000 single-frame streaming calls & batch
    sample_1000 = X[:1000]
    t_inf0 = time.perf_counter()
    _ = final_model.predict(sample_1000)
    batch_ms_per_frame = (time.perf_counter() - t_inf0) * 1000.0 / 1000.0

    t_inf1 = time.perf_counter()
    for i in range(200):
        _ = final_model.predict(X[i : i + 1])
    single_ms_per_frame = (time.perf_counter() - t_inf1) * 1000.0 / 200.0

    # Frame-level metrics
    win_auroc = float(roc_auc_score(y, oof_probs))
    win_ap = float(average_precision_score(y, oof_probs))
    onset_auroc = float(roc_auc_score(y_onset, oof_probs))
    onset_ap = float(average_precision_score(y_onset, oof_probs))

    # Threshold sweep for event-level F1 (cooldown=4.0s, match_tol=1.5s)
    sweep_rows = []
    for th in np.linspace(0.15, 0.90, 16):
        sweep_rows.append(evaluate_events(work, oof_probs, threshold=round(float(th), 2)))
    sweep_df = pd.DataFrame(sweep_rows)
    best_row = sweep_df.sort_values("f1", ascending=False).iloc[0].to_dict()

    imp_df = (
        pd.DataFrame({"feature": feat_cols, "gain": feat_imp})
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "mode": "Lookahead +0.5s" if lookahead_05s else "Strict Causal (0.0s)",
        "n_features": len(feat_cols),
        "feat_time_sec": feat_time,
        "cv_time_sec": cv_time,
        "final_rounds": final_rounds,
        "win_auroc": win_auroc,
        "win_ap": win_ap,
        "onset_auroc": onset_auroc,
        "onset_ap": onset_ap,
        "best_event": best_row,
        "sweep": sweep_rows,
        "top_features": imp_df.head(15).to_dict(orient="records"),
        "batch_ms_per_frame": batch_ms_per_frame,
        "single_ms_per_frame": single_ms_per_frame,
    }


def write_report(res_a: Dict[str, object], res_b: Dict[str, object], out_path: Path) -> None:
    """Write a comprehensive Markdown modeling report."""
    ea = res_a["best_event"]
    eb = res_b["best_event"]
    lines = [
        "# SnapGuard V5 — 안 1 (Causal LightGBM) 학습·예측·후처리 결과 보고서",
        "",
        "## 1. 실험 개요",
        "- **데이터셋**: `data/train_dataset_250.csv` (`284,081 rows`, `250편`, `0.5s` 간격)",
        "- **검증 방식**: `StratifiedGroupKFold (5-Fold, group=video_id)` — 동일 영상 프레임 누수 완전 차단",
        "- **학습 타깃**: `is_jumpscare` (`±1.0s` 윈도우, `1,145` frames) 학습 후 이벤트 평가는 `is_jumpscare_onset` (`229`건) 기준 `±1.5s` 1:1 매칭",
        "- **후처리**: 스트리밍 임계치 트리거 + `4.0초` Cooldown(재발동 억제)",
        "",
        "## 2. 모드별 성능 비교 (5-Fold OOF 전체 코퍼스 39.46시간 기준)",
        "",
        "| 지표 | 안 1-A: Strict Causal (`0.0s`) | 안 1-B: Lookahead Buffer (`+0.5s`) |",
        "| :--- | :---: | :---: |",
        f"| **입력 피처 수** | {res_a['n_features']}개 | {res_b['n_features']}개 |",
        f"| **피처 엔지니어링 / 5-Fold 학습 시간** | {res_a['feat_time_sec']:.1f}s / {res_a['cv_time_sec']:.1f}s | {res_b['feat_time_sec']:.1f}s / {res_b['cv_time_sec']:.1f}s |",
        f"| **Frame-level Window (`±1.0s`) AUROC / PR-AUC** | {res_a['win_auroc']:.4f} / **{res_a['win_ap']:.4f}** | {res_b['win_auroc']:.4f} / **{res_b['win_ap']:.4f}** |",
        f"| **Frame-level Onset (`0.5s`) AUROC / PR-AUC** | {res_a['onset_auroc']:.4f} / {res_a['onset_ap']:.4f} | {res_b['onset_auroc']:.4f} / {res_b['onset_ap']:.4f} |",
        f"| **최적 임계값 (`threshold`)** | `{ea['threshold']:.2f}` | `{eb['threshold']:.2f}` |",
        f"| **Event F1 (`±1.5s`, Cooldown 4s)** | **{ea['f1']:.4f}** | **{eb['f1']:.4f}** |",
        f"| **Event Precision / Recall** | {ea['precision']*100:.1f}% / {ea['recall']*100:.1f}% | {eb['precision']*100:.1f}% / {eb['recall']*100:.1f}% |",
        f"| **TP / FP / FN (총 229건 기준)** | {int(ea['tp'])} / {int(ea['fp'])} / {int(ea['fn'])} | {int(eb['tp'])} / {int(eb['fp'])} / {int(eb['fn'])} |",
        f"| **10분당 오탐 (`FA / 10min`)** | {ea['fa_per_10min']:.2f}회 | {eb['fa_per_10min']:.2f}회 |",
        f"| **점프스케어 0건 영상(110편) 총 오탐 수** | {int(ea['zero_vid_fp'])}건 | {int(eb['zero_vid_fp'])}건 |",
        f"| **CPU 단건 추론 지연 (`ms/frame`)** | `{res_a['single_ms_per_frame']:.3f} ms` | `{res_b['single_ms_per_frame']:.3f} ms` |",
        "",
        "## 3. 임계값(`threshold`)별 정밀도-재현율 트레이드오프 (Lookahead +0.5s 기준)",
        "",
        "| Threshold | Precision | Recall | Event F1 | TP / FP / FN | FA / 10min |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in res_b["sweep"]:
        if r["tp"] + r["fp"] == 0:
            continue
        lines.append(
            f"| `{r['threshold']:.2f}` | {r['precision']*100:.1f}% | {r['recall']*100:.1f}% | **{r['f1']:.4f}** | {int(r['tp'])} / {int(r['fp'])} / {int(r['fn'])} | {r['fa_per_10min']:.2f} |"
        )

    lines.extend([
        "",
        "## 4. 상위 15개 중요 피처 (5-Fold 평균 Gain — Lookahead +0.5s 기준)",
        "",
        "| 순위 | 피처 | 평균 Gain |",
        "| :---: | :--- | :---: |",
    ])
    for idx, item in enumerate(res_b["top_features"], start=1):
        lines.append(f"| {idx} | `{item['feature']}` | {item['gain']:.1f} |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "train_dataset_250.csv")

    res_a = run_cv_experiment(df, lookahead_05s=False, model_out_path=root / "models" / "lgbm_causal_0s.txt")
    res_b = run_cv_experiment(df, lookahead_05s=True, model_out_path=root / "models" / "lgbm_lookahead_05s.txt")

    report_path = root / "docs" / "modeling_report_lgbm.md"
    write_report(res_a, res_b, report_path)

    print(json.dumps({"strict_causal": res_a["best_event"], "lookahead_05s": res_b["best_event"]}, indent=2))
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()
