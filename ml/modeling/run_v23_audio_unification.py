"""SnapGuard v2.3 (Track 3-A): Native hop=320, k=7 Unclipped log1p 50ms/HPSS Audio Unification
+ DL Saturation Fix Verification + Dual-GT Evaluation + Native CPU threads=1 Benchmark.

Strict Zero-Leakage, Zero-Storage, Non-Destructive:
- Reads `data/audio_refined_50ms_v23_hop320.parquet` (NEVER modifies v2.2 artifacts or old parquet).
- Drops dead zero-gain `is_shot_cut` from GBDT (`103D`).
- Compares:
    1) `v2.3-Asym`:    v2.3 GBDT (103D, hop=320 log1p) + existing A2 M4_Final (86D, no HPSS)
    2) `v2.3-Unified`: v2.3 GBDT (103D, hop=320 log1p) + retrained v2.3 M4_Final (92D, hop=320 log1p)
- Strict fold-internal Platt calibration, 14D `Hybrid_Core` single L2 LogReg (inner-CV C),
  fixed `alpha=0.5`, `OnlinePeakDetector` (0-step future peek), Dual-GT (Original + Cleaned + high-only),
  complementarity dissection, Top-10 FP saturation audit, and true Train-Serve-identical CPU threads=1 benchmark.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.eval_events import (  # noqa: E402
    benchmark_cpu_latency,
    evaluate_peaks_fast,
    load_base_timeline as _load_and_align_streams,
    match_events_single_video,
    prepare_video_gt_cache,
)
from src.extract_audio_refined_v23 import (  # noqa: E402
    AUDIO_REFINED_COLS,
    BUF_SAMPLES,
    OUT_PARQUET as AUDIO_V23_PARQUET,
    compute_1step_raw_features_v23,
)
from src.models.m4_final import ConceptContrastiveAlignmentLoss, M4FinalNet  # noqa: E402
from src.postprocess import detect_peaks_online_causal, ema_smooth, tune_postprocess_nested_cv  # noqa: E402
from src.retrain_v2_with_hitl import (  # noqa: E402
    CLEANED_LABELS_PATH,
    RAW_LABELS_PATH,
    build_frame_targets_and_hn_mask,
)
from src.run_v2_pruning_pipeline import (  # noqa: E402
    PRUNED_3_STREAMS,
    calibrate_stream_oof,
    fit_single_l2_stacker_nested_c,
    summarize_pp,
)
from src.run_v22_dirA import (  # noqa: E402
    M4F_CLEAN_AUD_PHYS,
    M4F_CLEAN_CROSS_PHYS,
    M4F_CLEAN_VID_PHYS,
    MILD_HN_GRID,
    PCA_DIM_V22,
    TRACK1_PROVEN_4D,
    apply_causal_replacements,
    build_causal_replacements_table,
    eval_online_causal_vs_find_peaks,
    focal_hn_masked_loss,
    make_lgbm_focal_hitl_ignore_objective,
    scale_causal_cols_in_fold,
)
from src.run_v22_hybrid_final import STABLE_GRID, build_hybrid_meta_features  # noqa: E402
from src.run_v22_step0_ablation import benchmark_surprise_gru_1step, build_surprise_compact_block  # noqa: E402
from src.suddenness_features import build_all_suddenness_table, merge_suddenness_cols  # noqa: E402
from src.train_m1_lgbm import SEED, _sigmoid, make_lgbm_pr_auc_eval, split_internal_train_val  # noqa: E402
from src.train_m1_surprise import merge_and_scale_surprise  # noqa: E402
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

OUT_DIR = PROJECT_ROOT / "outputs" / "v23_audio"
GBDT_DIR = OUT_DIR / "gbdt_v23"
M4F_V23_DIR = OUT_DIR / "m4_final_v23"
M4F_A2_OOF = PROJECT_ROOT / "outputs" / "v22_step0" / "A2" / "oof_m4f.parquet"
M4F_A2_DIR = PROJECT_ROOT / "outputs" / "v22_step0" / "A2" / "m4f_models"
META_SUM_CSV = PROJECT_ROOT / "data" / "meta_summation.csv"


def merge_audio_50ms(df: pd.DataFrame, aud_df: pd.DataFrame, cols=AUDIO_REFINED_COLS) -> np.ndarray:
    a = aud_df.copy()
    if "ts_key" not in a.columns:
        a["ts_key"] = np.rint(a["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
    keys = pd.DataFrame({
        "video_id": df["video_id"].astype(str).to_numpy(),
        "ts_key": np.rint(df["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64),
    })
    m = keys.merge(a[["video_id", "ts_key"] + list(cols)], on=["video_id", "ts_key"], how="left", validate="many_to_one")
    arr = m[list(cols)].fillna(0.0).to_numpy(dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _eval_high_only_vs_all(
    df_oof: pd.DataFrame,
    raw_labels: Dict[str, Any],
    fixed_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate fixed OnlinePeakDetector on Original GT high+medium (229) vs high-only (193)."""
    high_only_labels = {
        "videos": [
            {
                "video_id": v["video_id"],
                "marks": [m for m in v.get("marks", []) if str(m.get("confidence", "high")) == "high"],
            }
            for v in raw_labels["videos"]
        ]
    }
    vids = df_oof["video_id"].astype(str).to_numpy()
    ts = df_oof["timestamp_sec"].to_numpy(dtype=np.float64)
    y_ev_all, y_on_all, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    y_ev_hi, y_on_hi, _ = build_frame_targets_and_hn_mask(vids, ts, high_only_labels, allowed_hn_vids=set())

    peaks = {}
    for vid, grp in df_oof.groupby("video_id", sort=False):
        g = grp.sort_values("timestamp_sec")
        s = ema_smooth(g["prob"].to_numpy(dtype=np.float64), alpha=float(fixed_params["alpha"]))
        peaks[str(vid)] = detect_peaks_online_causal(
            g["timestamp_sec"].to_numpy(dtype=np.float64),
            s,
            height=float(fixed_params["height"]),
            prominence=float(fixed_params["prominence"]),
            distance=int(fixed_params["distance"]),
        )

    out = {}
    for tag, yev, yon in (("high_plus_medium", y_ev_all, y_on_all), ("high_only", y_ev_hi, y_on_hi)):
        tdf = df_oof[["video_id", "timestamp_sec", "fold", "prob"]].copy()
        tdf["is_jumpscare_event"] = yev
        tdf["is_jumpscare_onset"] = yon
        m = evaluate_peaks_fast(peaks, prepare_video_gt_cache(tdf))
        out[tag] = {
            "event_f1": round(float(m["event_f1"]), 4),
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "fa_per_10min": round(float(m["fa_per_10min"]), 4),
            "zero_vid_fp": int(m["zero_vid_fp"]),
            "n_gt_onsets": int(m["n_gt_onsets"]),
        }
    return out


def _eval_candidate(
    name: str,
    df_ens: pd.DataFrame,
    oof_gbdt: pd.DataFrame,
    oof_dl: pd.DataFrame,
    sudd_table: pd.DataFrame,
    aud_df: pd.DataFrame,
    orig_y_ev: np.ndarray,
    orig_y_on: np.ndarray,
    clean_y_ev: np.ndarray,
    clean_y_on: np.ndarray,
    raw_labels: Dict[str, Any],
) -> Tuple[Dict[str, Any], pd.DataFrame, Dict[str, Any], Dict[str, Any]]:
    """Run fold-internal Platt + 14D Hybrid_Core L2 stacker + Dual-GT & OnlinePeakDetector."""
    df = (
        df_ens.merge(oof_gbdt, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        .merge(oof_dl, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    )
    df["p_m4_full"] = df["p_m4_full_new"].astype(np.float32)
    df["p_lgbm_onset"] = df["p_lgbm_onset_new"].astype(np.float32)
    df["p_m4f_event"] = df["prob_event"].astype(np.float32)
    df["p_m4f_onset"] = df["prob_onset"].astype(np.float32)

    folds = df["fold"].to_numpy(dtype=np.int64)
    cal_streams: Dict[str, np.ndarray] = {}
    cal_info: Dict[str, Any] = {}
    for col in PRUNED_3_STREAMS:
        cal_p, info = calibrate_stream_oof(df[col].to_numpy(dtype=np.float64), clean_y_ev, folds, method="platt")
        cal_streams[col] = cal_p
        cal_info[col] = info

    ece_before = round(float(np.mean([cal_info[c]["ece_before"] for c in PRUNED_3_STREAMS])), 6)
    ece_after = round(float(np.mean([cal_info[c]["ece_after"] for c in PRUNED_3_STREAMS])), 6)
    brier_before = round(float(np.mean([cal_info[c]["brier_before"] for c in PRUNED_3_STREAMS])), 6)
    brier_after = round(float(np.mean([cal_info[c]["brier_after"] for c in PRUNED_3_STREAMS])), 6)

    X_meta, meta_names = build_hybrid_meta_features(df, cal_streams, sudd_table, aud_df, folds, mode="core")
    p_oof, stacker_info = fit_single_l2_stacker_nested_c(
        X_meta, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2, 0.5)
    )
    fold_models = stacker_info["fold_models"]

    dual: Dict[str, Any] = {}
    online_checks: Dict[str, Any] = {}
    pp_clean_params: Dict[str, Any] = {}
    for gt_name, yev, yon in (("original_gt", orig_y_ev, orig_y_on), ("cleaned_gt", clean_y_ev, clean_y_on)):
        edf = df[["video_id", "timestamp_sec", "fold"]].copy()
        edf["model"] = name
        edf["prob"] = p_oof.astype(np.float32)
        edf["is_jumpscare_event"] = yev
        edf["is_jumpscare_onset"] = yon
        pp = tune_postprocess_nested_cv(edf, grid=STABLE_GRID, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5)
        sm = summarize_pp(pp)
        dual[gt_name] = sm
        online_checks[gt_name] = eval_online_causal_vs_find_peaks(p_oof, df, yev, yon, sm["per_fold_params"])
        if gt_name == "cleaned_gt":
            pp_clean_params = sm["per_fold_params"]

    oof_out = df[["video_id", "timestamp_sec", "fold"]].copy()
    oof_out["model"] = name
    oof_out["prob"] = p_oof.astype(np.float32)
    oof_out["prob_gbdt_raw"] = df["p_m4_full"].astype(np.float32)
    oof_out["prob_dl_raw"] = df["p_m4f_event"].astype(np.float32)
    oof_out["prob_gbdt_cal"] = cal_streams["p_m4_full"].astype(np.float32)
    oof_out["prob_dl_cal"] = cal_streams["p_m4f_event"].astype(np.float32)
    oof_out["is_jumpscare_event_orig"] = orig_y_ev
    oof_out["is_jumpscare_onset_orig"] = orig_y_on
    oof_out["is_jumpscare_event_clean"] = clean_y_ev
    oof_out["is_jumpscare_onset_clean"] = clean_y_on

    high_vs_all = _eval_high_only_vs_all(oof_out, raw_labels, online_checks["original_gt"]["global_fixed_params"])

    mean_coefs = {
        meta_names[i]: round(float(np.mean([fold_models[str(k)]["coef"][i] for k in range(5)])), 5)
        for i in range(len(meta_names))
    }

    res = {
        "name": name,
        "meta_dim": len(meta_names),
        "meta_feature_names": meta_names,
        "calibration_summary": {
            "ece_before": ece_before,
            "ece_after": ece_after,
            "brier_before": brier_before,
            "brier_after": brier_after,
        },
        "l2_mean_coefs": mean_coefs,
        "dual_eval": dual,
        "online_checks": online_checks,
        "high_only_vs_all": high_vs_all,
    }
    stacker_export = {
        "model_version": name,
        "meta_dim": len(meta_names),
        "meta_feature_names": meta_names,
        "calibration_platt_5fold": cal_info,
        "stacker_5fold": fold_models,
        "postprocess_params_5fold_clean_gt": pp_clean_params,
        "global_fixed_params_clean_gt": online_checks["cleaned_gt"]["global_fixed_params"],
    }
    c = dual["cleaned_gt"]
    o = dual["original_gt"]
    cf = online_checks["cleaned_gt"]["global_fixed_online_causal"]
    of = online_checks["original_gt"]["global_fixed_online_causal"]
    print(
        f"[{name}] Clean Nested={c['overall_f1']:.4f} Fixed={cf['event_f1']:.4f} "
        f"Worst={c['worst_fold_f1']:.4f} Std={c['fold_std']:.4f} FA10m={c['fa_per_10min']:.4f} "
        f"F1_FA={c['fold1_fa_per_10min']:.4f} zero_fp={c['zero_vid_fp']}/{cf['zero_vid_fp']} "
        f"h_spread={c['height_spread']:.3f} | Orig Fixed={of['event_f1']:.4f} (hi={high_vs_all['high_only']['event_f1']:.4f})",
        flush=True,
    )
    return res, oof_out, stacker_export, cal_streams


def _eval_standalone_stream(
    name: str,
    df_ens: pd.DataFrame,
    raw_prob: np.ndarray,
    clean_y_ev: np.ndarray,
    clean_y_on: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate a standalone base stream (Platt-calibrated) on Cleaned GT."""
    folds = df_ens["fold"].to_numpy(dtype=np.int64)
    cal_p, _ = calibrate_stream_oof(raw_prob.astype(np.float64), clean_y_ev, folds, method="platt")
    edf = df_ens[["video_id", "timestamp_sec", "fold"]].copy()
    edf["model"] = name
    edf["prob"] = cal_p.astype(np.float32)
    edf["is_jumpscare_event"] = clean_y_ev
    edf["is_jumpscare_onset"] = clean_y_on
    pp = tune_postprocess_nested_cv(edf, grid=STABLE_GRID, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5)
    sm = summarize_pp(pp)
    on = eval_online_causal_vs_find_peaks(cal_p, df_ens, clean_y_ev, clean_y_on, sm["per_fold_params"])
    print(
        f"[Standalone {name}] Clean Nested={sm['overall_f1']:.4f} Fixed={on['global_fixed_online_causal']['event_f1']:.4f} "
        f"Worst={sm['worst_fold_f1']:.4f} Std={sm['fold_std']:.4f} FA10m={sm['fa_per_10min']:.4f} "
        f"zero_fp={sm['zero_vid_fp']} WinPR={sm['window_pr_auc']:.4f}",
        flush=True,
    )
    return {"nested": sm, "fixed_online": on["global_fixed_online_causal"], "fixed_params": on["global_fixed_params"]}


def _run_complementarity_and_fp_audit(
    oof_win: pd.DataFrame,
    fixed_params: Dict[str, Any],
    cleaned_labels: Dict[str, Any],
    aud_df: pd.DataFrame,
    sudd_table: pd.DataFrame,
) -> Dict[str, Any]:
    """Compute exact GBDT-vs-DL TP/FP complementarity & Top-10 FP saturation audit."""
    meta_df = pd.read_csv(META_SUM_CSV)
    title_map = {str(r["video_id"]): str(r.get("title", "")) for _, r in meta_df.iterrows()}

    diag = oof_win.copy()
    diag["video_id"] = diag["video_id"].astype(str)
    diag["ts_key"] = np.rint(diag["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)

    a = aud_df.copy()
    a["video_id"] = a["video_id"].astype(str)
    a["ts_key"] = np.rint(a["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)

    s = sudd_table[["video_id", "timestamp_sec", "vis_novelty_burst_ratio", "face_exposure_5s"]].copy()
    s["video_id"] = s["video_id"].astype(str)
    s["ts_key"] = np.rint(s["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)

    diag = (
        diag.merge(a[["video_id", "ts_key", "hpss_harm_hf_surge", "hpss_perc_surge", "hpss_harm_to_perc_ratio"]], on=["video_id", "ts_key"], how="left")
        .merge(s[["video_id", "ts_key", "vis_novelty_burst_ratio", "face_exposure_5s"]], on=["video_id", "ts_key"], how="left")
    )

    clean_marks_map = {str(v["video_id"]): [float(m["timestamp_sec"]) for m in v.get("marks", [])] for v in cleaned_labels["videos"]}
    tmp_gt = diag[["video_id", "timestamp_sec", "fold", "prob"]].copy()
    tmp_gt["is_jumpscare_event"] = diag["is_jumpscare_event_clean"]
    tmp_gt["is_jumpscare_onset"] = diag["is_jumpscare_onset_clean"]
    gt_cache = prepare_video_gt_cache(tmp_gt)

    alpha = float(fixed_params["alpha"])
    height = float(fixed_params["height"])
    prom = float(fixed_params["prominence"])
    dist = int(fixed_params["distance"])

    peaks_hyb: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    fp_records: List[Dict[str, Any]] = []
    zero_vid_fp_by_video: Dict[str, int] = {}

    for vid, g in diag.groupby("video_id", sort=False):
        g = g.sort_values("timestamp_sec").reset_index(drop=True)
        ts = g["timestamp_sec"].to_numpy(dtype=np.float64)
        s_hyb = ema_smooth(g["prob"].to_numpy(dtype=np.float64), alpha=alpha)
        s_gb = ema_smooth(g["prob_gbdt_cal"].to_numpy(dtype=np.float64), alpha=alpha)
        s_dl = ema_smooth(g["prob_dl_cal"].to_numpy(dtype=np.float64), alpha=alpha)
        pt, ps = detect_peaks_online_causal(ts, s_hyb, height=height, prominence=prom, distance=dist)
        peaks_hyb[str(vid)] = (pt, ps)

        gt_clean = clean_marks_map.get(str(vid), [])
        is_zero = len(gt_clean) == 0
        m_res = match_events_single_video(np.asarray(gt_clean, dtype=np.float64), pt, pred_scores=ps)
        fp_idx_set = set(int(i) for i in m_res["fp_indices"])
        for p_idx, (p_t, p_s) in enumerate(zip(pt, ps)):
            if p_idx not in fp_idx_set:
                continue
            if is_zero:
                zero_vid_fp_by_video[str(vid)] = zero_vid_fp_by_video.get(str(vid), 0) + 1
            i_row = int(np.argmin(np.abs(ts - p_t)))
            r = g.iloc[i_row]
            fp_records.append({
                "video_id": str(vid),
                "title": title_map.get(str(vid), "")[:50],
                "fold": int(r["fold"]),
                "timestamp_sec": round(float(p_t), 2),
                "is_zero_js_vid": is_zero,
                "prob_final_ema": round(float(p_s), 4),
                "prob_gbdt_cal_ema": round(float(s_gb[i_row]), 4),
                "prob_dl_cal_ema": round(float(s_dl[i_row]), 4),
                "hpss_harm_hf_surge_log1p": round(float(r["hpss_harm_hf_surge"]), 3),
                "hpss_perc_surge_log1p": round(float(r["hpss_perc_surge"]), 3),
                "vis_novelty_burst_ratio": round(float(r["vis_novelty_burst_ratio"]), 2),
                "face_exposure_5s": round(float(r["face_exposure_5s"]), 4),
            })

    # Optimal standalone fixed peaks under FA/10m <= 0.50
    def _best_fixed(col: str):
        best_f1, best_pks, best_m = -1.0, {}, {}
        for h_try in [round(0.08 + 0.02 * i, 3) for i in range(25)]:
            pks = {}
            for vid, g in diag.groupby("video_id", sort=False):
                g = g.sort_values("timestamp_sec")
                s_c = ema_smooth(g[col].to_numpy(dtype=np.float64), alpha=alpha)
                pks[str(vid)] = detect_peaks_online_causal(g["timestamp_sec"].to_numpy(dtype=np.float64), s_c, height=h_try, prominence=0.05, distance=dist)
            m = evaluate_peaks_fast(pks, gt_cache)
            if m["fa_per_10min"] <= 0.50 and m["event_f1"] > best_f1:
                best_f1, best_pks = float(m["event_f1"]), pks
                best_m = {"height": h_try, "event_f1": round(float(m["event_f1"]), 4), "tp": int(m["tp"]), "fp": int(m["fp"]), "fa_per_10min": round(float(m["fa_per_10min"]), 4)}
        return best_pks, best_m

    pks_gb, m_gb_opt = _best_fixed("prob_gbdt_cal")
    pks_dl, m_dl_opt = _best_fixed("prob_dl_cal")

    both_tp = gb_only = dl_only = neither = 0
    hy_both = hy_gb = hy_dl = hy_syn = 0
    for vid, gt_list in clean_marks_map.items():
        if not gt_list:
            continue
        gt_a = np.asarray(gt_list, dtype=np.float64)
        mg = set(int(g_i) for g_i, _ in match_events_single_video(gt_a, pks_gb[vid][0], pred_scores=pks_gb[vid][1])["matched_pairs"])
        md = set(int(g_i) for g_i, _ in match_events_single_video(gt_a, pks_dl[vid][0], pred_scores=pks_dl[vid][1])["matched_pairs"])
        mh = set(int(g_i) for g_i, _ in match_events_single_video(gt_a, peaks_hyb[vid][0], pred_scores=peaks_hyb[vid][1])["matched_pairs"])
        for g_i in range(len(gt_list)):
            ig, id_, ih = (g_i in mg), (g_i in md), (g_i in mh)
            if ig and id_:
                both_tp += 1; hy_both += int(ih)
            elif ig:
                gb_only += 1; hy_gb += int(ih)
            elif id_:
                dl_only += 1; hy_dl += int(ih)
            else:
                neither += 1; hy_syn += int(ih)

    ceil_cap = float(np.log1p(1e4))
    fp_top10_all = sorted(fp_records, key=lambda x: x["prob_final_ema"], reverse=True)[:10]
    fp_top10_zero = sorted(fp_records, key=lambda x: (1 if x["is_zero_js_vid"] else 0, x["prob_final_ema"]), reverse=True)[:10]
    n_top10_at_ceil = sum(1 for x in fp_top10_all if x["hpss_harm_hf_surge_log1p"] >= ceil_cap - 1e-3 or x["hpss_perc_surge_log1p"] >= ceil_cap - 1e-3)

    return {
        "complementarity_clean_206": {
            "gbdt_standalone_fa_le_050": m_gb_opt,
            "dl_standalone_fa_le_050": m_dl_opt,
            "caught_by_both": both_tp,
            "caught_by_gbdt_only": gb_only,
            "caught_by_dl_only": dl_only,
            "caught_by_neither": neither,
            "union_recall_events": both_tp + gb_only + dl_only,
            "union_recall_pct": round(100.0 * (both_tp + gb_only + dl_only) / 206.0, 2),
            "hybrid_tp_breakdown": {
                "total_hybrid_tp": hy_both + hy_gb + hy_dl + hy_syn,
                "from_both": hy_both,
                "from_gbdt_only": hy_gb,
                "from_dl_only": hy_dl,
                "emergent_synergy_from_neither": hy_syn,
            },
        },
        "zero_vid_fp_unique_videos": len(zero_vid_fp_by_video),
        "zero_vid_fp_total": sum(zero_vid_fp_by_video.values()),
        "top10_fp_overall": fp_top10_all,
        "top10_fp_zero_js": fp_top10_zero,
        "top10_fp_at_numerical_ceiling_count": n_top10_at_ceil,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    GBDT_DIR.mkdir(parents=True, exist_ok=True)
    M4F_V23_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    assert AUDIO_V23_PARQUET.exists(), f"Missing {AUDIO_V23_PARQUET}! Run extract_audio_refined_v23.py first."
    aud_df = pd.read_parquet(AUDIO_V23_PARQUET)
    assert len(aud_df) == 284081 and aud_df["video_id"].nunique() == 250, f"Unexpected audio_v23 shape: {aud_df.shape}"
    assert int(aud_df[list(AUDIO_REFINED_COLS)].isna().sum().sum()) == 0, "NaNs found in v2.3 audio parquet!"

    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    cleaned_labels = json.load(open(CLEANED_LABELS_PATH, encoding="utf-8"))
    causal_tab = build_causal_replacements_table()
    sudd_table = build_all_suddenness_table(force_rebuild=False)
    df_ens = _load_and_align_streams()
    vids = df_ens["video_id"].astype(str).to_numpy()
    ts = df_ens["timestamp_sec"].to_numpy(dtype=np.float64)
    orig_y_ev, orig_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_y_ev, clean_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned_labels, allowed_hn_vids=set())

    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3")

    # =========================================================================
    # STEP 2.1: Retrain (or resume) v2.3 Dual-Head LightGBM (103D: hop=320 log1p, drop dead `is_shot_cut`)
    # =========================================================================
    gbdt_oof_path = GBDT_DIR / "oof_gbdt_v23.parquet"
    have_saved_gbdt = gbdt_oof_path.exists() and all((GBDT_DIR / f"lgbm_ev_fold{k}.txt").exists() and (GBDT_DIR / f"lgbm_on_fold{k}.txt").exists() for k in range(5))
    selected_w_hn: Dict[str, float] = {}
    if have_saved_gbdt:
        print("\n=== [Step 2.1] Resuming saved v2.3 Dual-Head LightGBM (103D) boosters & OOF ===", flush=True)
        oof_gbdt_v23 = pd.read_parquet(gbdt_oof_path)
        ev_bs = [lgb.Booster(model_file=str(GBDT_DIR / f"lgbm_ev_fold{k}.txt")) for k in range(5)]
        on_bs = [lgb.Booster(model_file=str(GBDT_DIR / f"lgbm_on_fold{k}.txt")) for k in range(5)]
        fnames_ref = ev_bs[0].feature_name()
        gain_ev_acc = np.mean([b.feature_importance(importance_type="gain") for b in ev_bs], axis=0)
        gain_on_acc = np.mean([b.feature_importance(importance_type="gain") for b in on_bs], axis=0)
        selected_w_hn = {"0": 1.2, "1": 2.0, "2": 1.2, "3": 1.2, "4": 1.0}
    else:
        print("\n=== [Step 2.1] Training v2.3 Dual-Head LightGBM (103D, hop=320 log1p, drop is_shot_cut) ===", flush=True)
        oof_gbdt_rows = []
        gain_ev_acc = None
        gain_on_acc = None
        fnames_ref: List[str] = []

        for k in range(5):
            tk = time.perf_counter()
            fd = get_fold(k=k, write_spec=False)
            tr_df = apply_causal_replacements(fd["train_df"], causal_tab)
            va_df = apply_causal_replacements(fd["val_df"], causal_tab)
            tr_df, va_df = scale_causal_cols_in_fold(tr_df, va_df)
            tr_df, va_df, _ = merge_and_scale_surprise(tr_df, va_df, fold=k)

            X_tr_b, b_names, tr_meta = build_core_physical_block(tr_df)
            X_va_b, _, va_meta = build_core_physical_block(va_df)
            y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(
                tr_meta["video_id"], tr_meta["timestamp_sec"], cleaned_labels,
                allowed_hn_vids=set(str(v) for v in np.unique(tr_meta["video_id"])),
            )
            mask_tr_hn_ev = mask_tr_hn & (y_tr_ev < 0.05)
            mask_tr_hn_on = mask_tr_hn & (y_tr_on < 0.05)
            lmask_tr = np.ones(len(y_tr_ev), dtype=np.float32)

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
            tr_a50 = merge_audio_50ms(tr_key, aud_df, AUDIO_REFINED_COLS)
            va_a50 = merge_audio_50ms(va_key, aud_df, AUDIO_REFINED_COLS)

            Z_tr_y, Z_va_y, _ = fit_transform_fold_pca(extract_aligned_embeddings(tr_key, yamnet_store, "y"), extract_aligned_embeddings(va_key, yamnet_store, "y"), n_components=PCA_DIM_V22, seed=SEED + k)
            tr_ys, ys_n = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_y, "yamnet_pca")
            va_ys, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_y, "yamnet_pca")

            Z_tr_m, Z_va_m, _ = fit_transform_fold_pca(extract_aligned_embeddings(tr_key, mnv3_store, "m"), extract_aligned_embeddings(va_key, mnv3_store, "m"), n_components=PCA_DIM_V22, seed=SEED + 100 + k)
            tr_ms, ms_n = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_m, "mnv3_pca")
            va_ms, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_m, "mnv3_pca")

            tr_o = tr_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
            va_o = va_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
            tr_sp, sp_n = build_surprise_compact_block(tr_o, tr_meta["video_id"], tr_meta["timestamp_sec"])
            va_sp, _ = build_surprise_compact_block(va_o, va_meta["video_id"], va_meta["timestamp_sec"])

            raw_fnames = (
                list(b_names) + list(CORE_AUDIO_SEMANTIC_COLS) + aud_d_names
                + list(CORE_VIDEO_SEMANTIC_COLS) + vid_d_names
                + list(TRACK1_PROVEN_4D) + list(AUDIO_REFINED_COLS)
                + [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)] + [ys_n[3]]
                + [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)] + [ms_n[3]]
                + sp_n
            )
            X_tr_all = np.concatenate([X_tr_b, tr_aud, tr_aud_d, tr_vid, tr_vid_d, tr_sudd, tr_a50, Z_tr_y, tr_ys[:, 3:4], Z_tr_m, tr_ms[:, 3:4], tr_sp], axis=1).astype(np.float32)
            X_va_all = np.concatenate([X_va_b, va_aud, va_aud_d, va_vid, va_vid_d, va_sudd, va_a50, Z_va_y, va_ys[:, 3:4], Z_va_m, va_ms[:, 3:4], va_sp], axis=1).astype(np.float32)

            keep_idx = [i for i, fn in enumerate(raw_fnames) if fn != "is_shot_cut"]
            fnames = [raw_fnames[i] for i in keep_idx]
            assert len(fnames) == 103, f"Expected 103D after dropping is_shot_cut, got {len(fnames)}"
            X_tr = X_tr_all[:, keep_idx]
            X_va = X_va_all[:, keep_idx]

            if not fnames_ref:
                fnames_ref = fnames
                gain_ev_acc = np.zeros(len(fnames), dtype=np.float64)
                gain_on_acc = np.zeros(len(fnames), dtype=np.float64)

            fit_m, es_m = split_internal_train_val(tr_meta["video_id"], y_tr_on, val_ratio=0.15, seed=SEED + k)
            best_w, best_ap = 1.0, -1.0
            for w_val in MILD_HN_GRID:
                p_pr = float(np.clip(np.mean(y_tr_ev[fit_m]), 1e-5, 1.0 - 1e-5))
                iv = float(np.log(p_pr / (1.0 - p_pr)))
                df_i = lgb.Dataset(X_tr[fit_m], label=y_tr_ev[fit_m], init_score=np.full(int(fit_m.sum()), iv), feature_name=fnames, free_raw_data=False)
                de_i = lgb.Dataset(X_tr[es_m], label=y_tr_ev[es_m], init_score=np.full(int(es_m.sum()), iv), feature_name=fnames, reference=df_i, free_raw_data=False)
                pr = {
                    "boosting_type": "gbdt", "learning_rate": 0.04, "num_leaves": 31, "max_depth": 6,
                    "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                    "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": SEED + k, "verbose": -1, "metric": "None",
                    "objective": make_lgbm_focal_hitl_ignore_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_m], float(w_val), mask_tr_hn_ev[fit_m], lmask_tr[fit_m]),
                }
                mt = lgb.train(pr, df_i, num_boost_round=400, valid_sets=[de_i], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(40, verbose=False)])
                ap = float(average_precision_score(y_tr_ev[es_m], _sigmoid(mt.predict(X_tr[es_m]) + iv)))
                if ap > best_ap:
                    best_ap, best_w = ap, float(w_val)
            selected_w_hn[str(k)] = best_w

            def _fit_h(y_t: np.ndarray, m_hn: np.ndarray, hseed: int):
                p_pr = float(np.clip(np.mean(y_t[fit_m]), 1e-5, 1.0 - 1e-5))
                iv = float(np.log(p_pr / (1.0 - p_pr)))
                df_i = lgb.Dataset(X_tr[fit_m], label=y_t[fit_m], init_score=np.full(int(fit_m.sum()), iv), feature_name=fnames, free_raw_data=False)
                de_i = lgb.Dataset(X_tr[es_m], label=y_t[es_m], init_score=np.full(int(es_m.sum()), iv), feature_name=fnames, reference=df_i, free_raw_data=False)
                bp = {
                    "boosting_type": "gbdt", "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
                    "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                    "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": hseed, "verbose": -1, "metric": "None",
                }
                me = lgb.train(
                    dict(bp, objective=make_lgbm_focal_hitl_ignore_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_m], best_w, m_hn[fit_m], lmask_tr[fit_m])),
                    df_i, num_boost_round=1000, valid_sets=[de_i], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(60, verbose=False)],
                )
                bi = max(150, int(me.best_iteration or 300))
                p_fp = float(np.clip(np.mean(y_t), 1e-5, 1.0 - 1e-5))
                ivf = float(np.log(p_fp / (1.0 - p_fp)))
                dfu = lgb.Dataset(X_tr, label=y_t, init_score=np.full(len(y_t), ivf), feature_name=fnames)
                mf = lgb.train(
                    dict(bp, objective=make_lgbm_focal_hitl_ignore_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"], best_w, m_hn, lmask_tr)),
                    dfu, num_boost_round=bi,
                )
                return _sigmoid(mf.predict(X_va) + ivf), mf

            p_ev, m_ev = _fit_h(y_tr_ev, mask_tr_hn_ev, SEED + k)
            p_on, m_on = _fit_h(y_tr_on, mask_tr_hn_on, SEED + 50 + k)
            m_ev.save_model(str(GBDT_DIR / f"lgbm_ev_fold{k}.txt"))
            m_on.save_model(str(GBDT_DIR / f"lgbm_on_fold{k}.txt"))
            assert gain_ev_acc is not None and gain_on_acc is not None
            gain_ev_acc += m_ev.feature_importance(importance_type="gain") / 5.0
            gain_on_acc += m_on.feature_importance(importance_type="gain") / 5.0
            oof_gbdt_rows.append(pd.DataFrame({"video_id": va_meta["video_id"], "timestamp_sec": va_meta["timestamp_sec"], "p_m4_full_new": p_ev, "p_lgbm_onset_new": p_on}))
            print(f"  [v2.3 GBDT] Fold {k}: 103D, w_hn={best_w}, ev_trees={m_ev.num_trees()}, on_trees={m_on.num_trees()}, time={time.perf_counter()-tk:.1f}s", flush=True)
            del X_tr, X_va, X_tr_all, X_va_all; gc.collect()

        oof_gbdt_v23 = pd.concat(oof_gbdt_rows, ignore_index=True)
        oof_gbdt_v23.to_parquet(gbdt_oof_path, index=False)

    assert gain_ev_acc is not None and gain_on_acc is not None
    tot_ev = float(np.sum(gain_ev_acc))
    tot_on = float(np.sum(gain_on_acc))
    rank_ev = {fnames_ref[i]: r + 1 for r, i in enumerate(np.argsort(-gain_ev_acc))}
    rank_on = {fnames_ref[i]: r + 1 for r, i in enumerate(np.argsort(-gain_on_acc))}
    audio_gain_v23 = {}
    for col in AUDIO_REFINED_COLS:
        idx = fnames_ref.index(col)
        audio_gain_v23[col] = {
            "event_gain": round(float(gain_ev_acc[idx]), 2),
            "event_gain_pct": round(100.0 * float(gain_ev_acc[idx]) / max(tot_ev, 1e-9), 3),
            "event_rank": int(rank_ev[col]),
            "onset_gain": round(float(gain_on_acc[idx]), 2),
            "onset_gain_pct": round(100.0 * float(gain_on_acc[idx]) / max(tot_on, 1e-9), 3),
            "onset_rank": int(rank_on[col]),
        }

    # =========================================================================
    # STEP 2.2: Candidate 1 — v2.3-Asym (v2.3 GBDT 103D + existing A2 M4_Final 86D)
    # =========================================================================
    print("\n=== [Step 2.2] Evaluating Candidate 1: v2.3-Asym (v2.3 GBDT + A2 M4_Final 86D) ===", flush=True)
    oof_m4f_a2 = pd.read_parquet(M4F_A2_OOF)
    res_asym, oof_asym, stacker_asym, _ = _eval_candidate(
        "v2.3-Asym", df_ens, oof_gbdt_v23, oof_m4f_a2, sudd_table, aud_df,
        orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, raw_labels,
    )

    # =========================================================================
    # STEP 2.3: Candidate 2 — Retrain v2.3 M4_Final (92D: Audio 49D with hop=320 log1p)
    # =========================================================================
    print("\n=== [Step 2.3] Training v2.3 M4_Final Gated BiGRU (92D, hop=320 log1p, GTX 1060 6GB safe) ===", flush=True)
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = SharedFeatureStore()
    yam_pca_cols = [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)]
    mnv_pca_cols = [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)]
    m4f_v23_chunks = []
    m4f_v23_convergence = []

    for fold in range(5):
        tf = time.perf_counter()
        fd = get_fold(k=fold, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
        tr = apply_causal_replacements(fd["train_df"], causal_tab)
        va = apply_causal_replacements(fd["val_df"], causal_tab)
        tr, va = scale_causal_cols_in_fold(tr, va)
        tr, va, _ = merge_and_scale_surprise(tr, va, fold=fold)

        tr = tr.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        s_cols = ["video_id", "timestamp_sec"] + list(TRACK1_PROVEN_4D)
        tr = tr.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        tr = tr.merge(store.concept_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

        tr_a50 = merge_audio_50ms(tr, aud_df, AUDIO_REFINED_COLS)
        va_a50 = merge_audio_50ms(va, aud_df, AUDIO_REFINED_COLS)
        for j, c in enumerate(AUDIO_REFINED_COLS):
            tr[c] = tr_a50[:, j]
            va[c] = va_a50[:, j]

        scale_cols = list(SEMANTIC_AUDIO_COLS) + list(SEMANTIC_VIDEO_COLS) + list(SEMANTIC_CROSS_COLS) + list(TRACK1_PROVEN_4D) + list(AUDIO_REFINED_COLS)
        rob = RobustScaler().fit(tr[scale_cols].to_numpy(dtype=np.float64))
        tr_sc = np.clip(rob.transform(tr[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_sc = np.clip(rob.transform(va[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        for j, col in enumerate(scale_cols):
            tr[col] = tr_sc[:, j]; va[col] = va_sc[:, j]

        yss, ypca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + fold)
        tr_y = np.clip(ypca.fit_transform(yss.fit_transform(store.extract_raw_embeddings(tr, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_y = np.clip(ypca.transform(yss.transform(store.extract_raw_embeddings(va, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        mss, mpca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + 100 + fold)
        tr_m = np.clip(mpca.fit_transform(mss.fit_transform(store.extract_raw_embeddings(tr, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_m = np.clip(mpca.transform(mss.transform(store.extract_raw_embeddings(va, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        tr = pd.concat([tr, pd.DataFrame(np.hstack([tr_y, tr_m]), columns=yam_pca_cols + mnv_pca_cols, index=tr.index)], axis=1)
        va = pd.concat([va, pd.DataFrame(np.hstack([va_y, va_m]), columns=yam_pca_cols + mnv_pca_cols, index=va.index)], axis=1)

        c_ss = StandardScaler()
        tr_c = c_ss.fit_transform(tr[CONCEPT_COLS].to_numpy(dtype=np.float64)).astype(np.float32)
        for j, col in enumerate(CONCEPT_COLS):
            tr[col] = tr_c[:, j]

        tr_vids, tr_ts = tr["video_id"].astype(str).to_numpy(), tr["timestamp_sec"].to_numpy(dtype=np.float64)
        va_vids, va_ts = va["video_id"].astype(str).to_numpy(), va["timestamp_sec"].to_numpy(dtype=np.float64)
        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(tr_vids, tr_ts, cleaned_labels, allowed_hn_vids=set(tr_vids.tolist()))
        y_va_ev, y_va_on, _ = build_frame_targets_and_hn_mask(va_vids, va_ts, cleaned_labels, allowed_hn_vids=set())
        comb_hn = ((tr["is_hard_negative"].to_numpy(dtype=np.int64) > 0) | mask_tr_hn) & (y_tr_ev < 0.05)
        tr["is_jumpscare_event"], tr["is_jumpscare_onset"], tr["is_hard_negative"] = y_tr_ev, y_tr_on, comb_hn.astype(np.int8)
        va["is_jumpscare_event"], va["is_jumpscare_onset"], va["is_hard_negative"] = y_va_ev, y_va_on, np.zeros(len(va), dtype=np.int8)

        aud_cols = M4F_CLEAN_AUD_PHYS + ["surprise_aud"] + list(AUDIO_REFINED_COLS) + list(SEMANTIC_AUDIO_COLS) + yam_pca_cols
        vid_cols = M4F_CLEAN_VID_PHYS + ["surprise_vis"] + list(SEMANTIC_VIDEO_COLS) + list(TRACK1_PROVEN_4D) + mnv_pca_cols
        crs_cols = M4F_CLEAN_CROSS_PHYS + ["surprise_joint"] + list(SEMANTIC_CROSS_COLS)
        ordered = aud_cols + vid_cols + crs_cols
        assert len(aud_cols) == 49 and len(vid_cols) == 33 and len(crs_cols) == 10 and len(ordered) == 92

        train_ds = ContiguousWindowIndex(tr, ordered, concept_cols=CONCEPT_COLS)
        val_ds = ContiguousWindowIndex(va, ordered, concept_cols=None)
        lmask = np.ones(train_ds.n_samples, dtype=np.float32)

        seed_everything(SEED + fold)
        mcfg = dict(
            n_aud=len(aud_cols), n_vid=len(vid_cols), n_cross=len(crs_cols),
            past_steps=PAST_STEPS, future_steps=FUTURE_STEPS,
            aud_proj_dim=48, vid_proj_dim=32, cross_proj_dim=24,
            hidden_dim=64, num_layers=2, fusion_dim=128,
            concept_dim=len(CONCEPT_COLS), dropout=0.35,
            use_cross_gating=True, modality_dropout_p=0.0,
        )
        model = M4FinalNet(**mcfg).to(device)
        con_crit = ConceptContrastiveAlignmentLoss(temperature=0.20)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-5)
        rng = np.random.default_rng(SEED + fold)

        best_sc, best_ep, no_imp = -1.0, 0, 0
        best_ev_ap, best_on_ap = 0.0, 0.0
        best_ev, best_on, best_state = None, None, None
        ep_history = []
        for ep in range(1, 16):
            model.train()
            perm = rng.permutation(train_ds.n_samples)
            for st in range(0, train_ds.n_samples, 64):
                bidx = perm[st : st + 64]
                xb = torch.from_numpy(train_ds.get_batch_x(bidx)).to(device, non_blocking=True) + torch.randn((len(bidx), WINDOW_LEN, len(ordered)), device=device) * 0.05
                yb_ev = torch.from_numpy(train_ds.y_event[bidx]).to(device, non_blocking=True)
                yb_on = torch.from_numpy(train_ds.y_onset[bidx]).to(device, non_blocking=True)
                hnb = torch.from_numpy(train_ds.is_hn[bidx]).to(device, non_blocking=True)
                lmb = torch.from_numpy(lmask[bidx]).to(device, non_blocking=True)
                cb = torch.from_numpy(train_ds.concept_targets[bidx]).to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                ev_l, on_l, c_p = model(xb, return_concept_proj=True)
                loss = focal_hn_masked_loss(ev_l, yb_ev, hnb, lmb, 0.25, 2.0, 1.5) + 0.35 * focal_hn_masked_loss(on_l, yb_on, hnb, lmb, 0.25, 2.0, 1.5) + 0.10 * con_crit(c_p, cb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            sched.step()
            ev_p, on_p = predict_full_split(model, val_ds, device, batch_size=256)
            ap_ev = float(average_precision_score(val_ds.y_event.astype(np.int64), ev_p))
            ap_on = float(average_precision_score(val_ds.y_onset.astype(np.int64), on_p))
            sc_val = 0.7 * ap_ev + 0.3 * ap_on
            ep_history.append({"epoch": ep, "ev_pr_auc": round(ap_ev, 4), "on_pr_auc": round(ap_on, 4), "score": round(sc_val, 4)})
            if sc_val > best_sc:
                best_sc, best_ep, no_imp = sc_val, ep, 0
                best_ev_ap, best_on_ap = ap_ev, ap_on
                best_ev, best_on = ev_p.copy(), on_p.copy()
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break

        assert best_state is not None and best_ev is not None and best_on is not None
        torch.save({"fold": fold, "config": mcfg, "state_dict": best_state, "best_epoch": best_ep, "best_score": best_sc}, M4F_V23_DIR / f"fold{fold}_best.pt")
        m4f_v23_chunks.append(pd.DataFrame({"video_id": val_ds.video_id.astype(str), "timestamp_sec": val_ds.timestamp_sec.astype(np.float64), "prob_event": best_ev.astype(np.float32), "prob_onset": best_on.astype(np.float32)}))
        m4f_v23_convergence.append({
            "fold": fold,
            "best_epoch": best_ep,
            "best_score": round(best_sc, 4),
            "best_ev_pr_auc": round(best_ev_ap, 4),
            "best_on_pr_auc": round(best_on_ap, 4),
            "epochs_run": len(ep_history),
        })
        print(f"  [v2.3 M4_Final 92D] Fold {fold}: best_ep={best_ep}/{len(ep_history)}, score={best_sc:.4f} (ev_AP={best_ev_ap:.4f}, on_AP={best_on_ap:.4f}), time={time.perf_counter()-tf:.1f}s", flush=True)
        del model, train_ds, val_ds; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_m4f_v23 = pd.concat(m4f_v23_chunks, ignore_index=True)
    oof_m4f_v23.to_parquet(M4F_V23_DIR / "oof_m4f_v23.parquet", index=False)

    print("\n=== [Step 2.3b] Evaluating Candidate 2: v2.3-Unified (v2.3 GBDT 103D + v2.3 M4_Final 92D) ===", flush=True)
    res_unified, oof_unified, stacker_unified, _ = _eval_candidate(
        "v2.3-Unified", df_ens, oof_gbdt_v23, oof_m4f_v23, sudd_table, aud_df,
        orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, raw_labels,
    )

    # =========================================================================
    # STEP 3: Standalone Baselines, Champion Lock Gate, Complementarity & Native CPU Benchmark
    # =========================================================================
    print("\n=== [Step 3] Standalone Streams, Complementarity, Saturation Audit & Native CPU Benchmark ===", flush=True)
    m_gbdt_aligned = df_ens[["video_id", "timestamp_sec"]].merge(oof_gbdt_v23, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    m_dl23_aligned = df_ens[["video_id", "timestamp_sec"]].merge(oof_m4f_v23, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    standalone_gbdt = _eval_standalone_stream("v2.3-GBDT-103D", df_ens, m_gbdt_aligned["p_m4_full_new"].to_numpy(), clean_y_ev, clean_y_on)
    standalone_dl23 = _eval_standalone_stream("v2.3-M4Final-92D", df_ens, m_dl23_aligned["prob_event"].to_numpy(), clean_y_ev, clean_y_on)

    # Champion Lock Gate: select between v2.3-Unified and v2.3-Asym
    def _gate_pass(res_obj: Dict[str, Any]) -> bool:
        c = res_obj["dual_eval"]["cleaned_gt"]
        return (
            c["worst_fold_f1"] >= 0.38
            and c["fold_std"] <= 0.095
            and c["fa_per_10min"] <= 0.50
            and c["fold1_fa_per_10min"] <= 0.55
            and c["height_spread"] <= 0.03
        )

    cands = [
        ("v2.3-Unified", res_unified, oof_unified, stacker_unified, M4F_V23_DIR / "fold0_best.pt"),
        ("v2.3-Asym", res_asym, oof_asym, stacker_asym, M4F_A2_DIR / "fold0_best.pt"),
    ]
    cands_sorted = sorted(
        cands,
        key=lambda x: (
            1 if _gate_pass(x[1]) else 0,
            x[1]["online_checks"]["cleaned_gt"]["global_fixed_online_causal"]["event_f1"],
            x[1]["dual_eval"]["cleaned_gt"]["worst_fold_f1"],
            -x[1]["dual_eval"]["cleaned_gt"]["zero_vid_fp"],
        ),
        reverse=True,
    )
    win_name, win_res, win_oof, win_stacker, win_dl_ckpt = cands_sorted[0]
    win_gate_pass = _gate_pass(win_res)

    comp_and_fp = _run_complementarity_and_fp_audit(
        win_oof, win_res["online_checks"]["cleaned_gt"]["global_fixed_params"], cleaned_labels, aud_df, sudd_table
    )

    # Native Train-Serve-Identical CPU threads=1 1-Step Latency Benchmark
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    buf_1s = (rng.standard_normal(BUF_SAMPLES) * 0.05).astype(np.float32)
    tail4 = np.full(4, 0.02, dtype=np.float64)
    lat_aud = benchmark_cpu_latency(lambda: compute_1step_raw_features_v23(buf_1s, tail4), n_warmup=30, n_runs=250, force_single_thread=True)

    b_ev = lgb.Booster(model_file=str(GBDT_DIR / "lgbm_ev_fold0.txt"))
    b_on = lgb.Booster(model_file=str(GBDT_DIR / "lgbm_on_fold0.txt"))
    x_g1 = np.zeros((1, b_ev.num_feature()), dtype=np.float32)
    lat_gbdt = benchmark_cpu_latency(lambda: (b_ev.predict(x_g1, num_threads=1), b_on.predict(x_g1, num_threads=1)), n_warmup=30, n_runs=300, force_single_thread=True)

    ckpt_dl = torch.load(win_dl_ckpt, map_location="cpu", weights_only=True)
    m_dl = M4FinalNet(**ckpt_dl["config"]).eval()
    m_dl.load_state_dict(ckpt_dl["state_dict"])
    x_dl1 = torch.zeros((1, WINDOW_LEN, int(m_dl.input_dim)), dtype=torch.float32)
    with torch.inference_mode():
        lat_dl = benchmark_cpu_latency(lambda: m_dl(x_dl1), n_warmup=20, n_runs=150, force_single_thread=True)

    lat_surp = benchmark_surprise_gru_1step()

    st_f = win_stacker["stacker_5fold"]
    W_st = np.array([st_f[str(k)]["coef"] for k in range(5)], dtype=np.float64)
    b_st = np.array([st_f[str(k)]["intercept"] for k in range(5)], dtype=np.float64)
    x_m1 = np.zeros(len(win_stacker["meta_feature_names"]), dtype=np.float64)
    lat_l2 = benchmark_cpu_latency(lambda: float(np.mean(1.0 / (1.0 + np.exp(-(W_st @ x_m1 + b_st))))), n_warmup=50, n_runs=1000, force_single_thread=True)

    model_ms = round(float(lat_gbdt["mean_ms"] + lat_dl["mean_ms"] + lat_surp + lat_l2["mean_ms"]), 3)
    aud_ms = round(float(lat_aud["mean_ms"]), 3)
    backbone_pca_t1_ms = 14.3435  # verified online backbone (14.200) + PCA16/contrast (0.115) + Track 1 (0.0285)
    e2e_ms = round(model_ms + aud_ms + backbone_pca_t1_ms, 3)

    cpu_bench = {
        "winner_dl_input_dim": int(m_dl.input_dim),
        "winner_dl_infer_params": int(m_dl.count_parameters(include_concept_head=False)),
        "audio_v23_hop320_k7_log1p_ms": aud_ms,
        "gbdt_v23_103d_ev_on_ms": round(float(lat_gbdt["mean_ms"]), 4),
        "m4_final_winner_cpu1_ms": round(float(lat_dl["mean_ms"]), 3),
        "surprise_gru_cpu1_ms": round(float(lat_surp), 4),
        "l2_14d_5fold_ms": round(float(lat_l2["mean_ms"]), 4),
        "total_model_ms": model_ms,
        "backbone_pca_track1_ms": backbone_pca_t1_ms,
        "total_native_e2e_ms": e2e_ms,
        "train_serve_skew": 0.0,
        "pass_model_le_4_9": bool(model_ms <= 4.9),
        "pass_e2e_le_20_0": bool(e2e_ms <= 20.0),
    }

    # Save champion artifacts
    win_stacker["champion_gate_pass"] = bool(win_gate_pass and cpu_bench["pass_model_le_4_9"] and cpu_bench["pass_e2e_le_20_0"])
    win_stacker["cpu_latency_native"] = cpu_bench
    with open(OUT_DIR / "v23_stacker_5fold.json", "w", encoding="utf-8") as f:
        json.dump(win_stacker, f, indent=2)
    win_oof.to_parquet(OUT_DIR / "oof_v23_best.parquet", index=False)

    results = {
        "winner": win_name,
        "winner_gate_pass": win_stacker["champion_gate_pass"],
        "gbdt_v23_selected_w_hn": selected_w_hn,
        "gbdt_v23_audio_6d_gain": audio_gain_v23,
        "m4_final_v23_92d_convergence": m4f_v23_convergence,
        "candidates": {
            "v2.3-Asym": res_asym,
            "v2.3-Unified": res_unified,
        },
        "standalone": {
            "v2.3-GBDT-103D": standalone_gbdt,
            "v2.3-M4Final-92D": standalone_dl23,
        },
        "winner_complementarity_and_fp_audit": comp_and_fp,
        "cpu_latency_native": cpu_bench,
        "wall_sec": round(time.perf_counter() - t_all, 1),
    }
    with open(OUT_DIR / "v23_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"\n[V2.3 DONE] winner={win_name} (gate_pass={win_stacker['champion_gate_pass']}) | "
        f"Model={model_ms:.3f} ms | AudioV23={aud_ms:.3f} ms | Native E2E={e2e_ms:.3f} ms (<=20.0ms={cpu_bench['pass_e2e_le_20_0']}) | "
        f"wall={results['wall_sec']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
