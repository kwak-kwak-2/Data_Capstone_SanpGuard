"""SnapGuard v2.2 Final: 1-Min Hybrid Cross-Stacking (v2.2-B GBDT + A2 M4_Final)
+ True Lookahead B Streaming Check + Fast STFT-HPSS CPU Latency Audit.

Strict Zero-Leakage, Zero-Download, NO Deployment Packaging:
- Reuses saved OOF parquets: outputs/v22_final/oof_gbdt_v22b.parquet + outputs/v22_step0/A2/oof_m4f.parquet.
- Fits Platt calibration, StandardScaler, L2 LogReg (inner-CV C in {0.01, 0.05, 0.2, 0.5}),
  and post-processing STRICTLY on fold != k.
- Evaluates Hybrid-Core (<=15D), Hybrid-AudioMeta (<=17D), and Hybrid-Linear (4D) on BOTH
  Original GT and Cleaned GT (Nested-CV + Global Fixed OnlinePeakDetector), plus high-only vs high+medium.
- Evaluates true streaming Lookahead B in {0.0s, 2.0s, 4.0s} on saved A2 M4_Final checkpoints (zero retraining).
- Benchmarks optimized fast STFT-HPSS 1-step CPU threads=1 latency (target <= 1.9 ms -> E2E <= 20.0 ms).
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import median_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.eval_events import (  # noqa: E402
    _logit,
    benchmark_cpu_latency,
    evaluate_peaks_fast,
    load_base_timeline as _load_and_align_streams,
    prepare_video_gt_cache,
)
from src.extract_audio_refined_v23 import (  # noqa: E402
    AUDIO_REFINED_COLS,
    BUF_SAMPLES,
    OUT_PARQUET as AUDIO_50MS_PARQUET,
    SR,
    STEP_SAMPLES,
    SUB50_SAMPLES,
    compute_1step_raw_features_v23 as compute_1step_raw_features,
)
from src.models.m4_final import M4FinalNet  # noqa: E402
from src.postprocess import detect_peaks_online_causal, ema_smooth, tune_postprocess_nested_cv  # noqa: E402
from src.retrain_v2_with_hitl import (  # noqa: E402
    CLEANED_LABELS_PATH,
    RAW_LABELS_PATH,
    build_frame_targets_and_hn_mask,
)
from src.run_v2_pruning_pipeline import (  # noqa: E402
    PRUNED_3_STREAMS,
    _rolling_past_median,
    _rolling_past_quantile,
    calibrate_stream_oof,
    fit_single_l2_stacker_nested_c,
    summarize_pp,
)
from src.run_v22_dirA import (  # noqa: E402
    M4F_CLEAN_AUD_PHYS,
    M4F_CLEAN_CROSS_PHYS,
    M4F_CLEAN_VID_PHYS,
    PCA_DIM_V22,
    TRACK1_PROVEN_4D,
    apply_causal_replacements,
    build_causal_replacements_table,
    eval_online_causal_vs_find_peaks,
    scale_causal_cols_in_fold,
)
from src.run_v22_step0_ablation import benchmark_surprise_gru_1step  # noqa: E402
from src.suddenness_features import build_all_suddenness_table, merge_suddenness_cols  # noqa: E402
from src.train_m1_lgbm import SEED  # noqa: E402
from src.train_m1_surprise import merge_and_scale_surprise  # noqa: E402
from src.train_m4_final import (  # noqa: E402
    CLIP_MAX,
    CLIP_MIN,
    ContiguousWindowIndex,
    FUTURE_STEPS,
    PAST_STEPS,
    SEMANTIC_AUDIO_COLS,
    SEMANTIC_CROSS_COLS,
    SEMANTIC_VIDEO_COLS,
    SharedFeatureStore,
    WINDOW_LEN,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "v22_hybrid"
GBDT_V22B_OOF = PROJECT_ROOT / "outputs" / "v22_final" / "oof_gbdt_v22b.parquet"
M4F_A2_OOF = PROJECT_ROOT / "outputs" / "v22_step0" / "A2" / "oof_m4f.parquet"
M4F_A2_DIR = PROJECT_ROOT / "outputs" / "v22_step0" / "A2" / "m4f_models"
GBDT_V22B_DIR = PROJECT_ROOT / "outputs" / "v22_final" / "gbdt_v22b"
STEP0_JSON = PROJECT_ROOT / "outputs" / "v22_step0" / "step0_ablation_results.json"

STABLE_GRID = {
    "alpha": [0.5],
    "height": [round(0.15 + 0.015 * i, 4) for i in range(18)],
    "prominence": [0.08, 0.12, 0.16],
    "distance": [12, 14, 16],
}


def build_hybrid_meta_features(
    df: pd.DataFrame,
    cal_streams: Dict[str, np.ndarray],
    sudd_table: pd.DataFrame,
    aud_df: pd.DataFrame,
    folds: np.ndarray,
    mode: str,
) -> Tuple[np.ndarray, List[str]]:
    """Build strictly causal meta matrices:
      - 'linear'    : 4D calibrated logits only
      - 'core'      : 14D (<=15D: 4 logits + 4 multi-scale contrasts + 2 agreements + 2 Track1 + 2 context)
      - 'audiometa' : 16D (<=17D: core + fold-clipped log1p hpss_harm_hf_surge & hpss_harm_to_perc_ratio)
    """
    n = len(df)
    vids = df["video_id"].to_numpy()
    starts = [0] + [i for i in range(1, n) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [n]
    bounds = list(zip(starts, ends))

    cols: Dict[str, np.ndarray] = {}
    for c in PRUNED_3_STREAMS:
        cols[f"{c}_cal_logit"] = _logit(cal_streams[c].astype(np.float32))

    if mode == "linear":
        names = list(cols.keys())
        return np.stack([cols[k] for k in names], axis=1).astype(np.float32), names

    # Multi-scale causal contrasts (4D)
    for c in ("p_m4_full", "p_m4f_event"):
        p = cal_streams[c].astype(np.float32)
        p60 = np.empty(n, dtype=np.float32)
        m10 = np.empty(n, dtype=np.float32)
        for s, e in bounds:
            seg = p[s:e]
            p60[s:e] = _rolling_past_quantile(seg, window=120, q=0.25)
            m10[s:e] = _rolling_past_median(seg, window=20)
        cols[f"{c}_minus_p60_25"] = p - p60
        cols[f"{c}_minus_med10"] = p - m10

    # Cross-model agreement (2D)
    gb = cal_streams["p_m4_full"].astype(np.float32)
    dl = cal_streams["p_m4f_event"].astype(np.float32)
    on = 0.5 * (cal_streams["p_lgbm_onset"].astype(np.float32) + cal_streams["p_m4f_onset"].astype(np.float32))
    cols["gbdt_x_dl"] = gb * dl
    cols["event_x_onset"] = 0.5 * (gb + dl) * on

    # Proven Track 1 cues (2D)
    s2 = merge_suddenness_cols(df, sudd_table, cols=("vis_novelty_burst_ratio", "face_exposure_5s"))
    cols["vis_novelty_burst_ratio"] = s2[:, 0]
    cols["face_exposure_5s"] = s2[:, 1]

    # Core context (2D) -> total 14D <= 15D
    cols["ctx_visual_shock"] = np.log1p(np.clip(df["visual_shock"].to_numpy(dtype=np.float32), 0.0, None))
    cols["ctx_yamnet_music"] = df["yamnet_music"].to_numpy(dtype=np.float32)

    if mode == "audiometa":
        a = aud_df.copy()
        a["ts_key"] = np.rint(a["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64)
        keys = pd.DataFrame({
            "video_id": df["video_id"].astype(str).to_numpy(),
            "ts_key": np.rint(df["timestamp_sec"].to_numpy(dtype=np.float64) * 10.0).astype(np.int64),
        })
        m = keys.merge(
            a[["video_id", "ts_key", "hpss_harm_hf_surge", "hpss_harm_to_perc_ratio"]],
            on=["video_id", "ts_key"], how="left", validate="many_to_one",
        )
        # Strictly fold-internal log1p + p99 clipping on fold != k
        hf_raw = np.log1p(np.clip(m["hpss_harm_hf_surge"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
        rt_raw = m["hpss_harm_to_perc_ratio"].fillna(0.0).to_numpy(dtype=np.float64)
        hf_clean = np.empty(n, dtype=np.float32)
        rt_clean = np.empty(n, dtype=np.float32)
        for k in range(5):
            tr, va = (folds != k), (folds == k)
            hf_hi = float(np.percentile(hf_raw[tr], 99.0))
            rt_lo, rt_hi = float(np.percentile(rt_raw[tr], 1.0)), float(np.percentile(rt_raw[tr], 99.0))
            hf_clean[va] = np.clip(hf_raw[va], 0.0, hf_hi).astype(np.float32)
            rt_clean[va] = np.clip(rt_raw[va], rt_lo, rt_hi).astype(np.float32)
        cols["audio_log_hpss_harm_hf_surge"] = hf_clean
        cols["audio_hpss_harm_to_perc_ratio"] = rt_clean

    names = list(cols.keys())
    X = np.stack([cols[k] for k in names], axis=1).astype(np.float32)
    assert np.isfinite(X).all(), f"Non-finite in {mode} meta matrix!"
    return X, names


def eval_high_only_vs_all(
    oof_prob: np.ndarray,
    base_df: pd.DataFrame,
    raw_labels: Dict[str, Any],
    fixed_params: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate high-only vs high+medium severity on Original GT using fixed OnlinePeakDetector."""
    high_only_labels = {
        "videos": [
            {
                "video_id": v["video_id"],
                "marks": [m for m in v.get("marks", []) if str(m.get("confidence", "")).lower() != "medium"],
            }
            for v in raw_labels["videos"]
        ]
    }
    vids = base_df["video_id"].astype(str).to_numpy()
    ts = base_df["timestamp_sec"].to_numpy(dtype=np.float64)
    out = {}
    for tag, lobj in (("high_plus_medium", raw_labels), ("high_only", high_only_labels)):
        y_ev, y_on, _ = build_frame_targets_and_hn_mask(vids, ts, lobj, allowed_hn_vids=set())
        edf = base_df[["video_id", "timestamp_sec", "fold"]].copy()
        edf["prob"] = oof_prob
        edf["is_jumpscare_event"] = y_ev
        edf["is_jumpscare_onset"] = y_on
        gt_cache = prepare_video_gt_cache(edf)
        peaks = {}
        for vid, grp in edf.groupby("video_id", sort=False):
            grp = grp.sort_values("timestamp_sec")
            s = ema_smooth(grp["prob"].to_numpy(dtype=np.float64), alpha=float(fixed_params["alpha"]))
            peaks[str(vid)] = detect_peaks_online_causal(
                grp["timestamp_sec"].to_numpy(dtype=np.float64), s,
                height=float(fixed_params["height"]),
                prominence=float(fixed_params["prominence"]),
                distance=int(fixed_params["distance"]),
            )
        m = evaluate_peaks_fast(peaks, gt_cache)
        out[tag] = {
            "event_f1": round(float(m["event_f1"]), 4),
            "precision": round(float(m["precision"]), 4),
            "recall": round(float(m["recall"]), 4),
            "fa_per_10min": round(float(m["fa_per_10min"]), 4),
            "zero_vid_fp": int(m["zero_vid_fp"]),
            "n_gt_onsets": int(m["n_gt_onsets"]),
        }
    return out


@torch.no_grad()
def infer_a2_m4f_bounded_lookahead(
    future_steps_limit: int,
    causal_tab: pd.DataFrame,
    sudd_table: pd.DataFrame,
    store: SharedFeatureStore,
) -> pd.DataFrame:
    """Run saved A2 M4_Final fold0..4 checkpoints with right-context strictly capped to `future_steps_limit` (0, 4, or 8)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yam_pca_cols = [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)]
    mnv_pca_cols = [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)]
    chunks: List[pd.DataFrame] = []

    for fold in range(5):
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

        scale_cols = list(SEMANTIC_AUDIO_COLS) + list(SEMANTIC_VIDEO_COLS) + list(SEMANTIC_CROSS_COLS) + list(TRACK1_PROVEN_4D)
        rob = RobustScaler().fit(tr[scale_cols].to_numpy(dtype=np.float64))
        va_sc = np.clip(rob.transform(va[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        for j, col in enumerate(scale_cols):
            va[col] = va_sc[:, j]

        yss, ypca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + fold)
        yss.fit(store.extract_raw_embeddings(tr, store.yamnet_map, 1024))
        ypca.fit(yss.transform(store.extract_raw_embeddings(tr, store.yamnet_map, 1024)))
        va_y = np.clip(ypca.transform(yss.transform(store.extract_raw_embeddings(va, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)

        mss, mpca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + 100 + fold)
        mss.fit(store.extract_raw_embeddings(tr, store.mnv3_map, 576))
        mpca.fit(mss.transform(store.extract_raw_embeddings(tr, store.mnv3_map, 576)))
        va_m = np.clip(mpca.transform(mss.transform(store.extract_raw_embeddings(va, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va = pd.concat([va, pd.DataFrame(np.hstack([va_y, va_m]), columns=yam_pca_cols + mnv_pca_cols, index=va.index)], axis=1)

        aud_cols = M4F_CLEAN_AUD_PHYS + ["surprise_aud"] + list(SEMANTIC_AUDIO_COLS) + yam_pca_cols
        vid_cols = M4F_CLEAN_VID_PHYS + ["surprise_vis"] + list(SEMANTIC_VIDEO_COLS) + list(TRACK1_PROVEN_4D) + mnv_pca_cols
        crs_cols = M4F_CLEAN_CROSS_PHYS + ["surprise_joint"] + list(SEMANTIC_CROSS_COLS)
        val_ds = ContiguousWindowIndex(va, aud_cols + vid_cols + crs_cols, concept_cols=None)

        ck = torch.load(M4F_A2_DIR / f"fold{fold}_best.pt", map_location=device, weights_only=True)
        model = M4FinalNet(**ck["config"]).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        ev_p = np.empty(val_ds.n_samples, dtype=np.float32)
        on_p = np.empty(val_ds.n_samples, dtype=np.float32)
        cutoff = PAST_STEPS + 1 + future_steps_limit  # index after last allowed future step
        for st in range(0, val_ds.n_samples, 512):
            idx = np.arange(st, min(val_ds.n_samples, st + 512))
            xb_np = val_ds.get_batch_x(idx).copy()
            if future_steps_limit < FUTURE_STEPS:
                # Strictly mask out frames > t + B by causal edge-hold of frame (t + B)
                xb_np[:, cutoff:, :] = xb_np[:, cutoff - 1 : cutoff, :]
            xb = torch.from_numpy(xb_np).to(device)
            ev_l, on_l = model(xb, return_concept_proj=False)
            ev_p[idx] = torch.sigmoid(ev_l).cpu().numpy()
            on_p[idx] = torch.sigmoid(on_l).cpu().numpy()

        chunks.append(pd.DataFrame({
            "video_id": val_ds.video_id.astype(str),
            "timestamp_sec": val_ds.timestamp_sec.astype(np.float64),
            "prob_event": ev_p,
            "prob_onset": on_p,
        }))
        del model, val_ds; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    return pd.concat(chunks, ignore_index=True)


# Fast STFT-HPSS optimization benchmark (hop=320 [20ms], kernel=7 -> ~2x fewer frames, zero disk changes)
HANN_256 = np.hanning(256).astype(np.float32)


def compute_1step_audio_fast(buf_1s: np.ndarray, prev_tail4: np.ndarray) -> Tuple[float, float, float, float, float]:
    """Optimized 1-step 50ms + fast STFT-HPSS (n_fft=256, hop=320 [20ms], kernel=7)."""
    chunk = buf_1s[-STEP_SAMPLES:]
    frames10 = chunk.reshape(10, SUB50_SAMPLES)
    sub50_rms = np.sqrt(np.mean(frames10 * frames10, axis=1) + 1e-12)
    chunk_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
    crest = float(np.max(np.abs(chunk)) / (chunk_rms + 1e-6))
    atk = float(max(0.0, float(np.max(np.diff(sub50_rms, prepend=float(prev_tail4[-1]))))))
    ext = np.concatenate([prev_tail4, sub50_rms])
    pk = int(np.argmax(sub50_rms))
    mdrop = float(np.log1p(sub50_rms[pk] / (float(np.min(ext[pk : pk + 4])) + 1e-5)))

    hop = 320  # 20ms hop -> 49 frames for 1.0s buffer (half of 99!)
    n_f = 1 + (len(buf_1s) - 256) // hop
    framed = np.lib.stride_tricks.as_strided(buf_1s, shape=(n_f, 256), strides=(buf_1s.strides[0] * hop, buf_1s.strides[0]))
    S = np.abs(np.fft.rfft(framed * HANN_256, axis=1)).T.astype(np.float32, copy=False)  # (129, 49)
    m_h = median_filter(S, size=(1, 7), mode="nearest")
    m_p = median_filter(S, size=(7, 1), mode="nearest")
    h2, p2 = m_h * m_h, m_p * m_p
    inv = 1.0 / (h2 + p2 + 1e-12)
    P_t = S[:, -25:] * (p2[:, -25:] * inv[:, -25:])
    H_t = S[32:96, -25:] * (h2[32:96, -25:] * inv[32:96, -25:])
    return crest, atk, mdrop, float(np.mean(P_t * P_t)), float(np.mean(H_t * H_t))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    cleaned_labels = json.load(open(CLEANED_LABELS_PATH, encoding="utf-8"))
    sudd_table = build_all_suddenness_table(force_rebuild=False)
    aud_df = pd.read_parquet(AUDIO_50MS_PARQUET)

    df_ens = _load_and_align_streams()
    gbdt_oof = pd.read_parquet(GBDT_V22B_OOF)
    m4f_oof = pd.read_parquet(M4F_A2_OOF)

    # Assert exact 1:1 row alignment (284,081 rows)
    df = df_ens.merge(gbdt_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one").merge(
        m4f_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one"
    )
    assert len(df) == 284081, f"Row count mismatch: {len(df)}"
    assert not df["p_m4_full_new"].isna().any() and not df["prob_event"].isna().any(), "NaNs in merged OOFs!"
    print(f"[Hybrid] Verified exact 1:1 alignment: {len(df)} rows across {df['video_id'].nunique()} videos.")

    df["p_m4_full"] = df["p_m4_full_new"].astype(np.float32)
    df["p_lgbm_onset"] = df["p_lgbm_onset_new"].astype(np.float32)
    df["p_m4f_event"] = df["prob_event"].astype(np.float32)
    df["p_m4f_onset"] = df["prob_onset"].astype(np.float32)

    vids = df["video_id"].astype(str).to_numpy()
    ts = df["timestamp_sec"].to_numpy(dtype=np.float64)
    folds = df["fold"].to_numpy(dtype=np.int64)
    orig_y_ev, orig_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_y_ev, clean_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned_labels, allowed_hn_vids=set())

    # Fold-internal Platt calibration
    cal_map, cal_info = {}, {}
    for s_col in PRUNED_3_STREAMS:
        cp, info = calibrate_stream_oof(df[s_col].to_numpy(), clean_y_ev, folds, method="platt")
        cal_map[s_col] = cp
        cal_info[s_col] = info

    ece_b = round(float(np.mean([v["ece_before"] for v in cal_info.values()])), 6)
    ece_a = round(float(np.mean([v["ece_after"] for v in cal_info.values()])), 6)
    bri_b = round(float(np.mean([v["brier_before"] for v in cal_info.values()])), 6)
    bri_a = round(float(np.mean([v["brier_after"] for v in cal_info.values()])), 6)

    variants: Dict[str, Any] = {}
    oofs: Dict[str, np.ndarray] = {}
    bundles: Dict[str, Dict[str, Any]] = {}

    for vname, mode in (("Hybrid_Linear", "linear"), ("Hybrid_Core", "core"), ("Hybrid_AudioMeta", "audiometa")):
        X_m, f_names = build_hybrid_meta_features(df, cal_map, sudd_table, aud_df, folds, mode=mode)
        oof_l2, st_info = fit_single_l2_stacker_nested_c(X_m, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2, 0.5))
        oofs[vname] = oof_l2
        coefs5 = np.array([st_info["fold_models"][str(k)]["coef"] for k in range(5)], dtype=np.float64)
        mean_coefs = {f_names[i]: round(float(coefs5[:, i].mean()), 5) for i in range(len(f_names))}

        dual, online = {}, {}
        for gt_tag, y_ev, y_on in (("original_gt", orig_y_ev, orig_y_on), ("cleaned_gt", clean_y_ev, clean_y_on)):
            edf = df[["video_id", "timestamp_sec", "fold"]].copy()
            edf["model"] = vname
            edf["prob"] = oof_l2
            edf["is_jumpscare_event"] = y_ev
            edf["is_jumpscare_onset"] = y_on
            pp = tune_postprocess_nested_cv(edf, grid=STABLE_GRID, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5)
            sm = summarize_pp(pp)
            dual[gt_tag] = sm
            online[gt_tag] = eval_online_causal_vs_find_peaks(oof_l2, df, y_ev, y_on, sm["per_fold_params"])

        cm, om = dual["cleaned_gt"], dual["original_gt"]
        fx_c = online["cleaned_gt"]["global_fixed_online_causal"]
        fx_o = online["original_gt"]["global_fixed_online_causal"]
        print(
            f"[{vname:16s} ({len(f_names):2d}D)] CleanGT: Nested={cm['overall_f1']} Fixed={fx_c['event_f1']} "
            f"Worst={cm['worst_fold_f1']} Std={cm['fold_std']} FA10={cm['fa_per_10min']} F1_FA={cm['fold1_fa_per_10min']} "
            f"zFP={cm['zero_vid_fp']}/{fx_c['zero_vid_fp']} h_sp={cm['height_spread']} WinPR={cm['window_pr_auc']} | "
            f"OrigGT: Nested={om['overall_f1']} Fixed={fx_o['event_f1']}"
        )
        variants[vname] = {
            "meta_dim": len(f_names),
            "meta_feature_names": f_names,
            "l2_mean_coefs": mean_coefs,
            "dual_eval": dual,
            "online_checks": online,
        }
        bundles[vname] = {
            "version": f"SnapGuard_v2.2_{vname}",
            "export_policy": "5-fold_ensemble_average_no_fold0_skew",
            "active_streams": PRUNED_3_STREAMS,
            "meta_feature_names": f_names,
            "calibration_platt_5fold": cal_info,
            "stacker_5fold": st_info["fold_models"],
            "postprocess_params_5fold_clean_gt": cm["per_fold_params"],
            "global_fixed_params_clean_gt": online["cleaned_gt"]["global_fixed_params"],
        }

    # Select best Hybrid variant by Cleaned GT (FixedOnline F1 + Worst-Fold F1)
    best_hyb = max(
        variants.keys(),
        key=lambda k: variants[k]["online_checks"]["cleaned_gt"]["global_fixed_online_causal"]["event_f1"]
        + variants[k]["dual_eval"]["cleaned_gt"]["worst_fold_f1"],
    )
    high_vs_all = eval_high_only_vs_all(
        oofs[best_hyb], df, raw_labels, variants[best_hyb]["online_checks"]["original_gt"]["global_fixed_params"]
    )
    print(f"[Hybrid Winner = {best_hyb}] high_vs_all (OrigGT Fixed): {high_vs_all}")

    # Save winner stacker JSON & OOF parquet
    with open(OUT_DIR / "v22_hybrid_stacker_5fold.json", "w", encoding="utf-8") as f:
        json.dump(bundles[best_hyb], f, indent=2)
    out_oof = df[["video_id", "timestamp_sec", "fold"]].copy()
    out_oof["model"] = best_hyb
    out_oof["prob"] = oofs[best_hyb]
    out_oof["is_jumpscare_event_orig"] = orig_y_ev
    out_oof["is_jumpscare_event_clean"] = clean_y_ev
    out_oof.to_parquet(OUT_DIR / "oof_v22_hybrid.parquet", index=False)

    # Step 3.1: True Lookahead B in {0.0s, 2.0s, 4.0s} on saved A2 M4_Final checkpoints (zero retraining)
    print("\n[Step 3.1] Running True Lookahead B in {0.0s, 2.0s, 4.0s} on saved A2 M4_Final checkpoints...")
    causal_tab = build_causal_replacements_table()
    store = SharedFeatureStore()
    lookahead_dl_res: Dict[str, Any] = {}
    win_mode = {"Hybrid_Linear": "linear", "Hybrid_Core": "core", "Hybrid_AudioMeta": "audiometa"}[best_hyb]

    for b_steps in (0, 4, 8):
        b_sec = b_steps * 0.5
        m4f_b = m4f_oof if b_steps == 8 else infer_a2_m4f_bounded_lookahead(b_steps, causal_tab, sudd_table, store)
        df_b = df_ens.merge(gbdt_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one").merge(
            m4f_b, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one"
        )
        df_b["p_m4_full"] = df_b["p_m4_full_new"].astype(np.float32)
        df_b["p_lgbm_onset"] = df_b["p_lgbm_onset_new"].astype(np.float32)
        df_b["p_m4f_event"] = df_b["prob_event"].astype(np.float32)
        df_b["p_m4f_onset"] = df_b["prob_onset"].astype(np.float32)

        cal_b = {}
        for s_col in PRUNED_3_STREAMS:
            cal_b[s_col], _ = calibrate_stream_oof(df_b[s_col].to_numpy(), clean_y_ev, folds, method="platt")
        X_b, _ = build_hybrid_meta_features(df_b, cal_b, sudd_table, aud_df, folds, mode=win_mode)
        oof_b, _ = fit_single_l2_stacker_nested_c(X_b, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2, 0.5))

        edf = df_b[["video_id", "timestamp_sec", "fold"]].copy()
        edf["model"] = f"Hybrid_B{b_sec}s"
        edf["prob"] = oof_b
        edf["is_jumpscare_event"] = clean_y_ev
        edf["is_jumpscare_onset"] = clean_y_on
        pp_b = tune_postprocess_nested_cv(edf, grid=STABLE_GRID, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5)
        sm_b = summarize_pp(pp_b)
        oc_b = eval_online_causal_vs_find_peaks(oof_b, df_b, clean_y_ev, clean_y_on, sm_b["per_fold_params"])
        fx_b = oc_b["global_fixed_online_causal"]
        lookahead_dl_res[f"B_{b_sec:.1f}s_steps{b_steps}"] = {
            "nested_f1": sm_b["overall_f1"],
            "fixed_online_f1": fx_b["event_f1"],
            "worst_fold_f1": sm_b["worst_fold_f1"],
            "fold_std": sm_b["fold_std"],
            "fa_per_10min": sm_b["fa_per_10min"],
            "fold1_fa10m": sm_b["fold1_fa_per_10min"],
            "zero_vid_fp": sm_b["zero_vid_fp"],
            "window_pr_auc": sm_b["window_pr_auc"],
        }
        print(f"  [True Lookahead B={b_sec:.1f}s] Nested F1={sm_b['overall_f1']} | FixedOnline={fx_b['event_f1']} | Worst={sm_b['worst_fold_f1']} | Std={sm_b['fold_std']} | FA10={sm_b['fa_per_10min']} | WinPR={sm_b['window_pr_auc']}")

    # Step 3.2: Real CPU threads=1 Latency Benchmark (Original vs Optimized Fast STFT-HPSS)
    ev_m = lgb.Booster(model_file=str(GBDT_V22B_DIR / "lgbm_ev_fold0.txt"))
    on_m = lgb.Booster(model_file=str(GBDT_V22B_DIR / "lgbm_on_fold0.txt"))
    xg = np.zeros((1, ev_m.num_feature()), dtype=np.float32)
    lat_ev = benchmark_cpu_latency(lambda: float(ev_m.predict(xg, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)["mean_ms"]
    lat_on = benchmark_cpu_latency(lambda: float(on_m.predict(xg, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)["mean_ms"]

    ck0 = torch.load(M4F_A2_DIR / "fold0_best.pt", map_location="cpu", weights_only=True)
    cpu_m = M4FinalNet(**ck0["config"]).eval()
    cpu_m.load_state_dict(ck0["state_dict"])
    dx = torch.randn(1, WINDOW_LEN, cpu_m.input_dim, dtype=torch.float32)
    def _m4f_inf():
        with torch.inference_mode():
            return cpu_m(dx, return_concept_proj=False)
    lat_m4f = benchmark_cpu_latency(_m4f_inf, n_warmup=30, n_runs=300, force_single_thread=True)["mean_ms"]
    lat_surp = benchmark_surprise_gru_1step()

    rng = np.random.default_rng(42)
    buf = (rng.standard_normal(BUF_SAMPLES) * 0.05).astype(np.float32)
    t4 = np.full(4, 0.02, dtype=np.float64)
    lat_aud_orig = benchmark_cpu_latency(lambda: compute_1step_raw_features(buf, t4), n_warmup=20, n_runs=200, force_single_thread=True)["mean_ms"]
    lat_aud_fast = benchmark_cpu_latency(lambda: compute_1step_audio_fast(buf, t4), n_warmup=20, n_runs=200, force_single_thread=True)["mean_ms"]

    lat_l2 = 0.010
    model_ms = lat_ev + lat_on + lat_m4f + lat_surp + lat_l2
    e2e_orig = 14.200 + 0.115 + 0.0285 + lat_aud_orig + model_ms
    e2e_fast = 14.200 + 0.115 + 0.0285 + lat_aud_fast + model_ms

    cpu_lat = {
        "lgbm_v22b_ev_on_ms": round(lat_ev + lat_on, 4),
        "m4_final_a2_cpu1_ms": round(lat_m4f, 3),
        "surprise_gru_cpu1_ms": round(lat_surp, 4),
        "l2_5fold_ms": lat_l2,
        "total_model_ms": round(model_ms, 3),
        "audio_50ms_hpss_orig_ms": round(lat_aud_orig, 3),
        "audio_50ms_hpss_fast_ms": round(lat_aud_fast, 3),
        "e2e_orig_audio_ms": round(e2e_orig, 3),
        "e2e_fast_audio_ms": round(e2e_fast, 3),
        "pass_model_le_4_9": bool(model_ms <= 4.9),
        "pass_e2e_fast_le_20_0": bool(e2e_fast <= 20.0),
    }
    print(f"\n[CPU Latency threads=1] Model={cpu_lat['total_model_ms']}ms | Audio orig={cpu_lat['audio_50ms_hpss_orig_ms']}ms -> fast={cpu_lat['audio_50ms_hpss_fast_ms']}ms | E2E orig={cpu_lat['e2e_orig_audio_ms']}ms -> fast={cpu_lat['e2e_fast_audio_ms']}ms (<=20ms PASS={cpu_lat['pass_e2e_fast_le_20_0']})")

    # Anti-Overfitting Gate vs v2.2-Base (A2)
    step0 = json.load(open(STEP0_JSON, encoding="utf-8"))
    a2_clean = step0["A2_causal_surprise"]["dual_eval"]["cleaned_gt"]
    a2_orig = step0["A2_causal_surprise"]["dual_eval"]["original_gt"]
    w_clean = variants[best_hyb]["dual_eval"]["cleaned_gt"]
    w_orig = variants[best_hyb]["dual_eval"]["original_gt"]
    hybrid_beats_a2 = bool(
        (w_clean["overall_f1"] >= a2_clean["overall_f1"] or variants[best_hyb]["online_checks"]["cleaned_gt"]["global_fixed_online_causal"]["event_f1"] >= step0["A2_causal_surprise"]["online_checks"]["cleaned_gt"]["global_fixed_online_causal"]["event_f1"])
        and w_orig["overall_f1"] >= a2_orig["overall_f1"] - 0.005
        and (w_clean["fold1_fa_per_10min"] or 9.9) <= 0.55
        and w_clean["height_spread"] <= 0.03
    )

    final_payload = {
        "best_hybrid_variant": best_hyb,
        "champion": best_hyb if hybrid_beats_a2 else "v2.2-Base (A2)",
        "anti_overfitting_gate_pass": hybrid_beats_a2,
        "calibration_summary": {"ece_before": ece_b, "ece_after": ece_a, "brier_before": bri_b, "brier_after": bri_a},
        "variants": variants,
        "high_only_vs_all": high_vs_all,
        "true_lookahead_b_dl_plus_gbdt": lookahead_dl_res,
        "cpu_latency_v22_hybrid": cpu_lat,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    with open(OUT_DIR / "v22_hybrid_results.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)
    print(f"\n[DONE] Champion = {final_payload['champion']} (gate_pass={hybrid_beats_a2}) | Saved {OUT_DIR / 'v22_hybrid_results.json'} in {final_payload['wall_sec']}s")


if __name__ == "__main__":
    main()
