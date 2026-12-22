"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from .train_m1_lgbm import _rolling_future_stats, _rolling_past_stats, _shift_segment
CONTEXT_COLS: Tuple[str, ...] = (
    "visual_shock",
    "abs_darkness_deriv",
    "rms_surge",
    "hf_scream",
    "av_shock_prod",
    "time_since_last_shock_peak",
    "is_intro_15s",
    "is_outro_20s",
    "relative_progress",
    "vad_speech_prob",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "flow_radial_div",
    "is_shot_cut",
    "shot_duration_sec",
    "num_faces",
    "max_face_area_ratio",
)


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def _rolling_past_median(arr: np.ndarray, window: int) -> np.ndarray:
    """Strictly causal rolling median over [t - window + 1 .. t]."""
    if arr.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)
    return (
        pd.Series(arr, dtype=np.float64)
        .rolling(window=window, min_periods=1)
        .median()
        .to_numpy(dtype=np.float32)
    )


def build_meta_features(df: pd.DataFrame) -> Tuple[np.ndarray, List[str]]:
    """Build strictly causal / buffer-bounded (future <= 8 steps, NO global video stats) meta features."""
    prob_cols = [
        "p_m4_full",
        "p_m4_audio",
        "p_lgbm_onset",
        "p_m4f_event",
        "p_m4f_onset",
        "p_m3_surp",
        "p_m1_surp",
    ]
    n = len(df)
    vids = df["video_id"].to_numpy()
    starts = [0]
    for i in range(1, n):
        if vids[i] != vids[i - 1]:
            starts.append(i)
    ends = starts[1:] + [n]
    bounds = list(zip(starts, ends))

    cols_dict: Dict[str, np.ndarray] = {}

    # 1. Per-stream raw prob, logit, causal background contrast (30s median, 10s mean),
    #    and buffer-bounded shape (lag1, lead1, fut3_max, fut8_mean, local sharpness)
    for col in prob_cols:
        p = df[col].to_numpy(dtype=np.float32)
        lg = _logit(p)
        cols_dict[col] = p
        cols_dict[f"{col}_logit"] = lg

        bg30_med = np.empty(n, dtype=np.float32)
        bg10_mean = np.empty(n, dtype=np.float32)
        lag1 = np.empty(n, dtype=np.float32)
        lead1 = np.empty(n, dtype=np.float32)
        fut3_max = np.empty(n, dtype=np.float32)
        fut8_mean = np.empty(n, dtype=np.float32)
        sharp = np.empty(n, dtype=np.float32)

        for s, e in bounds:
            seg = p[s:e]
            med30 = _rolling_past_median(seg, window=60)  # strictly causal 30s median
            p20_m, _, _ = _rolling_past_stats(seg, window=20)  # strictly causal 10s mean
            p4_m, _, _ = _rolling_past_stats(seg, window=4)
            f4_m, _ = _rolling_future_stats(seg, horizon=4)  # <= 4 <= 8 steps
            _, f3_mx = _rolling_future_stats(seg, horizon=3)  # <= 3 <= 8 steps
            f8_m, _ = _rolling_future_stats(seg, horizon=8)  # <= 8 steps

            bg30_med[s:e] = med30
            bg10_mean[s:e] = p20_m
            lag1[s:e] = _shift_segment(seg, 1)
            lead1[s:e] = _shift_segment(seg, -1)
            fut3_max[s:e] = f3_mx
            fut8_mean[s:e] = f8_m
            sharp[s:e] = seg - 0.5 * (p4_m + f4_m)

        cols_dict[f"{col}_minus_bg30med"] = p - bg30_med
        cols_dict[f"{col}_minus_bg10mean"] = p - bg10_mean
        cols_dict[f"{col}_lag1"] = lag1
        cols_dict[f"{col}_lead1"] = lead1
        cols_dict[f"{col}_fut3_max"] = fut3_max
        cols_dict[f"{col}_fut8_mean"] = fut8_mean
        cols_dict[f"{col}_sharpness"] = sharp

    # 2. Cross-model consensus & interaction features
    gbdt_ev = (cols_dict["p_m4_full"] + cols_dict["p_m4_audio"] + cols_dict["p_m1_surp"]) / 3.0
    dl_ev = 0.65 * cols_dict["p_m4f_event"] + 0.35 * cols_dict["p_m3_surp"]
    onset_ens = 0.5 * cols_dict["p_lgbm_onset"] + 0.5 * cols_dict["p_m4f_onset"]
    ev_stack = np.stack(
        [
            cols_dict["p_m4_full"],
            cols_dict["p_m4_audio"],
            cols_dict["p_m4f_event"],
            cols_dict["p_m3_surp"],
            cols_dict["p_m1_surp"],
        ],
        axis=1,
    )
    cols_dict["gbdt_ev_mean"] = gbdt_ev
    cols_dict["dl_ev_mean"] = dl_ev
    cols_dict["onset_ens_mean"] = onset_ens
    cols_dict["gbdt_x_dl"] = gbdt_ev * dl_ev
    cols_dict["event_x_onset"] = (0.5 * gbdt_ev + 0.5 * dl_ev) * onset_ens
    cols_dict["full_x_m4f_onset"] = cols_dict["p_m4_full"] * cols_dict["p_m4f_onset"]
    cols_dict["model_ev_max"] = np.max(ev_stack, axis=1)
    cols_dict["model_ev_min"] = np.min(ev_stack, axis=1)
    cols_dict["model_ev_std"] = np.std(ev_stack, axis=1)

    # Causal 30s background contrast on consensus score
    cons = 0.55 * gbdt_ev + 0.30 * dl_ev + 0.15 * onset_ens
    cons_bg30 = np.empty(n, dtype=np.float32)
    for s, e in bounds:
        cons_bg30[s:e] = _rolling_past_median(cons[s:e], window=60)
    cols_dict["consensus_minus_bg30med"] = cons - cons_bg30

    # 3. Multimodal context & audio-only spike suppression (strictly online causal/buffer-B)
    for c in CONTEXT_COLS:
        arr = df[c].to_numpy(dtype=np.float32)
        if c in {"visual_shock", "rms_surge", "hf_scream", "av_shock_prod", "time_since_last_shock_peak", "shot_duration_sec"}:
            arr = np.log1p(np.clip(arr, 0.0, None)).astype(np.float32)
        cols_dict[f"ctx_{c}"] = arr

    # Buffer-B visual presence indicators (<= 3 future steps) for audio-only spike suppression
    vis_shock = cols_dict["ctx_visual_shock"]
    face_ratio = cols_dict["ctx_max_face_area_ratio"]
    shot_cut = cols_dict["ctx_is_shot_cut"]
    dark_d = cols_dict["ctx_abs_darkness_deriv"]

    vis_f3_max = np.empty(n, dtype=np.float32)
    face_f3_max = np.empty(n, dtype=np.float32)
    cut_f3_max = np.empty(n, dtype=np.float32)
    dark_f3_max = np.empty(n, dtype=np.float32)
    for s, e in bounds:
        _, vis_f3_max[s:e] = _rolling_future_stats(vis_shock[s:e], horizon=3)
        _, face_f3_max[s:e] = _rolling_future_stats(face_ratio[s:e], horizon=3)
        _, cut_f3_max[s:e] = _rolling_future_stats(shot_cut[s:e], horizon=3)
        _, dark_f3_max[s:e] = _rolling_future_stats(dark_d[s:e], horizon=3)

    cols_dict["ctx_vis_shock_fut3_max"] = vis_f3_max
    cols_dict["ctx_face_ratio_fut3_max"] = face_f3_max
    cols_dict["ctx_shot_cut_fut3_max"] = cut_f3_max
    cols_dict["ctx_dark_deriv_fut3_max"] = dark_f3_max

    # Explicit audio-only spike risk: high model score when visual shock + face + cut are near zero
    vis_activity = np.clip(vis_f3_max / 1.5, 0.0, 1.0) + np.clip(face_f3_max * 10.0, 0.0, 1.0) + cut_f3_max
    no_vis_mask = np.clip(1.0 - vis_activity, 0.0, 1.0)
    cols_dict["audio_only_spike_risk"] = gbdt_ev * no_vis_mask
    cols_dict["music_fp_risk"] = gbdt_ev * cols_dict["ctx_yamnet_music"]

    feat_names = list(cols_dict.keys())
    X = np.stack([cols_dict[k] for k in feat_names], axis=1).astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite values in M4_Ensemble meta feature matrix")
    return X, feat_names
