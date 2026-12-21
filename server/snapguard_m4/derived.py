"""18D 기본 피처 → 학습 CSV(trainGPU_v2.csv)의 42D로 가는 파생 피처 24개.

민재 원본 코드를 그대로 옮겼다 (2026-11-30 받은 전체 압축본 new_version/src):
- 15개 (abs_*, av_shock/ewma/flash, silence, centroid_riser, sub_bass, pre_*, contrast_*): build_causal_features.py
- 9개 (relative_progress … av_corr_5s): build_meta_desync_features.py
  (build_trainGPU_v2.py 는 학습 CSV 를 만든 코드가 아님. 식이 다르고 샘플 CSV 와 안 맞음)
av_desync_* 는 다음 틱(t+0.5) 값을 쓴다. 엔진이 1틱 늦게 계산하는 이유.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


DERIVED_COLS = [
    "silence_duration_sec", "centroid_riser_3s", "centroid_riser_5s", "sub_bass_sustained_3s",
    "pre_rms_mean_3s", "contrast_rms", "contrast_hf",
    "abs_darkness_deriv", "abs_flow_deriv", "pre_vshock_mean_3s", "pre_darkness_mean_3s", "contrast_vshock",
    "av_shock_prod", "av_ewma_prod", "av_flash_scream", "relative_progress", "log_video_duration",
    "is_intro_15s", "is_outro_20s", "time_since_last_shock_peak",
    "av_desync_aud_lead", "av_desync_vis_lead", "av_simultaneous_ratio", "av_corr_5s",
]


def _pre_mean(s: pd.Series, n: int) -> pd.Series:
    """직전 n틱 평균 (현재 틱 제외). 첫 틱은 0. """
    return s.shift(1).rolling(n, min_periods=1).mean().fillna(0.0)


def _contrast(x: pd.Series, pre: pd.Series) -> pd.Series:
    """x / (직전 3초 평균 + 1e-4), 0~50"""
    return (x / (pre + 1e-4)).clip(0.0, 50.0)


def add_derived(df: pd.DataFrame, duration: Optional[float]) -> pd.DataFrame:
    """df: 한 영상의 0.5초 틱들 (timestamp_sec + 18D). 같은 영상 처음부터의 기록이어야 한다."""
    out = df.copy()
    t = out["timestamp_sec"].to_numpy(dtype=np.float64)
    rms = out["rms"]
    L = np.log1p

    # 연속 무음 시간: rms < 0.025 가 이어지면 0.5초씩 (build_causal_features.compute_silence_duration)
    sil = np.zeros(len(out))
    streak = 0.0
    for i, v in enumerate(rms.to_numpy(dtype=np.float64)):
        streak = streak + 0.5 if v < 0.025 else 0.0
        sil[i] = streak
    out["silence_duration_sec"] = sil
    out["centroid_riser_3s"] = out["centroid_slope"].rolling(6, min_periods=1).sum()
    out["centroid_riser_5s"] = out["centroid_slope"].rolling(10, min_periods=1).sum()
    out["sub_bass_sustained_3s"] = out["sub_bass_ratio"].rolling(6, min_periods=1).mean()
    out["pre_rms_mean_3s"] = _pre_mean(rms, 6)
    out["contrast_rms"] = _contrast(rms, out["pre_rms_mean_3s"])
    out["contrast_hf"] = _contrast(out["hf_scream"], _pre_mean(out["hf_scream"], 6))

    # 영상
    out["abs_darkness_deriv"] = out["darkness_deriv"].abs()
    out["abs_flow_deriv"] = out["flow_deriv"].abs()
    out["pre_vshock_mean_3s"] = _pre_mean(out["visual_shock"], 6)
    out["pre_darkness_mean_3s"] = _pre_mean(out["darkness"], 6)
    out["contrast_vshock"] = _contrast(out["visual_shock"], out["pre_vshock_mean_3s"])

    # 교차·메타
    out["av_shock_prod"] = L(out["rms_surge"]) * L(out["visual_shock"])
    out["av_ewma_prod"] = out["ewma_diff_rms"].clip(lower=0.0) * out["ewma_diff_flow"].clip(lower=0.0)
    out["av_flash_scream"] = out["hf_scream"] * out["abs_darkness_deriv"]
    dur = float(duration) if duration and duration > 0 else float(t[-1] + 0.5 if len(t) else 1.0)
    out["relative_progress"] = np.clip(t / max(dur, 1.0), 0.0, 1.0)
    out["log_video_duration"] = np.log1p(dur)
    out["is_intro_15s"] = (t <= 15.0).astype(np.float64)
    out["is_outro_20s"] = ((dur - t) <= 20.0).astype(np.float64)
    out["time_since_last_shock_peak"] = shock_peak_elapsed(t, out["rms_surge"].to_numpy(np.float64), out["visual_shock"].to_numpy(np.float64))

    # A/V 비동기: 다음 틱 값 (학습 때 +0.5초 선행 버퍼로 허용)
    nxt_dark = out["abs_darkness_deriv"].shift(-1).fillna(0.0)
    nxt_surge = out["rms_surge"].shift(-1).fillna(0.0)
    out["av_desync_aud_lead"] = out["rms_surge"] * nxt_dark
    out["av_desync_vis_lead"] = out["abs_darkness_deriv"] * nxt_surge
    out["av_simultaneous_ratio"] = L(np.maximum(out["rms_surge"], 0)) / (L(np.maximum(out["visual_shock"], 0)) + 0.1)
    out["av_corr_5s"] = out["rms_deriv"].rolling(10).corr(out["abs_darkness_deriv"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out


def shock_peak_elapsed(ts: np.ndarray, rms_surge: np.ndarray, vshock: np.ndarray) -> np.ndarray:
    """마지막 충격 피크 이후 초 (최대 60). build_meta_desync_features.shock_peak_elapsed 와 같음"""
    comb = pd.Series(rms_surge + vshock)
    base = comb.shift(1).rolling(60, min_periods=5).mean().fillna(0.0).to_numpy()
    sd = comb.shift(1).rolling(60, min_periods=5).std().fillna(0.0).to_numpy()
    is_peak = comb.to_numpy() > np.maximum(0.15, base + 2.0 * sd)
    out = np.full(len(ts), 60.0, dtype=np.float64)
    last = None
    for i in range(len(ts)):
        if is_peak[i]:
            last = ts[i]
        if last is not None:
            out[i] = min(60.0, float(ts[i] - last))
    return out
