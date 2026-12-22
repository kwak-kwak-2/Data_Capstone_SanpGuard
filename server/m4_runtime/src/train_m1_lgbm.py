"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
from typing import Tuple
import numpy as np
import pandas as pd
MAX_FUTURE_STEPS = 8  # 4.0s at 2 FPS (strict buffer B limit)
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))
