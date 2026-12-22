"""SnapGuard M4 추론에 사용하는 학습 시점의 피처 정의와 연산."""
from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
SR: int = 22050
FRAME_INTERVAL_SEC: float = 0.5
SAMPLES_PER_FRAME: int = int(SR * FRAME_INTERVAL_SEC)  # 11,025 samples
N_FFT: int = 2048
HOP_LENGTH: int = 512
NOISE_GATE_RMS: float = 0.005
VIDEO_WIDTH: int = 160
VIDEO_HEIGHT: int = 90
BLOCK_SIZE: int = 8
SEARCH_RANGE: int = 4
BLOCK_SAD_THRESHOLD: float = 0.32
GRID_ROWS: int = (VIDEO_HEIGHT - 2 * SEARCH_RANGE) // BLOCK_SIZE  # 10 rows (80 px)
GRID_COLS: int = (VIDEO_WIDTH - 2 * SEARCH_RANGE) // BLOCK_SIZE   # 19 cols (152 px)
HANN_WINDOW: np.ndarray = 0.5 * (
    1.0 - np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT)
)
STFT_STARTS: np.ndarray = np.arange(
    0, SAMPLES_PER_FRAME - N_FFT + 1, HOP_LENGTH, dtype=np.int64
)  # 18 frames per 0.5s window
STFT_INDICES: np.ndarray = STFT_STARTS[:, None] + np.arange(N_FFT, dtype=np.int64)[None, :]
FREQS: np.ndarray = np.fft.rfftfreq(N_FFT, d=1.0 / SR)
SUB_BASS_MASK: np.ndarray = (FREQS >= 20.0) & (FREQS <= 50.0)
BASS_PUNCH_MASK: np.ndarray = (FREQS >= 80.0) & (FREQS <= 120.0)
HF_SCREAM_MASK: np.ndarray = (FREQS >= 2000.0) & (FREQS <= 5000.0)
SEARCH_OFFSETS: List[Tuple[int, int, float]] = sorted(
    [
        (dy, dx, math.sqrt(dy * dy + dx * dx))
        for dy in range(-SEARCH_RANGE, SEARCH_RANGE + 1)
        for dx in range(-SEARCH_RANGE, SEARCH_RANGE + 1)
    ],
    key=lambda item: (item[2], item[0], item[1]),
)


def compute_single_scale_block_flow(
    prev_gray: np.ndarray, curr_gray: np.ndarray
) -> float:
    """
    Compute mean optical flow magnitude via single-scale 8x8 block matching
    with +/-4 px search range on 160x90 grayscale frames (JS/WASM portable).
    """
    y_start = SEARCH_RANGE
    y_end = SEARCH_RANGE + GRID_ROWS * BLOCK_SIZE
    x_start = SEARCH_RANGE
    x_end = SEARCH_RANGE + GRID_COLS * BLOCK_SIZE

    curr_blocks = curr_gray[y_start:y_end, x_start:x_end].reshape(
        GRID_ROWS, BLOCK_SIZE, GRID_COLS, BLOCK_SIZE
    )

    prev_blocks_0 = prev_gray[y_start:y_end, x_start:x_end].reshape(
        GRID_ROWS, BLOCK_SIZE, GRID_COLS, BLOCK_SIZE
    )
    sad_zero = np.sum(np.abs(curr_blocks - prev_blocks_0), axis=(1, 3))
    best_sad = sad_zero - BLOCK_SAD_THRESHOLD
    best_mag = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)

    for dy, dx, mag in SEARCH_OFFSETS[1:]:
        prev_patch = prev_gray[
            y_start + dy : y_end + dy, x_start + dx : x_end + dx
        ].reshape(GRID_ROWS, BLOCK_SIZE, GRID_COLS, BLOCK_SIZE)
        sad = np.sum(np.abs(curr_blocks - prev_patch), axis=(1, 3))
        better = sad < (best_sad - 1e-9)
        if np.any(better):
            best_sad[better] = sad[better]
            best_mag[better] = mag

    return float(np.mean(best_mag))


def compute_audio_frame_features(
    chunk: np.ndarray, prev_spec_norm: Optional[np.ndarray]
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Compute single 0.5s audio frame spectral and amplitude features using
    unwindowed subframe max RMS, Hann Window + pure rfft power spectrum,
    half-wave L2 spectral flux, and spectral flatness.
    """
    raw_frames = chunk[STFT_INDICES]
    subframe_rms = np.sqrt(np.mean(raw_frames * raw_frames, axis=1))
    rms = float(np.max(subframe_rms))

    frames = raw_frames * HANN_WINDOW[None, :]
    spectrum = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = (np.abs(spectrum) ** 2) / N_FFT
    power_mean = np.mean(power, axis=0)
    mag_spec = np.sqrt(power_mean)

    sub_total = np.sum(power, axis=1)
    sub_bass_e = np.sum(power[:, SUB_BASS_MASK], axis=1)
    hf_e = np.sum(power[:, HF_SCREAM_MASK], axis=1)
    valid_sub = (subframe_rms >= NOISE_GATE_RMS) & (sub_total > 0.0)
    sub_bass_ratios = np.where(valid_sub, sub_bass_e / (sub_total + 1e-12), 0.0)
    hf_ratios = np.where(valid_sub, hf_e / (sub_total + 1e-12), 0.0)
    sub_bass_ratio = float(np.mean(sub_bass_ratios))
    hf_ratio = float(np.mean(hf_ratios))

    bass_punch = float(np.sqrt(np.max(np.mean(power[:, BASS_PUNCH_MASK], axis=1))))
    hf_scream = float(np.sqrt(np.max(np.mean(power[:, HF_SCREAM_MASK], axis=1))))
    spectral_flatness = float(
        np.exp(np.mean(np.log(power_mean + 1e-12))) / (np.mean(power_mean) + 1e-8)
    )

    mag_norm_denom = float(np.linalg.norm(mag_spec))
    if rms >= NOISE_GATE_RMS and mag_norm_denom > 0.0:
        spec_norm = mag_spec / (mag_norm_denom + 1e-12)
    else:
        spec_norm = np.zeros_like(mag_spec)

    if prev_spec_norm is None:
        spectral_flux = 0.0
    else:
        pos_diff = np.maximum(0.0, spec_norm - prev_spec_norm)
        spectral_flux = float(np.linalg.norm(pos_diff))

    mag_sum = float(np.sum(mag_spec))
    if rms >= NOISE_GATE_RMS and mag_sum > 0.0:
        centroid = float(np.sum(FREQS * mag_spec) / (mag_sum + 1e-12)) / (SR / 2.0)
    else:
        centroid = 0.0

    feats = {
        "rms": rms,
        "sub_bass_ratio": sub_bass_ratio,
        "bass_punch": bass_punch,
        "hf_scream": hf_scream,
        "hf_ratio": hf_ratio,
        "spectral_flux": spectral_flux,
        "spectral_flatness": spectral_flatness,
        "centroid": centroid,
    }
    return feats, spec_norm
