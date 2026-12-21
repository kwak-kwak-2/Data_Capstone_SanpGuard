"""
Western Horror Jumpscare Feature Extractor (Zero-Storage, JS/WASM Compatible).

Extracts 2 FPS (0.5s interval) 18-dimensional physical audio/video features
from YouTube URLs into `data/features/yt_{video_id}.csv` and records metadata
into `data/meta_{collected_by}.csv`, immediately deleting temporary media files
via `os.remove()`.

All DSP and optical flow computations avoid black-box libraries (no librosa,
no OpenCV optical flow) and use pure Hann + FFT power spectra and single-scale
block matching on 160x90 grayscale frames so browser JS/WASM implementations
reproduce values within 1e-4.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    EXCLUDED_KEYWORDS,
    FEATURE_COLUMNS,
    META_COLUMNS,
    YOUTUBE_ID_PATTERN,
    download_youtube_stream,
    extract_youtube_id,
    find_excluded_keyword,
    get_ffmpeg_executable,
    verify_dataframe_integrity,
)

# ==============================================================================
# Fixed Signal Processing Constants (DO NOT MODIFY — Must Match JS/WASM Port)
# ==============================================================================
SR: int = 22050
FRAME_INTERVAL_SEC: float = 0.5
SAMPLES_PER_FRAME: int = int(SR * FRAME_INTERVAL_SEC)  # 11,025 samples
N_FFT: int = 2048
HOP_LENGTH: int = 512
NOISE_GATE_RMS: float = 0.005

VIDEO_WIDTH: int = 160
VIDEO_HEIGHT: int = 90
VIDEO_FPS: int = 2

# Single-scale block matching parameters on 160x90 grayscale
BLOCK_SIZE: int = 8
SEARCH_RANGE: int = 4
BLOCK_SAD_THRESHOLD: float = 0.32
GRID_ROWS: int = (VIDEO_HEIGHT - 2 * SEARCH_RANGE) // BLOCK_SIZE  # 10 rows (80 px)
GRID_COLS: int = (VIDEO_WIDTH - 2 * SEARCH_RANGE) // BLOCK_SIZE   # 19 cols (152 px)

# Precomputed audio constants
# Periodic Hann window: 0.5 * (1 - cos(2 * pi * n / N_FFT))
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

# Deterministic block-matching search order: sorted by displacement radius
# so (dy=0, dx=0) is always evaluated first and static/black regions give 0.0.
SEARCH_OFFSETS: List[Tuple[int, int, float]] = sorted(
    [
        (dy, dx, math.sqrt(dy * dy + dx * dx))
        for dy in range(-SEARCH_RANGE, SEARCH_RANGE + 1)
        for dx in range(-SEARCH_RANGE, SEARCH_RANGE + 1)
    ],
    key=lambda item: (item[2], item[0], item[1]),
)

# Note: FEATURE_COLUMNS, META_COLUMNS, EXCLUDED_KEYWORDS, YOUTUBE_ID_PATTERN,
# find_excluded_keyword, get_ffmpeg_executable, extract_youtube_id imported from common.py.


def decode_audio_pcm(media_path: str, ffmpeg_bin: str) -> np.ndarray:
    """Decode mono 22050 Hz float32 PCM audio stream via ffmpeg pipe."""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        media_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SR),
        "-f",
        "f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg audio decode failed for {media_path}: {err_msg}")
    if not proc.stdout:
        return np.zeros(0, dtype=np.float64)
    audio = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float64)
    return np.clip(audio, -1.0, 1.0)


def decode_video_gray(media_path: str, ffmpeg_bin: str) -> np.ndarray:
    """
    Decode 2 FPS 160x90 RGB frames via ffmpeg pipe and convert to BT.601
    grayscale normalized to [0.0, 1.0].
    """
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        media_path,
        "-an",
        "-vf",
        f"fps={VIDEO_FPS},scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:flags=bilinear",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg video decode failed for {media_path}: {err_msg}")

    frame_bytes = VIDEO_WIDTH * VIDEO_HEIGHT * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"No video frames decoded from {media_path}")

    usable_bytes = n_frames * frame_bytes
    rgb = np.frombuffer(proc.stdout[:usable_bytes], dtype=np.uint8).reshape(
        (n_frames, VIDEO_HEIGHT, VIDEO_WIDTH, 3)
    )
    gray = (
        0.299 * rgb[:, :, :, 0].astype(np.float64)
        + 0.587 * rgb[:, :, :, 1].astype(np.float64)
        + 0.114 * rgb[:, :, :, 2].astype(np.float64)
    ) / 255.0
    return gray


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


def extract_features_from_media(media_path: str, video_id: str) -> pd.DataFrame:
    """
    Extract the exact 20-column 2 FPS feature DataFrame from a media file
    without storing intermediate audio/video artifacts.
    """
    ffmpeg_bin = get_ffmpeg_executable()
    gray_frames = decode_video_gray(media_path, ffmpeg_bin)
    audio = decode_audio_pcm(media_path, ffmpeg_bin)

    n_frames = gray_frames.shape[0]
    required_samples = n_frames * SAMPLES_PER_FRAME
    if len(audio) < required_samples:
        padded = np.zeros(required_samples, dtype=np.float64)
        padded[: len(audio)] = audio
        audio = padded
    else:
        audio = audio[:required_samples]

    rows: List[Dict[str, object]] = []
    prev_spec_norm: Optional[np.ndarray] = None

    for idx in range(n_frames):
        timestamp_sec = round(idx * FRAME_INTERVAL_SEC, 1)
        audio_chunk = audio[idx * SAMPLES_PER_FRAME : (idx + 1) * SAMPLES_PER_FRAME]
        audio_feats, prev_spec_norm = compute_audio_frame_features(
            audio_chunk, prev_spec_norm
        )

        curr_gray = gray_frames[idx]
        darkness = 1.0 - float(np.mean(curr_gray))
        if idx == 0:
            flow_mag = 0.0
            visual_shock = 0.0
        else:
            prev_gray = gray_frames[idx - 1]
            flow_mag = compute_single_scale_block_flow(prev_gray, curr_gray)
            visual_shock = float(np.mean(np.abs(curr_gray - prev_gray)))

        rows.append(
            {
                "video_id": video_id,
                "timestamp_sec": timestamp_sec,
                "rms": audio_feats["rms"],
                "sub_bass_ratio": audio_feats["sub_bass_ratio"],
                "bass_punch": audio_feats["bass_punch"],
                "hf_scream": audio_feats["hf_scream"],
                "hf_ratio": audio_feats["hf_ratio"],
                "spectral_flux": audio_feats["spectral_flux"],
                "spectral_flatness": audio_feats["spectral_flatness"],
                "centroid": audio_feats["centroid"],
                "flow_mag": flow_mag,
                "visual_shock": visual_shock,
                "darkness": darkness,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("timestamp_sec", ascending=True).reset_index(drop=True)

    # Temporal derivatives, rolling post-silence surge, and dual-EWMA features
    df["rms_surge"] = (
        df["rms"] - df["rms"].shift(1).rolling(window=10, min_periods=1).mean()
    ).fillna(0.0).clip(lower=0.0)
    df["rms_deriv"] = df["rms"].diff().fillna(0.0)
    df["attack_accel"] = df["rms_deriv"].diff().fillna(0.0)
    valid_slope = (df["rms"] >= NOISE_GATE_RMS) & (
        df["rms"].shift(1, fill_value=0.0) >= NOISE_GATE_RMS
    )
    df["centroid_slope"] = np.where(valid_slope, df["centroid"].diff().fillna(0.0), 0.0)
    df["ewma_diff_rms"] = (
        df["rms"].ewm(alpha=0.60, adjust=False).mean()
        - df["rms"].ewm(alpha=0.15, adjust=False).mean()
    )

    df["flow_deriv"] = df["flow_mag"].diff().fillna(0.0)
    df["darkness_deriv"] = df["darkness"].diff().fillna(0.0)
    df["ewma_diff_flow"] = (
        df["flow_mag"].ewm(alpha=0.60, adjust=False).mean()
        - df["flow_mag"].ewm(alpha=0.15, adjust=False).mean()
    )

    df = df[FEATURE_COLUMNS]

    numeric_cols = [c for c in FEATURE_COLUMNS if c != "video_id"]
    verify_dataframe_integrity(df, numeric_cols)

    return df


def download_temp_youtube_stream(
    url: str, yt_id: str, temp_dir: str
) -> Tuple[str, Dict[str, object]]:
    """Download a temporary <=480p YouTube stream into `temp_dir` and return (path, meta)."""
    return download_youtube_stream(url, f"yt_{yt_id}", temp_dir)


def parse_urls_file(
    urls_path: Path, default_domain_type: str
) -> List[Tuple[str, str, Optional[str]]]:
    """
    Parse urls.txt containing one YouTube URL per line, or optional
    `url,domain_type[,license_type]` / tab-separated columns.
    """
    entries: List[Tuple[str, str, Optional[str]]] = []
    with urls_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "\t" in line:
                parts = [p.strip() for p in line.split("\t")]
            elif "," in line:
                parts = [p.strip() for p in line.split(",")]
            else:
                parts = [line]

            url = parts[0]
            domain_type = parts[1] if len(parts) > 1 and parts[1] else default_domain_type
            if domain_type not in {"short_film", "gameplay"}:
                raise ValueError(
                    f"Invalid domain_type '{domain_type}' at line {line_no} in {urls_path}"
                )
            license_override: Optional[str] = None
            if len(parts) > 2 and parts[2]:
                if parts[2] not in {"cc", "standard"}:
                    raise ValueError(
                        f"Invalid license_type '{parts[2]}' at line {line_no} in {urls_path}"
                    )
                license_override = parts[2]
            entries.append((url, domain_type, license_override))
    return entries


def remove_temp_artifacts(temp_dir: str) -> None:
    """Permanently delete every temporary media file via os.remove()."""
    if not os.path.isdir(temp_dir):
        return
    for entry in os.listdir(temp_dir):
        entry_path = os.path.join(temp_dir, entry)
        if os.path.isfile(entry_path) or os.path.islink(entry_path):
            os.remove(entry_path)
    try:
        os.rmdir(temp_dir)
    except OSError:
        pass


def process_urls(
    urls_path: Path,
    collected_by: str,
    data_dir: Path,
    default_domain_type: str = "short_film",
    strict_filter: bool = False,
    skip_existing: bool = False,
) -> int:
    """
    Download each URL into a temporary directory, extract 2 FPS 18D features,
    append metadata to `data/meta_{collected_by}.csv`, and immediately delete
    all temporary media files with `os.remove()`.
    """
    if not re.match(r"^[A-Za-z0-9_-]+$", collected_by):
        raise ValueError(
            "collected_by must contain only ASCII letters, digits, '_' or '-'."
        )

    features_dir = data_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / f"meta_{collected_by}.csv"

    existing_meta = (
        pd.read_csv(meta_path)
        if meta_path.exists()
        else pd.DataFrame(columns=META_COLUMNS)
    )
    meta_records: Dict[str, Dict[str, object]] = {
        str(row["video_id"]): row.to_dict() for _, row in existing_meta.iterrows()
    }

    entries = parse_urls_file(urls_path, default_domain_type)
    print(f"Loaded {len(entries)} URL(s) from {urls_path}")

    failed_ids: List[str] = []
    for idx, (url, domain_type, license_override) in enumerate(entries, start=1):
        yt_id = extract_youtube_id(url)
        video_id = f"yt_{yt_id}"
        feature_csv_path = features_dir / f"{video_id}.csv"
        if skip_existing and feature_csv_path.exists() and video_id in meta_records:
            print(f"[{idx}/{len(entries)}] Skipping {video_id} (already extracted).")
            continue

        temp_dir = tempfile.mkdtemp(prefix=f"tmp_{video_id}_")

        print(f"[{idx}/{len(entries)}] Processing {video_id} ({domain_type})...")
        try:
            temp_media_path, yt_meta = download_temp_youtube_stream(
                url, yt_id, temp_dir
            )
            duration_sec = float(yt_meta["duration_sec"])
            matched_kw = find_excluded_keyword(
                str(yt_meta["title"]), str(yt_meta["description"])
            )
            if matched_kw:
                msg = (
                    f"{video_id} matched excluded keyword '{matched_kw}' "
                    "(slow burn/psychological/trailer/compilation/etc.)."
                )
                if strict_filter:
                    print(f"  [SKIP] {msg}")
                    continue
                print(f"  [WARN] {msg}")

            if 0.0 < duration_sec < 180.0 or duration_sec > 1200.0:
                msg = (
                    f"{video_id} duration is {duration_sec:.1f}s "
                    "(expected 180s ~ 1200s short film <= 20 min)."
                )
                if strict_filter:
                    print(f"  [SKIP] {msg}")
                    continue
                print(
                    f"  [WARN] {msg} Ensure trailers/compilations/long videos are excluded."
                )

            feat_df = extract_features_from_media(temp_media_path, video_id)
            feat_df.to_csv(feature_csv_path, index=False)

            meta_records[video_id] = {
                "video_id": video_id,
                "genre": "western_horror",
                "domain_type": domain_type,
                "license_type": license_override or yt_meta["license_type"],
                "title": yt_meta["title"],
                "duration_sec": (
                    duration_sec
                    if duration_sec > 0
                    else float(len(feat_df) * FRAME_INTERVAL_SEC)
                ),
                "source_url": yt_meta["source_url"],
                "collected_by": collected_by,
            }
            print(
                f"  Saved {len(feat_df)} frames -> {feature_csv_path} "
                f"(temp media will be removed immediately)"
            )
            meta_df = pd.DataFrame(list(meta_records.values()))[META_COLUMNS]
            meta_df = meta_df.sort_values("video_id").reset_index(drop=True)
            meta_df.to_csv(meta_path, index=False)
        except Exception as exc:
            failed_ids.append(video_id)
            print(f"  [ERROR] Failed to process {video_id}: {exc}", file=sys.stderr)
        finally:
            remove_temp_artifacts(temp_dir)

    if meta_records:
        print(f"Updated collector metadata -> {meta_path} ({len(meta_records)} videos)")

    if failed_ids:
        print(f"Failed video_id(s): {failed_ids}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-storage YouTube Western Horror 18D feature extractor."
    )
    parser.add_argument(
        "--urls",
        type=Path,
        default=Path("docs/urls.txt"),
        help="Path to urls.txt (default: docs/urls.txt)",
    )
    parser.add_argument(
        "--collected-by",
        type=str,
        required=True,
        help="Collector identifier (ASCII, e.g., minjae). Writes data/meta_{collected_by}.csv",
    )
    parser.add_argument(
        "--domain-type",
        type=str,
        default="short_film",
        choices=["short_film", "gameplay"],
        help="Default domain_type when not specified per-line in urls.txt",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data directory (default: data)",
    )
    parser.add_argument(
        "--strict-filter",
        action="store_true",
        help="Skip videos outside 180s~1200s or containing excluded keywords (slow burn, trailer, etc.)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip videos that already have a feature CSV and metadata row.",
    )
    args = parser.parse_args()

    exit_code = process_urls(
        urls_path=args.urls,
        collected_by=args.collected_by,
        data_dir=args.data_dir,
        default_domain_type=args.domain_type,
        strict_filter=args.strict_filter,
        skip_existing=args.skip_existing,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
