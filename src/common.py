"""Shared schemas, constants, media helpers, and causal feature utilities for SnapGuard."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import imageio_ffmpeg
import numpy as np
import pandas as pd

# ==============================================================================
# Schemas & Column Lists
# ==============================================================================
META_IDS: List[str] = ["video_id", "timestamp_sec"]

BASE_AUDIO_COLS: List[str] = [
    "rms",
    "rms_surge",
    "rms_deriv",
    "attack_accel",
    "sub_bass_ratio",
    "bass_punch",
    "hf_scream",
    "hf_ratio",
    "spectral_flux",
    "spectral_flatness",
    "centroid_slope",
    "ewma_diff_rms",
]

BASE_VIDEO_COLS: List[str] = [
    "flow_mag",
    "flow_deriv",
    "visual_shock",
    "darkness",
    "darkness_deriv",
    "ewma_diff_flow",
]

ORIG_18D: List[str] = BASE_AUDIO_COLS + BASE_VIDEO_COLS

LEVEL1_15D: List[str] = [
    "abs_darkness_deriv",
    "abs_flow_deriv",
    "av_shock_prod",
    "av_ewma_prod",
    "av_flash_scream",
    "silence_duration_sec",
    "centroid_riser_3s",
    "centroid_riser_5s",
    "sub_bass_sustained_3s",
    "pre_rms_mean_3s",
    "pre_vshock_mean_3s",
    "pre_darkness_mean_3s",
    "contrast_rms",
    "contrast_hf",
    "contrast_vshock",
]

NEW_9D: List[str] = [
    "relative_progress",
    "log_video_duration",
    "is_intro_15s",
    "is_outro_20s",
    "time_since_last_shock_peak",
    "av_desync_aud_lead",
    "av_desync_vis_lead",
    "av_simultaneous_ratio",
    "av_corr_5s",
]

TARGETS: List[str] = [
    "is_jumpscare",
    "is_jumpscare_onset",
    "is_jumpscare_post",
    "is_jumpscare_event",
]

LOG1P_SKEW_COLS: List[str] = [
    "rms_surge",
    "hf_scream",
    "bass_punch",
    "visual_shock",
    "hf_ratio",
    "spectral_flatness",
    "contrast_rms",
    "contrast_hf",
    "contrast_vshock",
    "silence_duration_sec",
    "av_flash_scream",
    "av_desync_aud_lead",
    "av_desync_vis_lead",
    "time_since_last_shock_peak",
]

FEATURE_COLUMNS: List[str] = META_IDS + ORIG_18D

META_COLUMNS: List[str] = [
    "video_id",
    "genre",
    "domain_type",
    "license_type",
    "title",
    "duration_sec",
    "source_url",
    "collected_by",
]

LABEL_COLUMNS: List[str] = [
    "video_id",
    "source_url",
    "deeplink_url",
    "timestamp_sec",
    "label_type",
    "annotator_1",
    "annotator_2",
    "annotator_3",
    "final_label",
]

# ==============================================================================
# Filtering & Zero-Storage Rules
# ==============================================================================
EXCLUDED_KEYWORDS: List[str] = [
    "slow burn",
    "psychological",
    "liminal space",
    "analog horror",
    "ambience",
    "asmr",
    "trailer",
    "teaser",
    "compilation",
    "supercut",
    "full season",
    "all episodes",
    "top 10",
    "all jumpscares",
    "horror drama",
    "behind the scenes",
    "explained",
    "reaction",
    "gameplay",
    "walkthrough",
    "let's play",
    "comedy",
    "parody",
    "fright hype",
    "crypt tv culture",
    "coming soon",
    "funny",
    "sci-fi action",
    "sci fi action",
    "filmmaking",
]

FORBIDDEN_MEDIA_EXTS = {
    ".mp4",
    ".mkv",
    ".webm",
    ".avi",
    ".mov",
    ".flv",
    ".wav",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
    ".flac",
}

VIDEO_ID_RE = re.compile(r"^yt_[A-Za-z0-9_-]{11}$")
YOUTUBE_ID_PATTERN = re.compile(
    r"(?:v=|youtu\.be/|youtube\.com/shorts/|youtube\.com/embed/)([A-Za-z0-9_-]{11})"
)


def find_excluded_keyword(title: str, description: str = "") -> Optional[str]:
    """Return the first matched excluded keyword in title or description, if any."""
    haystack = f"{title}\n{description}".lower()
    for kw in EXCLUDED_KEYWORDS:
        if kw in haystack:
            return kw
    return None


def extract_youtube_id(url: str) -> str:
    """Extract the 11-character YouTube video ID from a URL."""
    match = YOUTUBE_ID_PATTERN.search(url.strip())
    if not match:
        raise ValueError(f"Could not extract 11-char YouTube video ID from URL: {url}")
    return match.group(1)


def get_ffmpeg_executable() -> str:
    """Return available ffmpeg binary path (system PATH or imageio-ffmpeg)."""
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def download_youtube_stream(
    url: str,
    file_stem: str,
    temp_dir: Path | str,
    ffmpeg_bin: Optional[str] = None,
) -> Tuple[str, Dict[str, object]]:
    """Download a temporary <=480p MP4 YouTube stream into `temp_dir` and return (path, meta)."""
    import yt_dlp

    temp_dir_str = str(temp_dir)
    ff_bin = ffmpeg_bin or get_ffmpeg_executable()
    outtmpl = os.path.join(temp_dir_str, f"{file_stem}.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[height<=480]+bestaudio/best[height<=480]/best",
        "outtmpl": outtmpl,
        "merge_output_format": "mp4",
        "ffmpeg_location": ff_bin,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "retries": 3,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)
        if not os.path.exists(downloaded_path):
            base, _ = os.path.splitext(downloaded_path)
            candidate_mp4 = f"{base}.mp4"
            if os.path.exists(candidate_mp4):
                downloaded_path = candidate_mp4
            else:
                files = [
                    os.path.join(temp_dir_str, f)
                    for f in os.listdir(temp_dir_str)
                    if f.startswith(file_stem)
                ]
                if not files:
                    raise FileNotFoundError(
                        f"Downloaded temp stream not found for {file_stem}"
                    )
                downloaded_path = files[0]

    yt_id = str(info.get("id") or file_stem.removeprefix("yt_"))
    license_str = str(info.get("license") or "").lower()
    meta: Dict[str, object] = {
        "title": str(info.get("title") or "").replace("\n", " ").strip(),
        "description": str(info.get("description") or ""),
        "duration_sec": float(info.get("duration") or 0.0),
        "license_type": "cc" if "creative commons" in license_str else "standard",
        "source_url": f"https://www.youtube.com/watch?v={yt_id}",
    }
    return downloaded_path, meta


# ==============================================================================
# Shared Causal Level-1 Feature Builders & Integrity Checks
# ==============================================================================
def add_level1_interactions(work: pd.DataFrame) -> None:
    """Add non-linear magnitude and cross-modal simultaneous shock features in-place."""
    work["abs_darkness_deriv"] = work["darkness_deriv"].abs()
    work["abs_flow_deriv"] = work["flow_deriv"].abs()
    work["av_shock_prod"] = np.log1p(work["rms_surge"].clip(lower=0)) * np.log1p(
        work["visual_shock"].clip(lower=0)
    )
    work["av_ewma_prod"] = work["ewma_diff_rms"].clip(lower=0) * work["ewma_diff_flow"].clip(
        lower=0
    )
    work["av_flash_scream"] = work["hf_scream"] * work["abs_darkness_deriv"]


def add_pre_silence_contrast(
    work: pd.DataFrame,
    grouped: pd.core.groupby.DataFrameGroupBy,
    *,
    mean_suffix: str = "_mean_3s",
    eps: float = 1e-4,
) -> None:
    """Add strictly causal [-3.0s, -0.5s] pre-silence means and contrast ratios in-place."""
    pre_rms = grouped["rms"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0.0)
    pre_hf = grouped["hf_scream"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0.0)
    pre_vshock = grouped["visual_shock"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0.0)
    pre_dark = grouped["darkness"].transform(lambda s: s.shift(1).rolling(6, min_periods=1).mean()).fillna(0.0)

    work[f"pre_rms{mean_suffix}"] = pre_rms
    work[f"pre_vshock{mean_suffix}"] = pre_vshock
    work[f"pre_darkness{mean_suffix}"] = pre_dark
    work["contrast_rms"] = (work["rms"] / (pre_rms + eps)).clip(upper=50.0)
    work["contrast_hf"] = (work["hf_scream"] / (pre_hf + eps)).clip(upper=50.0)
    work["contrast_vshock"] = (work["visual_shock"] / (pre_vshock + eps)).clip(upper=50.0)


def verify_dataframe_integrity(
    df: pd.DataFrame,
    numeric_cols: Optional[Iterable[str]] = None,
) -> Tuple[int, int]:
    """Raise ValueError if `df` contains any NaN or Inf; return (0, 0) on success."""
    nan_cnt = int(df.isna().sum().sum())
    cols = (
        list(numeric_cols)
        if numeric_cols is not None
        else list(df.select_dtypes(include=[np.number]).columns)
    )
    inf_cnt = int(np.isinf(df[cols].to_numpy(dtype=np.float64)).sum()) if cols else 0
    if nan_cnt > 0 or inf_cnt > 0:
        raise ValueError(f"Integrity check failed: NaN={nan_cnt}, Inf={inf_cnt}")
    return nan_cnt, inf_cnt
