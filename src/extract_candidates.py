"""
Step 1: Feature-Based Candidate Extractor + 10s Temporary Clip Slicer (Zero-Storage).

Uses pre-extracted 2 FPS (0.5s) 18D feature CSVs in `data/features/yt_*.csv` to find
simultaneous Audio + Visual spike intersections within +-0.5s, applies 3.0s NMS,
and slices only [-5.0s, +5.0s] (10s) clips at 10fps/480p+AAC into `temp_clips/`.
Full temporary video streams are deleted immediately after slicing each video.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import download_youtube_stream, get_ffmpeg_executable  # noqa: E402

DEFAULT_SAMPLE_VIDEOS = ["yt_-712lIK9DE8", "yt_4_8K13uZmSI", "yt_8dV0y81l7p0"]
DEFAULT_EXCLUDED_VIDEOS = {"yt_Bg8K6FuxTio"}


def detect_candidates_from_features(
    feat_df: pd.DataFrame,
    nms_sec: float = 6.0,
    max_per_video: int = 15,
) -> List[Dict[str, float]]:
    """
    Detect simultaneous Audio + Visual spike candidates from a 0.5s 18D feature DataFrame.

    Returns a list of candidate dicts sorted chronologically by `timestamp_sec`.
    """
    if feat_df.empty:
        return []

    df = feat_df.sort_values("timestamp_sec").reset_index(drop=True)

    # Audio spike: captures sudden surge/ewma jump, high-freq scream, or loud sustain+hf onset
    audio_spike = (
        (df["rms_surge"] >= 0.08)
        | (df["ewma_diff_rms"] >= 0.05)
        | (df["hf_scream"] >= 0.08)
        | ((df["rms"] >= 0.28) & (df["hf_scream"] >= 0.05))
    )

    # Visual spike within +-0.5s (3-frame centered window on 0.5s grid)
    vis_raw = (
        (df["visual_shock"] >= 0.025)
        | (df["ewma_diff_flow"] >= 0.30)
        | (df["flow_mag"] >= 2.0)
    )
    vis_within_05s = (
        vis_raw.astype(int).rolling(window=3, center=True, min_periods=1).max() > 0
    )

    cand_mask = audio_spike & vis_within_05s
    if not cand_mask.any():
        return []

    # Composite intensity score for NMS ranking
    score = (
        df["rms"].clip(lower=0.0) * 2.5
        + df["rms_surge"].clip(lower=0.0) * 3.5
        + df["ewma_diff_rms"].clip(lower=0.0) * 4.0
        + df["hf_scream"].clip(lower=0.0) * 5.0
        + df["bass_punch"].clip(lower=0.0) * 0.3
        + df["visual_shock"].clip(lower=0.0) * 3.0
        + df["ewma_diff_flow"].clip(lower=0.0) * 0.3
    )

    cand_indices = np.where(cand_mask.to_numpy())[0]
    ranked = sorted(cand_indices, key=lambda idx: float(score.iloc[idx]), reverse=True)

    selected_indices: List[int] = []
    for idx in ranked:
        t = float(df.loc[idx, "timestamp_sec"])
        if any(abs(t - float(df.loc[s, "timestamp_sec"])) <= nms_sec for s in selected_indices):
            continue
        selected_indices.append(int(idx))
        if len(selected_indices) >= max_per_video:
            break

    selected_indices.sort(key=lambda idx: float(df.loc[idx, "timestamp_sec"]))
    results: List[Dict[str, float]] = []
    for idx in selected_indices:
        row = df.iloc[idx]
        results.append(
            {
                "timestamp_sec": float(row["timestamp_sec"]),
                "score": round(float(score.iloc[idx]), 4),
                "rms": round(float(row["rms"]), 4),
                "rms_surge": round(float(row["rms_surge"]), 4),
                "ewma_diff_rms": round(float(row["ewma_diff_rms"]), 4),
                "hf_scream": round(float(row["hf_scream"]), 4),
                "visual_shock": round(float(row["visual_shock"]), 4),
                "flow_mag": round(float(row["flow_mag"]), 4),
            }
        )
    return results


def download_temp_stream(url: str, video_id: str, temp_dir: Path, ffmpeg_bin: str) -> Path:
    """Download <=480p temporary MP4 stream for slicing 10s clips."""
    path, _ = download_youtube_stream(url, video_id, temp_dir, ffmpeg_bin=ffmpeg_bin)
    return Path(path)


def slice_10s_clip(
    raw_media: Path,
    out_clip: Path,
    start_sec: float,
    duration_sec: float,
    ffmpeg_bin: str,
) -> None:
    """Slice a 10s 10fps <=480p MP4 clip with AAC audio."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-i",
        str(raw_media),
        "-t",
        f"{duration_sec:.3f}",
        "-vf",
        "fps=10,scale=-2:min(480\\,ih)",
        "-c:v",
        "libx264",
        "-crf",
        "28",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "64k",
        "-ac",
        "1",
        str(out_clip),
    ]
    subprocess.run(cmd, check=True)


def run_extract_candidates(
    meta_csv: Path,
    features_dir: Path,
    temp_clips_dir: Path,
    meta_out: Path,
    video_ids: Optional[List[str]] = None,
    nms_sec: float = 6.0,
    max_per_video: int = 15,
    clip_half_window: float = 5.0,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    meta_df = pd.read_csv(meta_csv)
    meta_df = meta_df[~meta_df["video_id"].isin(DEFAULT_EXCLUDED_VIDEOS)]
    if video_ids:
        target_set = set(video_ids)
        meta_df = meta_df[meta_df["video_id"].isin(target_set)]
    meta_df = meta_df.sort_values("video_id").reset_index(drop=True)

    intro_outro_path = meta_csv.parent / "intro_outro_excluded_49.json"
    if not intro_outro_path.exists():
        intro_outro_path = meta_csv.parent / "human_labels" / "intro_outro_excluded_49.json"
    io_map = (
        json.loads(intro_outro_path.read_text(encoding="utf-8"))
        if intro_outro_path.exists()
        else {}
    )

    if not dry_run:
        temp_clips_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = get_ffmpeg_executable()

    all_candidates: List[Dict[str, object]] = []
    failed_videos: List[Dict[str, str]] = []

    for v_idx, row in enumerate(meta_df.itertuples(), start=1):
        vid = str(row.video_id)
        feat_path = features_dir / f"{vid}.csv"
        if not feat_path.exists():
            print(f"[WARN] Missing feature CSV for {vid}, skipping.")
            continue

        fdf = pd.read_csv(feat_path)
        cands = detect_candidates_from_features(
            fdf, nms_sec=nms_sec, max_per_video=max_per_video
        )
        print(
            f"[{v_idx}/{len(meta_df)}] {vid}: {len(cands)} candidate(s) detected "
            f"(duration={row.duration_sec}s)"
        )

        if not cands:
            continue

        if dry_run:
            for c_idx, c in enumerate(cands, start=1):
                center = c["timestamp_sec"]
                start_sec = max(0.0, round(center - clip_half_window, 2))
                end_sec = min(float(row.duration_sec), round(center + clip_half_window, 2))
                all_candidates.append(
                    {
                        "video_id": vid,
                        "title": row.title,
                        "source_url": row.source_url,
                        "duration_sec": float(row.duration_sec),
                        "candidate_idx": c_idx,
                        "candidate_center_sec": center,
                        "clip_start_sec": start_sec,
                        "clip_end_sec": end_sec,
                        "clip_duration_sec": round(end_sec - start_sec, 2),
                        "clip_path": str(
                            temp_clips_dir / f"{vid}_c{c_idx:02d}_{int(start_sec)}s.mp4"
                        ),
                        "known_intro_outro": io_map.get(vid, []),
                        **c,
                    }
                )
            continue

        tmp_dl_dir = Path(tempfile.mkdtemp(prefix=f"cand_{vid}_"))
        try:
            raw_media = download_temp_stream(str(row.source_url), vid, tmp_dl_dir, ffmpeg_bin)
            for c_idx, c in enumerate(cands, start=1):
                center = c["timestamp_sec"]
                start_sec = max(0.0, round(center - clip_half_window, 2))
                end_sec = min(float(row.duration_sec), round(center + clip_half_window, 2))
                clip_dur = max(1.0, round(end_sec - start_sec, 2))
                out_clip = temp_clips_dir / f"{vid}_c{c_idx:02d}_{int(start_sec)}s.mp4"
                slice_10s_clip(raw_media, out_clip, start_sec, clip_dur, ffmpeg_bin)
                all_candidates.append(
                    {
                        "video_id": vid,
                        "title": row.title,
                        "source_url": row.source_url,
                        "duration_sec": float(row.duration_sec),
                        "candidate_idx": c_idx,
                        "candidate_center_sec": center,
                        "clip_start_sec": start_sec,
                        "clip_end_sec": end_sec,
                        "clip_duration_sec": clip_dur,
                        "clip_path": str(out_clip),
                        "known_intro_outro": io_map.get(vid, []),
                        **c,
                    }
                )
        except Exception as exc:
            failed_videos.append({"video_id": vid, "error": str(exc)})
            print(f"  [ERROR] {vid}: {exc}", file=sys.stderr)
        finally:
            shutil.rmtree(tmp_dl_dir, ignore_errors=True)

    payload = {
        "total_videos_scanned": len(meta_df),
        "total_candidates": len(all_candidates),
        "dry_run": dry_run,
        "failed_videos": failed_videos,
        "candidates": all_candidates,
    }
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_candidates)} candidates -> {meta_out}")
    return all_candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract 10s multimodal candidate clips from precomputed 18D features."
    )
    parser.add_argument("--meta-csv", type=Path, default=Path("data/meta_summation.csv"))
    parser.add_argument("--features-dir", type=Path, default=Path("data/features"))
    parser.add_argument("--temp-clips-dir", type=Path, default=Path("temp_clips"))
    parser.add_argument("--meta-out", type=Path, default=Path("temp_clips/candidates_meta.json"))
    parser.add_argument(
        "--video-ids",
        nargs="+",
        default=None,
        help="Specific video_ids to process. Omit unless --all is passed (defaults to 3 sample videos).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all 250 videos in meta_summation.csv (excluding yt_Bg8K6FuxTio).",
    )
    parser.add_argument("--nms-sec", type=float, default=6.0)
    parser.add_argument("--max-per-video", type=int, default=15)
    parser.add_argument("--dry-run", action="store_true", help="Detect candidates without downloading clips.")
    args = parser.parse_args()

    target_ids = None if args.all else (args.video_ids or DEFAULT_SAMPLE_VIDEOS)
    run_extract_candidates(
        meta_csv=args.meta_csv,
        features_dir=args.features_dir,
        temp_clips_dir=args.temp_clips_dir,
        meta_out=args.meta_out,
        video_ids=target_ids,
        nms_sec=args.nms_sec,
        max_per_video=args.max_per_video,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
