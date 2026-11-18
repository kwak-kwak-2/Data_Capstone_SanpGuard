"""
Dataset Merger & Validator for Western Horror Jumpscare Corpus.

1. Merges per-member `data/meta_*.csv` -> `data/videos_meta.csv`
2. Merges per-member `data/labels_*.csv` -> `data/labels_master.csv`,
   enforcing 2-of-3 consensus (`final_label`) and computing Fleiss' Kappa.
3. Validates all `data/features/yt_*.csv` files against the exact 20-column
   schema, ascending 0.5s timestamps, absence of NaN/inf, and Zero-Storage
   compliance (no raw audio/video files in `data/`).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS: List[str] = [
    "video_id",
    "timestamp_sec",
    "rms",
    "rms_drop",
    "rms_deriv",
    "attack_accel",
    "sub_bass_ratio",
    "bass_punch",
    "hf_scream",
    "hf_ratio",
    "spectral_flux",
    "spectral_crest",
    "centroid_slope",
    "ewma_diff_rms",
    "flow_mag",
    "flow_deriv",
    "visual_shock",
    "darkness",
    "darkness_deriv",
    "ewma_diff_flow",
]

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

VIDEO_ID_RE = re.compile(r"^yt_[A-Za-z0-9_-]{11}$")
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


def compute_fleiss_kappa(ratings: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute Fleiss' Kappa for N subjects x n raters (binary categories {0, 1}).

    Parameters
    ----------
    ratings : np.ndarray of shape (N, n_raters)
        Integer matrix with values in {0, 1}.

    Returns
    -------
    (kappa, p_bar, p_e)
    """
    if ratings.ndim != 2 or ratings.shape[0] == 0:
        raise ValueError("Ratings matrix must be 2D and non-empty.")

    n_subjects, n_raters = ratings.shape
    if n_raters < 2:
        raise ValueError("At least 2 raters are required for Fleiss' Kappa.")

    n_cat1 = np.sum(ratings == 1, axis=1).astype(np.float64)
    n_cat0 = np.sum(ratings == 0, axis=1).astype(np.float64)
    counts = np.stack([n_cat0, n_cat1], axis=1)  # (N, 2)

    p_j = np.sum(counts, axis=0) / (n_subjects * n_raters)
    p_e = float(np.sum(p_j ** 2))

    p_i = (np.sum(counts * (counts - 1.0), axis=1)) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_i))

    denom = 1.0 - p_e
    if abs(denom) < 1e-12:
        kappa = 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    else:
        kappa = (p_bar - p_e) / denom

    return float(kappa), p_bar, p_e


def interpret_kappa(kappa: float) -> str:
    """Return Landis & Koch interpretation band for Fleiss' Kappa."""
    if kappa < 0.0:
        return "Poor (< 0.00)"
    if kappa <= 0.20:
        return "Slight (0.00 - 0.20)"
    if kappa <= 0.40:
        return "Fair (0.21 - 0.40)"
    if kappa <= 0.60:
        return "Moderate (0.41 - 0.60)"
    if kappa <= 0.80:
        return "Substantial (0.61 - 0.80)"
    return "Almost Perfect (0.81 - 1.00)"


def merge_meta_files(data_dir: Path) -> Tuple[Optional[pd.DataFrame], List[str], List[str]]:
    """Merge all `data/meta_*.csv` into `data/videos_meta.csv`."""
    errors: List[str] = []
    warnings: List[str] = []

    meta_files = sorted(data_dir.glob("meta_*.csv"))
    master_meta_path = data_dir / "videos_meta.csv"

    if not meta_files:
        if master_meta_path.exists():
            warnings.append(
                f"No meta_*.csv files found; validating existing {master_meta_path}."
            )
            df = pd.read_csv(master_meta_path)
        else:
            warnings.append("No meta_*.csv or videos_meta.csv found.")
            return None, errors, warnings
    else:
        frames: List[pd.DataFrame] = []
        for path in meta_files:
            part = pd.read_csv(path)
            if list(part.columns) != META_COLUMNS:
                errors.append(
                    f"{path.name}: columns {list(part.columns)} != expected {META_COLUMNS}"
                )
                continue
            frames.append(part)

        if not frames:
            return None, errors, warnings

        df = pd.concat(frames, ignore_index=True)

    if list(df.columns) != META_COLUMNS:
        errors.append(
            f"videos_meta.csv: columns {list(df.columns)} != expected {META_COLUMNS}"
        )
        return None, errors, warnings

    dup_mask = df.duplicated(subset=["video_id"], keep="last")
    if dup_mask.any():
        dups = sorted(df.loc[dup_mask, "video_id"].astype(str).unique())
        warnings.append(
            f"Duplicate video_id(s) across meta files (kept latest): {dups}"
        )
        df = df.drop_duplicates(subset=["video_id"], keep="last").reset_index(drop=True)

    for idx, row in df.iterrows():
        vid = str(row["video_id"])
        if not VIDEO_ID_RE.match(vid):
            errors.append(f"videos_meta row {idx}: invalid video_id '{vid}'")
        if str(row["genre"]) != "western_horror":
            errors.append(
                f"videos_meta {vid}: genre '{row['genre']}' != 'western_horror'"
            )
        if str(row["domain_type"]) not in {"short_film", "gameplay"}:
            errors.append(
                f"videos_meta {vid}: invalid domain_type '{row['domain_type']}'"
            )
        if str(row["license_type"]) not in {"cc", "standard"}:
            errors.append(
                f"videos_meta {vid}: invalid license_type '{row['license_type']}'"
            )
        try:
            dur = float(row["duration_sec"])
            if not np.isfinite(dur) or dur <= 0.0:
                errors.append(f"videos_meta {vid}: invalid duration_sec '{dur}'")
            elif dur < 180.0 or dur > 1200.0:
                warnings.append(
                    f"videos_meta {vid}: duration_sec={dur:.1f}s outside 180s~1200s (verify <=20min short film)"
                )
        except (TypeError, ValueError):
            errors.append(
                f"videos_meta {vid}: non-numeric duration_sec '{row['duration_sec']}'"
            )

        title_lower = str(row.get("title") or "").lower()
        for kw in EXCLUDED_KEYWORDS:
            if kw in title_lower:
                warnings.append(
                    f"videos_meta {vid}: title contains excluded keyword '{kw}' ({row['title']})"
                )
                break

    df = df.sort_values("video_id").reset_index(drop=True)
    if meta_files:
        df.to_csv(master_meta_path, index=False)

    return df, errors, warnings


def _coalesce_label_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine rows sharing (video_id, timestamp_sec) across member label files,
    coalescing non-null annotator votes.
    """
    if df.empty:
        return df

    def pick_first_valid(series: pd.Series) -> object:
        valid = series.dropna()
        return valid.iloc[-1] if not valid.empty else np.nan

    grouped = (
        df.groupby(["video_id", "timestamp_sec"], as_index=False, sort=True)
        .agg(
            {
                "source_url": pick_first_valid,
                "deeplink_url": pick_first_valid,
                "label_type": pick_first_valid,
                "annotator_1": pick_first_valid,
                "annotator_2": pick_first_valid,
                "annotator_3": pick_first_valid,
                "final_label": pick_first_valid,
            }
        )
    )
    return grouped[LABEL_COLUMNS]


def merge_label_files(
    data_dir: Path,
) -> Tuple[Optional[pd.DataFrame], List[str], List[str], Optional[Dict[str, float]]]:
    """
    Merge all `data/labels_*.csv` into `data/labels_master.csv`, recompute
    2-of-3 consensus `final_label`, and compute Fleiss' Kappa.
    """
    errors: List[str] = []
    warnings: List[str] = []

    label_files = sorted(data_dir.glob("labels_*.csv"))
    # Exclude labels_master.csv if glob ever matched it (it won't, since prefix is labels_)
    label_files = [p for p in label_files if p.name != "labels_master.csv"]
    master_label_path = data_dir / "labels_master.csv"

    if not label_files:
        if master_label_path.exists():
            warnings.append(
                f"No labels_*.csv files found; validating existing {master_label_path}."
            )
            df = pd.read_csv(master_label_path)
        else:
            warnings.append("No labels_*.csv or labels_master.csv found.")
            return None, errors, warnings, None
    else:
        frames: List[pd.DataFrame] = []
        for path in label_files:
            part = pd.read_csv(path)
            if list(part.columns) != LABEL_COLUMNS:
                errors.append(
                    f"{path.name}: columns {list(part.columns)} != expected {LABEL_COLUMNS}"
                )
                continue
            frames.append(part)

        if not frames:
            return None, errors, warnings, None

        df = pd.concat(frames, ignore_index=True)

    if list(df.columns) != LABEL_COLUMNS:
        errors.append(
            f"labels_master.csv: columns {list(df.columns)} != expected {LABEL_COLUMNS}"
        )
        return None, errors, warnings, None

    df["timestamp_sec"] = pd.to_numeric(df["timestamp_sec"], errors="coerce")
    if df["timestamp_sec"].isna().any():
        errors.append("labels: non-numeric or missing timestamp_sec values found.")
        return None, errors, warnings, None

    # Snap/check 0.5s grid
    rounded_ts = (df["timestamp_sec"] * 2.0).round() / 2.0
    off_grid = (df["timestamp_sec"] - rounded_ts).abs() > 1e-6
    if off_grid.any():
        warnings.append(
            f"labels: {int(off_grid.sum())} timestamp_sec row(s) rounded to nearest 0.5s."
        )
    df["timestamp_sec"] = rounded_ts

    before_len = len(df)
    df = _coalesce_label_rows(df)
    if len(df) < before_len:
        warnings.append(
            f"labels: merged {before_len - len(df)} overlapping (video_id, timestamp_sec) row(s)."
        )

    annotator_cols = ["annotator_1", "annotator_2", "annotator_3"]
    complete_ratings: List[List[int]] = []
    computed_finals: List[int] = []

    for idx, row in df.iterrows():
        vid = str(row["video_id"])
        if not VIDEO_ID_RE.match(vid):
            errors.append(f"labels row {idx}: invalid video_id '{vid}'")
            continue

        yt_id = vid[3:]
        ts = float(row["timestamp_sec"])
        expected_deeplink = f"https://youtu.be/{yt_id}?t={max(0, int(ts - 3))}"
        if pd.isna(row["deeplink_url"]) or str(row["deeplink_url"]).strip() == "":
            df.at[idx, "deeplink_url"] = expected_deeplink
        if pd.isna(row["source_url"]) or str(row["source_url"]).strip() == "":
            df.at[idx, "source_url"] = f"https://www.youtube.com/watch?v={yt_id}"

        try:
            ltype = int(row["label_type"])
            if ltype not in {0, 1}:
                errors.append(f"labels {vid}@{ts}: label_type '{ltype}' not in {{0, 1}}")
            df.at[idx, "label_type"] = ltype
        except (TypeError, ValueError):
            errors.append(
                f"labels {vid}@{ts}: invalid label_type '{row['label_type']}'"
            )

        votes: List[int] = []
        missing_vote = False
        for acol in annotator_cols:
            val = row[acol]
            if pd.isna(val):
                missing_vote = True
                break
            try:
                ival = int(val)
                if ival not in {0, 1}:
                    errors.append(f"labels {vid}@{ts}: {acol}={ival} not in {{0, 1}}")
                    missing_vote = True
                    break
                votes.append(ival)
                df.at[idx, acol] = ival
            except (TypeError, ValueError):
                errors.append(f"labels {vid}@{ts}: non-integer {acol}='{val}'")
                missing_vote = True
                break

        if missing_vote:
            errors.append(
                f"labels {vid}@{ts}: incomplete 3-annotator review (missing/invalid vote)"
            )
            computed_finals.append(0)
        else:
            majority = 1 if sum(votes) >= 2 else 0
            if not pd.isna(row["final_label"]):
                try:
                    prev_final = int(row["final_label"])
                    if prev_final != majority:
                        warnings.append(
                            f"labels {vid}@{ts}: corrected final_label {prev_final} -> {majority} (2-of-3 consensus)"
                        )
                except (TypeError, ValueError):
                    pass
            computed_finals.append(majority)
            complete_ratings.append(votes)

    df["final_label"] = computed_finals
    for col in ["label_type", "annotator_1", "annotator_2", "annotator_3", "final_label"]:
        if not df[col].isna().any():
            df[col] = df[col].astype(int)

    df = df.sort_values(["video_id", "timestamp_sec"]).reset_index(drop=True)

    kappa_stats: Optional[Dict[str, float]] = None
    if complete_ratings:
        ratings_arr = np.asarray(complete_ratings, dtype=np.int64)
        kappa, p_bar, p_e = compute_fleiss_kappa(ratings_arr)
        unanimous = float(
            np.mean(
                (np.sum(ratings_arr, axis=1) == 0) | (np.sum(ratings_arr, axis=1) == 3)
            )
        )
        kappa_stats = {
            "n_items": float(len(complete_ratings)),
            "fleiss_kappa": kappa,
            "p_bar": p_bar,
            "p_e": p_e,
            "unanimous_rate": unanimous,
        }

    if label_files and not errors:
        df.to_csv(master_label_path, index=False)

    return df, errors, warnings, kappa_stats


def validate_features_dir(
    data_dir: Path,
) -> Tuple[Dict[str, float], List[str], List[str]]:
    """
    Validate every feature CSV in `data/features/` for:
    - Naming (`yt_{11_char_id}.csv`)
    - Exact 20-column schema & order
    - Zero NaN / Inf values
    - Ascending 0.5s timestamps starting at 0.0
    - Zero-Storage (no media files in `data/`)
    """
    errors: List[str] = []
    warnings: List[str] = []
    max_ts_by_video: Dict[str, float] = {}

    # Zero-Storage check across entire data/ tree
    if data_dir.exists():
        for item in data_dir.rglob("*"):
            if item.is_file() and item.suffix.lower() in FORBIDDEN_MEDIA_EXTS:
                errors.append(
                    f"ZERO-STORAGE VIOLATION: forbidden media file found at {item}"
                )

    features_dir = data_dir / "features"
    if not features_dir.exists():
        warnings.append(f"Features directory not found: {features_dir}")
        return max_ts_by_video, errors, warnings

    csv_files = sorted(features_dir.glob("*.csv"))
    if not csv_files:
        warnings.append(f"No feature CSVs found in {features_dir}")
        return max_ts_by_video, errors, warnings

    numeric_cols = [c for c in FEATURE_COLUMNS if c != "video_id"]
    for csv_path in csv_files:
        stem = csv_path.stem
        if not VIDEO_ID_RE.match(stem):
            errors.append(
                f"{csv_path.name}: invalid filename (expected yt_<11-char-id>.csv)"
            )
            continue

        df = pd.read_csv(csv_path)
        if list(df.columns) != FEATURE_COLUMNS:
            errors.append(
                f"{csv_path.name}: column mismatch. Got {list(df.columns)}, expected {FEATURE_COLUMNS}"
            )
            continue

        if df.empty:
            errors.append(f"{csv_path.name}: feature CSV is empty")
            continue

        if (df["video_id"].astype(str) != stem).any():
            errors.append(
                f"{csv_path.name}: video_id column contains values not equal to '{stem}'"
            )

        if df.isna().any().any():
            nan_cols = [c for c in df.columns if df[c].isna().any()]
            errors.append(f"{csv_path.name}: NaN detected in columns {nan_cols}")
            continue

        vals = df[numeric_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            errors.append(f"{csv_path.name}: Inf/-Inf detected in numeric columns")
            continue

        ts = df["timestamp_sec"].to_numpy(dtype=np.float64)
        expected_ts = np.arange(len(df), dtype=np.float64) * 0.5
        if not np.allclose(ts, expected_ts, atol=1e-6):
            errors.append(
                f"{csv_path.name}: timestamp_sec is not strictly ascending 0.5s grid starting at 0.0"
            )
            continue

        max_ts_by_video[stem] = float(ts[-1])

    return max_ts_by_video, errors, warnings


def cross_validate(
    meta_df: Optional[pd.DataFrame],
    labels_df: Optional[pd.DataFrame],
    max_ts_by_video: Dict[str, float],
) -> Tuple[List[str], List[str]]:
    """Cross-validate foreign keys and timestamps across meta, labels, and features."""
    errors: List[str] = []
    warnings: List[str] = []

    meta_ids = set(meta_df["video_id"].astype(str)) if meta_df is not None else set()
    feat_ids = set(max_ts_by_video.keys())

    if meta_df is not None:
        missing_feats = sorted(meta_ids - feat_ids)
        if missing_feats:
            errors.append(
                f"videos_meta references video_id(s) missing feature CSV: {missing_feats}"
            )
        extra_feats = sorted(feat_ids - meta_ids)
        if extra_feats:
            warnings.append(
                f"Feature CSV(s) present without entry in videos_meta: {extra_feats}"
            )

    if labels_df is not None:
        for _, row in labels_df.iterrows():
            vid = str(row["video_id"])
            ts = float(row["timestamp_sec"])
            if meta_df is not None and vid not in meta_ids:
                errors.append(f"labels {vid}@{ts}: video_id missing from videos_meta")
            if vid not in max_ts_by_video:
                errors.append(f"labels {vid}@{ts}: missing feature CSV")
            elif ts < 0.0 or ts > max_ts_by_video[vid] + 1e-6:
                errors.append(
                    f"labels {vid}@{ts}: timestamp_sec exceeds feature CSV max ({max_ts_by_video[vid]}s)"
                )

    return errors, warnings


def run_merge_and_validate(data_dir: Path) -> int:
    """Execute full merge + validation pipeline and print summary report."""
    all_errors: List[str] = []
    all_warnings: List[str] = []

    meta_df, meta_err, meta_warn = merge_meta_files(data_dir)
    all_errors.extend(meta_err)
    all_warnings.extend(meta_warn)

    labels_df, lbl_err, lbl_warn, kappa_stats = merge_label_files(data_dir)
    all_errors.extend(lbl_err)
    all_warnings.extend(lbl_warn)

    max_ts_by_video, feat_err, feat_warn = validate_features_dir(data_dir)
    all_errors.extend(feat_err)
    all_warnings.extend(feat_warn)

    cross_err, cross_warn = cross_validate(meta_df, labels_df, max_ts_by_video)
    all_errors.extend(cross_err)
    all_warnings.extend(cross_warn)

    print("=" * 72)
    print("Western Horror Jumpscare Dataset — Merge & Validation Report")
    print("=" * 72)
    print(f"Feature CSVs validated : {len(max_ts_by_video)}")

    if meta_df is not None:
        domain_counts = meta_df["domain_type"].value_counts().to_dict()
        lic_counts = meta_df["license_type"].value_counts().to_dict()
        print(f"videos_meta.csv rows   : {len(meta_df)}")
        print(f"  - domain_type        : {domain_counts}")
        print(f"  - license_type       : {lic_counts}")
    else:
        print("videos_meta.csv rows   : 0")

    if labels_df is not None:
        pos_count = int((labels_df["final_label"] == 1).sum())
        neg_count = int((labels_df["final_label"] == 0).sum())
        print(f"labels_master.csv rows : {len(labels_df)}")
        print(f"  - Positive (jumpscare)      : {pos_count} (target >= 300)")
        print(f"  - Hard Negative (non-jump)  : {neg_count}")
    else:
        print("labels_master.csv rows : 0")

    if kappa_stats is not None:
        k = kappa_stats["fleiss_kappa"]
        print(f"Inter-Rater Agreement (3 annotators, N={int(kappa_stats['n_items'])}):")
        print(f"  - Fleiss' Kappa      : {k:.4f} [{interpret_kappa(k)}]")
        print(f"  - Observed P_bar     : {kappa_stats['p_bar']:.4f}")
        print(f"  - Expected P_e       : {kappa_stats['p_e']:.4f}")
        print(f"  - Unanimous Rate     : {kappa_stats['unanimous_rate']:.2%}")

    if all_warnings:
        print("\nWarnings:")
        for w in all_warnings:
            print(f"  [WARN] {w}")

    if all_errors:
        print("\nErrors:")
        for e in all_errors:
            print(f"  [ERROR] {e}")
        print("\nSTATUS: FAILED")
        return 1

    print("\nSTATUS: PASSED (All schema, NaN/Inf, Zero-Storage, and consensus checks OK)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge member meta/label CSVs and validate all 20-column feature CSVs."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Root data directory (default: data)",
    )
    args = parser.parse_args()
    sys.exit(run_merge_and_validate(args.data_dir))


if __name__ == "__main__":
    main()

