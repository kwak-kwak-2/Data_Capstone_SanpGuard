"""Build `data/trainGPU_v2.csv` (48 cols) from `data/trainGPU.csv` + `data/meta_summation.csv`.

Fixes the target-column placement defect (targets now strictly LAST), adds the
event-centered target `is_jumpscare_event`, 5 structural/meta features and 4 A/V
desync features, and exports `contracts/feature_whitelist.json`.

All temporal ops are isolated per `video_id`. No video download, no training.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import (  # noqa: E402
    LEVEL1_15D,
    LOG1P_SKEW_COLS,
    META_IDS,
    NEW_9D,
    ORIG_18D,
    TARGETS,
    verify_dataframe_integrity,
)

AUDIO_COLS: List[str] = ORIG_18D[:12] + [
    "silence_duration_sec", "centroid_riser_3s", "centroid_riser_5s",
    "sub_bass_sustained_3s", "pre_rms_mean_3s", "contrast_rms", "contrast_hf",
]
VIDEO_COLS: List[str] = ORIG_18D[12:] + [
    "abs_darkness_deriv", "abs_flow_deriv", "pre_vshock_mean_3s",
    "pre_darkness_mean_3s", "contrast_vshock",
]
CROSS_META_COLS: List[str] = ["av_shock_prod", "av_ewma_prod", "av_flash_scream"] + NEW_9D


def shock_peak_elapsed(ts: np.ndarray, rms_surge: np.ndarray, vshock: np.ndarray) -> np.ndarray:
    """Causal seconds since last high-shock peak (clipped at 60.0)."""
    comb = pd.Series(rms_surge + vshock)
    base = comb.shift(1).rolling(60, min_periods=5).mean().fillna(0.0).to_numpy()
    sd = comb.shift(1).rolling(60, min_periods=5).std().fillna(0.0).to_numpy()
    thr = np.maximum(0.15, base + 2.0 * sd)
    is_peak = comb.to_numpy() > thr
    out = np.full(len(ts), 60.0, dtype=np.float64)
    last = None
    for i in range(len(ts)):
        if is_peak[i]:
            last = ts[i]
        if last is not None:
            out[i] = min(60.0, float(ts[i] - last))
    return out


def build(df: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(META_IDS).reset_index(drop=True).copy()
    dur_map = meta.set_index("video_id")["duration_sec"].astype(float)
    fallback = df.groupby("video_id")["timestamp_sec"].max() + 0.5
    duration = df["video_id"].map(dur_map).fillna(df["video_id"].map(fallback)).astype(float)
    g = df.groupby("video_id", sort=False)

    # 1. Event-centered target: [t_scare - 0.5s, t_scare + 1.5s]
    onset = df["is_jumpscare_onset"]
    ev = np.zeros(len(df), dtype=np.int32)
    for k in (-1, 0, 1, 2, 3):  # onset at t+0.5, t, t-0.5, t-1.0, t-1.5
        ev |= g["is_jumpscare_onset"].shift(k).fillna(0).astype(np.int32).to_numpy()
    df["is_jumpscare_event"] = ev

    # 2. Structural / intro-outro meta
    ts = df["timestamp_sec"]
    df["relative_progress"] = np.clip(ts / duration.clip(lower=1.0), 0.0, 1.0)
    df["log_video_duration"] = np.log1p(duration)
    df["is_intro_15s"] = (ts <= 15.0).astype(float)
    df["is_outro_20s"] = ((duration - ts) <= 20.0).astype(float)
    shock = np.zeros(len(df), dtype=np.float64)
    for _, idx in g.indices.items():
        sub = df.iloc[idx]
        shock[idx] = shock_peak_elapsed(
            sub["timestamp_sec"].to_numpy(), sub["rms_surge"].to_numpy(), sub["visual_shock"].to_numpy()
        )
    df["time_since_last_shock_peak"] = shock

    # 3. A/V desync (valid within +-0.5s lookahead buffer)
    nxt_dark = g["abs_darkness_deriv"].shift(-1).fillna(0.0)
    nxt_surge = g["rms_surge"].shift(-1).fillna(0.0)
    df["av_desync_aud_lead"] = df["rms_surge"] * nxt_dark
    df["av_desync_vis_lead"] = df["abs_darkness_deriv"] * nxt_surge
    df["av_simultaneous_ratio"] = np.log1p(np.maximum(df["rms_surge"], 0)) / (
        np.log1p(np.maximum(df["visual_shock"], 0)) + 0.1
    )
    corr = np.zeros(len(df), dtype=np.float64)
    for _, idx in g.indices.items():
        sub = df.iloc[idx]
        c = sub["rms_deriv"].rolling(10).corr(sub["abs_darkness_deriv"])
        corr[idx] = c.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()
    df["av_corr_5s"] = corr

    cols = META_IDS + ORIG_18D + LEVEL1_15D + NEW_9D + TARGETS
    return df[cols]


def export_whitelist(path: Path) -> None:
    input_cols = ORIG_18D + LEVEL1_15D + NEW_9D
    wl = {
        "schema": "snapguard-feature-whitelist/v1",
        "n_input_features": len(input_cols),
        "audio_cols": AUDIO_COLS,
        "video_cols": VIDEO_COLS,
        "cross_meta_cols": CROSS_META_COLS,
        "log1p_skew_cols": LOG1P_SKEW_COLS,
        "forbidden_target_cols": TARGETS,
        "meta_id_cols": META_IDS,
        "note": "Select columns by NAME only. Positional iloc slicing is forbidden.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(wl, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "trainGPU.csv")
    meta = pd.read_csv(root / "data" / "meta_summation.csv")
    out = build(df, meta)

    num_cols = [c for c in out.columns if c != "video_id"]
    nan_cnt, inf_cnt = verify_dataframe_integrity(out, num_cols)
    for c in LOG1P_SKEW_COLS:
        if out[c].min() < 0:
            raise ValueError(f"log1p col {c} has negative values")

    out.to_csv(root / "data" / "trainGPU_v2.csv", index=False)
    export_whitelist(root / "contracts" / "feature_whitelist.json")
    print(f"Saved data/trainGPU_v2.csv shape={out.shape} NaN={nan_cnt} Inf={inf_cnt} ({time.perf_counter()-t0:.1f}s)")
    print({t: int(out[t].sum()) for t in TARGETS})


if __name__ == "__main__":
    main()
