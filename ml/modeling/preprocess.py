"""Leakage-free feature loading, J-cut proxy creation, and per-fold preprocessing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_CSV = PROJECT_ROOT / "data" / "trainGPU_v2.csv"
DEFAULT_WHITELIST_PATH = PROJECT_ROOT / "contracts" / "feature_whitelist.json"
DEFAULT_FOLD_SPLITS_PATH = PROJECT_ROOT / "contracts" / "fold_splits.json"
DEFAULT_CONTRACTS_DIR = PROJECT_ROOT / "contracts"

JCUT_PROXY_COL = "jcut_proxy_aud_drop_lead"
BUFFER_SEC = 4.0
STEP_SEC = 0.5
MAX_FUTURE_STEPS = 8  # 4.0s at 2 FPS
DEFAULT_PAST_STEPS = 16  # 8.0s at 2 FPS
DEFAULT_CLIP_RANGE: Tuple[float, float] = (-5.0, 5.0)
LOG1P_RULE_DOC = (
    "Sign-safe log1p: np.log1p(np.clip(x, 0.0, None)) applied to log1p_cols "
    "prior to RobustScaler fitting/transform."
)


def load_whitelist(path: Path | str = DEFAULT_WHITELIST_PATH) -> Dict[str, Any]:
    """Load and validate contracts/feature_whitelist.json."""
    with open(path, "r", encoding="utf-8") as f:
        wl = json.load(f)

    audio_cols = list(wl["audio_cols"])
    video_cols = list(wl["video_cols"])
    cross_meta_cols = list(wl["cross_meta_cols"])
    forbidden = set(wl["forbidden_target_cols"])

    base_inputs = audio_cols + video_cols + cross_meta_cols
    if len(base_inputs) != len(set(base_inputs)):
        raise ValueError("Duplicate column names found in feature_whitelist.json")
    if len(base_inputs) != int(wl["n_input_features"]):
        raise ValueError(
            f"Expected {wl['n_input_features']} base input features, got {len(base_inputs)}"
        )
    leaked = forbidden.intersection(base_inputs)
    if leaked:
        raise ValueError(f"Forbidden target columns in whitelist inputs: {sorted(leaked)}")

    return wl


def load_fold_splits(path: Path | str = DEFAULT_FOLD_SPLITS_PATH) -> Dict[str, Any]:
    """Load locked contracts/fold_splits.json (read-only)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_jcut_proxy_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Compute zero-download J-cut proxy feature within each video.

    Formula:
        jcut_proxy_aud_drop_lead(t) = relu(-ewma_diff_rms(t)) * visual_shock(t + 0.5s)

    Uses a 1-step (+0.5s) lookahead strictly inside the same video_id (within buffer B).
    The last frame of every video is padded with 0.0.
    """
    required = {"video_id", "timestamp_sec", "ewma_diff_rms", "visual_shock"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns for J-cut proxy: {sorted(missing)}")

    out = df.copy()
    next_visual_shock = (
        out.groupby("video_id", sort=False)["visual_shock"].shift(-1).fillna(0.0)
    )
    aud_drop = np.maximum(0.0, -out["ewma_diff_rms"].to_numpy(dtype=np.float64))
    out[JCUT_PROXY_COL] = (aud_drop * next_visual_shock.to_numpy(dtype=np.float64)).astype(
        np.float64
    )
    return out


def apply_log1p_transform(
    df: pd.DataFrame,
    log1p_cols: Sequence[str],
) -> pd.DataFrame:
    """Apply sign-safe log1p(clip(x, 0.0, None)) to log1p_cols by column name."""
    out = df.copy()
    for col in log1p_cols:
        if col not in out.columns:
            raise KeyError(f"log1p column '{col}' missing from DataFrame")
        vals = out[col].to_numpy(dtype=np.float64)
        out[col] = np.log1p(np.clip(vals, 0.0, None))
    return out


class FoldPreprocessor:
    """Per-fold leakage-free preprocessor: log1p -> RobustScaler -> clip[-5, 5]."""

    def __init__(
        self,
        input_cols: Sequence[str],
        log1p_cols: Sequence[str],
        clip_range: Tuple[float, float] = DEFAULT_CLIP_RANGE,
        forbidden_target_cols: Optional[Sequence[str]] = None,
    ) -> None:
        self.input_cols: List[str] = list(input_cols)
        self.log1p_cols: List[str] = list(log1p_cols)
        self.clip_range: Tuple[float, float] = (float(clip_range[0]), float(clip_range[1]))
        self.forbidden_target_cols: Set[str] = set(forbidden_target_cols or [])

        leaked = self.forbidden_target_cols.intersection(self.input_cols)
        if leaked:
            raise ValueError(f"Forbidden target columns in input_cols: {sorted(leaked)}")

        self.scaler = RobustScaler()
        self.fitted_: bool = False
        self.fitted_video_ids_: Set[str] = set()
        self.n_fit_rows_: int = 0

    def fit(self, train_df: pd.DataFrame) -> "FoldPreprocessor":
        """Fit RobustScaler strictly on train_df frames (after sign-safe log1p)."""
        if train_df.empty:
            raise ValueError("Cannot fit FoldPreprocessor on empty train_df")
        if "video_id" in train_df.columns:
            self.fitted_video_ids_ = set(train_df["video_id"].astype(str).unique().tolist())

        transformed = apply_log1p_transform(train_df[self.input_cols], self.log1p_cols)
        X = transformed[self.input_cols].to_numpy(dtype=np.float64)
        if not np.isfinite(X).all():
            raise ValueError("Non-finite values detected in train features prior to scaling")

        self.scaler.fit(X)
        self.fitted_ = True
        self.n_fit_rows_ = int(X.shape[0])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform DataFrame in-place-safe manner using fitted train-only scaler."""
        if not self.fitted_:
            raise RuntimeError("FoldPreprocessor must be fitted before transform()")

        out = df.copy()
        feat_df = apply_log1p_transform(out[self.input_cols], self.log1p_cols)
        X = feat_df[self.input_cols].to_numpy(dtype=np.float64)
        X_scaled = self.scaler.transform(X)
        X_clipped = np.clip(X_scaled, self.clip_range[0], self.clip_range[1])

        if not np.isfinite(X_clipped).all():
            raise ValueError("Non-finite (NaN/Inf) values produced after transform()")

        for idx, col in enumerate(self.input_cols):
            out[col] = X_clipped[:, idx].astype(np.float32)
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return transformed copy."""
        self.fit(train_df)
        return self.transform(train_df)

    def to_feature_spec(
        self,
        fold: int,
        audio_cols: Sequence[str],
        video_cols: Sequence[str],
        cross_cols: Sequence[str],
        past_steps: int = DEFAULT_PAST_STEPS,
        future_steps: int = MAX_FUTURE_STEPS,
        buffer_sec: float = BUFFER_SEC,
    ) -> Dict[str, Any]:
        """Build feature_spec dict conforming to contracts/SCHEMAS.md."""
        if not self.fitted_:
            raise RuntimeError("FoldPreprocessor must be fitted before exporting spec")
        if future_steps < 0 or future_steps > MAX_FUTURE_STEPS:
            raise ValueError(
                f"future_steps={future_steps} exceeds allowed buffer limit [0, {MAX_FUTURE_STEPS}]"
            )

        return {
            "schema": "snapguard-feature-spec/v1",
            "input_cols": list(self.input_cols),
            "audio_cols": list(audio_cols),
            "video_cols": list(video_cols),
            "cross_cols": list(cross_cols),
            "log1p_cols": list(self.log1p_cols),
            "log1p_rule": LOG1P_RULE_DOC,
            "scaler": "RobustScaler",
            "scaler_params": {
                "center": [float(v) for v in self.scaler.center_],
                "scale": [float(v) for v in self.scaler.scale_],
            },
            "clip": [float(self.clip_range[0]), float(self.clip_range[1])],
            "window_steps": {
                "past": int(past_steps),
                "future": int(future_steps),
                "max_future": int(MAX_FUTURE_STEPS),
            },
            "buffer_sec": float(buffer_sec),
            "fold": int(fold),
            "n_fit_rows": int(self.n_fit_rows_),
            "n_fit_videos": int(len(self.fitted_video_ids_)),
        }

    def save_feature_spec(
        self,
        output_path: Path | str,
        fold: int,
        audio_cols: Sequence[str],
        video_cols: Sequence[str],
        cross_cols: Sequence[str],
        past_steps: int = DEFAULT_PAST_STEPS,
        future_steps: int = MAX_FUTURE_STEPS,
        buffer_sec: float = BUFFER_SEC,
    ) -> Dict[str, Any]:
        """Write contracts/feature_spec_fold{k}.json and return the spec dict."""
        spec = self.to_feature_spec(
            fold=fold,
            audio_cols=audio_cols,
            video_cols=video_cols,
            cross_cols=cross_cols,
            past_steps=past_steps,
            future_steps=future_steps,
            buffer_sec=buffer_sec,
        )
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(spec, f, indent=2)
        return spec
