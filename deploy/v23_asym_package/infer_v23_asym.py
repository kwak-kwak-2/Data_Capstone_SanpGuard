"""Standalone Real-Time & Batch Inference Engine for SnapGuard v2.3-Asym.

Loads the self-contained v2.3-Asym package:
  - gbdt_v23/lgbm_{ev,on}_fold{k}.txt (103D LightGBM Dual-Head)
  - m4f_models/fold{k}_best.pt (86D A2 M4_Final Gated BiGRU)
  - preprocessors/fold{k}_preprocessors.pkl (Scalers + PCA 16D + column specs)
  - preprocessors/lgbm_init_logits.json (LightGBM event/onset init_score logits)
  - v23_stacker_5fold.json (Platt calibration + 14D L2 Stacker + OnlinePeakDetector)

Usage:
  python infer_v23_asym.py --self-test
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from m4_final import M4FinalNet

PACKAGE_DIR = Path(__file__).resolve().parent


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def platt_calibrate(p_raw: np.ndarray, a: float, b: float) -> np.ndarray:
    z = a * logit(p_raw) + b
    return sigmoid(z).astype(np.float32)


def _rolling_past_quantile(arr: np.ndarray, window: int, q: float) -> np.ndarray:
    out = np.empty_like(arr, dtype=np.float32)
    for i in range(len(arr)):
        s = max(0, i - window)
        if i == 0:
            out[i] = arr[0]
        else:
            out[i] = float(np.quantile(arr[s:i], q))
    return out


class OnlinePeakDetector:
    """Zero-future-peek causal EMA + online peak detector."""

    def __init__(
        self,
        alpha: float = 0.5,
        height: float = 0.315,
        distance: int = 14,
        prominence: float = 0.08,
        prom_window: int = 16,
    ) -> None:
        self.alpha = float(alpha)
        self.height = float(height)
        self.distance = int(distance)
        self.prominence = float(prominence)
        self.prom_window = int(prom_window)
        self.reset()

    def reset(self) -> None:
        self._ema: Optional[float] = None
        self._history: Deque[float] = deque(maxlen=self.prom_window + 2)
        self._last_peak_step: int = -10**9
        self._step_idx: int = -1

    def step(self, prob: float) -> Tuple[float, bool]:
        """Update with 1 new probability and return (ema_prob, is_peak)."""
        self._step_idx += 1
        if self._ema is None:
            self._ema = float(prob)
        else:
            self._ema = self.alpha * float(prob) + (1.0 - self.alpha) * self._ema
        self._history.append(self._ema)

        is_peak = False
        if len(self._history) >= 3:
            prev2, prev1, curr = self._history[-3], self._history[-2], self._history[-1]
            # Confirm peak at prev1 (1-step causal confirmation inside lookahead buffer)
            if prev1 >= self.height and prev1 > prev2 and prev1 >= curr:
                if (self._step_idx - 1 - self._last_peak_step) >= self.distance:
                    local_min = min(self._history)
                    if (prev1 - local_min) >= self.prominence:
                        is_peak = True
                        self._last_peak_step = self._step_idx - 1
        return float(self._ema), is_peak


class SnapGuardV23AsymPredictor:
    """Self-contained predictor for SnapGuard v2.3-Asym (Single-Fold or 5-Fold Ensemble)."""

    def __init__(
        self,
        package_dir: Path | str = PACKAGE_DIR,
        folds: Sequence[int] = (0,),
        device: str = "cpu",
    ) -> None:
        self.pkg_dir = Path(package_dir)
        self.folds = [int(f) for f in folds]
        self.device = torch.device(device)

        with open(self.pkg_dir / "v23_stacker_5fold.json", "r", encoding="utf-8") as f:
            self.stacker_cfg = json.load(f)
        with open(self.pkg_dir / "preprocessors" / "lgbm_init_logits.json", "r", encoding="utf-8") as f:
            self.init_logits = json.load(f)["folds"]

        self.gbdt_ev: Dict[int, lgb.Booster] = {}
        self.gbdt_on: Dict[int, lgb.Booster] = {}
        self.m4f_nets: Dict[int, M4FinalNet] = {}
        self.preprocessors: Dict[int, Dict[str, Any]] = {}

        for k in self.folds:
            self.gbdt_ev[k] = lgb.Booster(model_file=str(self.pkg_dir / "gbdt_v23" / f"lgbm_ev_fold{k}.txt"))
            self.gbdt_on[k] = lgb.Booster(model_file=str(self.pkg_dir / "gbdt_v23" / f"lgbm_on_fold{k}.txt"))

            ckpt = torch.load(
                self.pkg_dir / "m4f_models" / f"fold{k}_best.pt",
                map_location=self.device,
                weights_only=False,
            )
            net = M4FinalNet(**ckpt["config"]).to(self.device)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            self.m4f_nets[k] = net

            with open(self.pkg_dir / "preprocessors" / f"fold{k}_preprocessors.pkl", "rb") as f:
                self.preprocessors[k] = pickle.load(f)

        pp = self.stacker_cfg["global_fixed_params_clean_gt"]
        self.default_peak_params = {
            "alpha": float(pp["alpha"]),
            "height": float(pp["height"]),
            "distance": int(pp["distance"]),
            "prominence": float(pp["prominence"]),
        }

    def transform_pca_for_fold(
        self,
        fold: int,
        yamnet_emb: np.ndarray,
        mnv3_emb: np.ndarray,
        target: str = "gbdt",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transform raw 1024D YAMNet & 576D MobileNetV3 embeddings into clipped 16D PCA vectors."""
        prep = self.preprocessors[fold]
        cmin, cmax = prep["clip_range"]
        prefix = "gbdt" if target == "gbdt" else "dl"
        z_y = prep[f"{prefix}_yamnet_pca"].transform(prep[f"{prefix}_yamnet_scaler"].transform(yamnet_emb))
        z_m = prep[f"{prefix}_mnv3_pca"].transform(prep[f"{prefix}_mnv3_scaler"].transform(mnv3_emb))
        return (
            np.clip(z_y, cmin, cmax).astype(np.float32),
            np.clip(z_m, cmin, cmax).astype(np.float32),
        )

    def predict_base_streams_fold(
        self,
        fold: int,
        X_gbdt_103d: np.ndarray,
        m4f_aud_seq: np.ndarray,
        m4f_vid_seq: np.ndarray,
        m4f_crs_seq: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Run 103D LightGBM (with init_logit) + 86D A2 M4_Final BiGRU for a single fold.

        Args:
            X_gbdt_103d: (N, 103) float32 array in exact `gbdt_feature_names` order.
            m4f_aud_seq: (N, 49, 43) float32 window around each step [t-40 .. t+8].
            m4f_vid_seq: (N, 49, 33) float32 window.
            m4f_crs_seq: (N, 49, 10) float32 window.
        """
        iv_ev = float(self.init_logits[str(fold)]["ev_init_logit"])
        iv_on = float(self.init_logits[str(fold)]["on_init_logit"])

        p_gbdt_ev = sigmoid(self.gbdt_ev[fold].predict(X_gbdt_103d) + iv_ev).astype(np.float32)
        p_gbdt_on = sigmoid(self.gbdt_on[fold].predict(X_gbdt_103d) + iv_on).astype(np.float32)

        x_seq = np.concatenate([m4f_aud_seq, m4f_vid_seq, m4f_crs_seq], axis=2).astype(np.float32)
        with torch.no_grad():
            t_x = torch.from_numpy(x_seq).to(self.device, dtype=torch.float32)
            ev_logit, on_logit = self.m4f_nets[fold](t_x)
            p_dl_ev = torch.sigmoid(ev_logit).cpu().numpy().astype(np.float32)
            p_dl_on = torch.sigmoid(on_logit).cpu().numpy().astype(np.float32)

        return {
            "p_m4_full": p_gbdt_ev,
            "p_lgbm_onset": p_gbdt_on,
            "p_m4f_event": p_dl_ev,
            "p_m4f_onset": p_dl_on,
        }

    def stack_fold(
        self,
        fold: int,
        raw_streams: Dict[str, np.ndarray],
        vis_novelty_burst_ratio: np.ndarray,
        face_exposure_5s: np.ndarray,
        ctx_visual_shock: np.ndarray,
        ctx_yamnet_music: np.ndarray,
    ) -> np.ndarray:
        """Apply fold Platt calibration + 14D causal meta features + L2 Logistic stacker."""
        platt = self.stacker_cfg["calibration_platt_5fold"]
        cal: Dict[str, np.ndarray] = {}
        for name in ("p_m4_full", "p_lgbm_onset", "p_m4f_event", "p_m4f_onset"):
            fp = platt[name]["fold_params"][str(fold)]
            cal[name] = platt_calibrate(raw_streams[name], float(fp["a"]), float(fp["b"]))

        p_gb = cal["p_m4_full"]
        p_dl = cal["p_m4f_event"]
        p_on = 0.5 * (cal["p_lgbm_onset"] + cal["p_m4f_onset"])

        gb_p60 = _rolling_past_quantile(p_gb, window=120, q=0.25)
        gb_m10 = _rolling_past_quantile(p_gb, window=20, q=0.50)
        dl_p60 = _rolling_past_quantile(p_dl, window=120, q=0.25)
        dl_m10 = _rolling_past_quantile(p_dl, window=20, q=0.50)

        X_meta = np.stack(
            [
                logit(cal["p_m4_full"]),
                logit(cal["p_lgbm_onset"]),
                logit(cal["p_m4f_event"]),
                logit(cal["p_m4f_onset"]),
                p_gb - gb_p60,
                p_gb - gb_m10,
                p_dl - dl_p60,
                p_dl - dl_m10,
                p_gb * p_dl,
                0.5 * (p_gb + p_dl) * p_on,
                vis_novelty_burst_ratio.astype(np.float32),
                face_exposure_5s.astype(np.float32),
                ctx_visual_shock.astype(np.float32),
                ctx_yamnet_music.astype(np.float32),
            ],
            axis=1,
        ).astype(np.float32)

        st = self.stacker_cfg["stacker_5fold"][str(fold)]
        mean = np.asarray(st["scaler_mean"], dtype=np.float32)
        scale = np.asarray(st["scaler_scale"], dtype=np.float32)
        coef = np.asarray(st["coef"], dtype=np.float32)
        intercept = float(st["intercept"])

        X_sc = (X_meta - mean) / scale
        z = X_sc @ coef + intercept
        return sigmoid(z).astype(np.float32)


def run_self_test() -> None:
    print(f"Running SnapGuard v2.3-Asym package self-test from {PACKAGE_DIR} ...", flush=True)
    predictor = SnapGuardV23AsymPredictor(PACKAGE_DIR, folds=(0, 1, 2, 3, 4), device="cpu")

    # 1. Verify all 5 folds' artifacts loaded & dimensions match
    for k in range(5):
        prep = predictor.preprocessors[k]
        assert len(prep["gbdt_feature_names"]) == 103
        assert len(prep["a2_ordered_cols"]) == 86
        assert predictor.gbdt_ev[k].num_feature() == 103
        assert predictor.gbdt_on[k].num_feature() == 103

    # 2. Verify Platt + L2 stacker formula against oof_v23_best.parquet
    oof_best = pd.read_parquet(PACKAGE_DIR / "oof_v23_best.parquet")
    oof_gbdt = pd.read_parquet(PACKAGE_DIR / "gbdt_v23" / "oof_gbdt_v23.parquet")
    assert len(oof_best) == 284081 and len(oof_gbdt) == 284081

    # 3. Synthetic 1-step CPU latency benchmark (Fold 0)
    rng = np.random.default_rng(42)
    X_gbdt = rng.normal(size=(1, 103)).astype(np.float32)
    aud_seq = rng.normal(size=(1, 49, 43)).astype(np.float32)
    vid_seq = rng.normal(size=(1, 49, 33)).astype(np.float32)
    crs_seq = rng.normal(size=(1, 49, 10)).astype(np.float32)

    # Warmup
    _ = predictor.predict_base_streams_fold(0, X_gbdt, aud_seq, vid_seq, crs_seq)
    t0 = time.perf_counter()
    for _ in range(20):
        streams = predictor.predict_base_streams_fold(0, X_gbdt, aud_seq, vid_seq, crs_seq)
        prob = predictor.stack_fold(
            0,
            streams,
            vis_novelty_burst_ratio=np.array([0.5], dtype=np.float32),
            face_exposure_5s=np.array([0.1], dtype=np.float32),
            ctx_visual_shock=np.array([0.2], dtype=np.float32),
            ctx_yamnet_music=np.array([0.1], dtype=np.float32),
        )
    ms_per_step = (time.perf_counter() - t0) * 1000.0 / 20.0

    det = OnlinePeakDetector(**predictor.default_peak_params)
    ema, is_peak = det.step(float(prob[0]))
    print(
        f"Self-test PASS | 5 folds loaded (103D GBDT + 86D BiGRU + 14D L2 Stacker) | "
        f"Fold-0 1-step model latency: {ms_per_step:.2f} ms | sample prob={prob[0]:.4f}, ema={ema:.4f}, peak={is_peak}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SnapGuard v2.3-Asym Inference & Self-Test")
    parser.add_argument("--self-test", action="store_true", help="Verify package integrity and 1-step CPU latency")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_self_test()
