"""Track 1: Strictly Causal 'Sudden Intrusion vs. Gradual Exposure' Features (6D).

All 6 features depend ONLY on frames <= t within each video (strictly causal shift(1),
zero future peeking, zero fitted parameters -> zero fold leakage).

Features (6D):
  1. mnv3_novelty_1s         : 1 - cos(e_t, e_{t-2}) (1.0s semantic jump)
  2. mnv3_drift_5s           : causal past-5s rolling mean of 1-step cosine change (shift 1, window 10)
  3. vis_novelty_burst_ratio : clip(mnv3_novelty_1s / (mnv3_drift_5s + 1e-4), 0, 10)
  4. face_exposure_5s        : causal past-5s rolling mean of max_face_area_ratio (shift 1, window 10)
  5. face_sudden_intrusion   : max(0, face_area(t) - rolling_max(face_area, window=6, shift=1))
  6. vis_shock_first_impulse : max(0, visual_shock(t) - rolling_max(visual_shock, window=6, shift=1))

Usage:
    python new_version/src/suddenness_features.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

SEMANTIC_CSV = PROJECT_ROOT / "data" / "trainGPU_v2_semantic.csv"
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "precursor_features" / "embeddings"
HITL_LABELED_CSV = PROJECT_ROOT / "reports" / "hitl_review_top100_labeled.csv"
CACHE_PARQUET = PROJECT_ROOT / "outputs" / "v21_track1" / "suddenness_features_6d.parquet"

SUDDENNESS_COLS: Tuple[str, ...] = (
    "mnv3_novelty_1s",
    "mnv3_drift_5s",
    "vis_novelty_burst_ratio",
    "face_exposure_5s",
    "face_sudden_intrusion",
    "vis_shock_first_impulse",
)

SUDDENNESS_META_TOP3: Tuple[str, ...] = (
    "vis_novelty_burst_ratio",
    "face_sudden_intrusion",
    "face_exposure_5s",
)


def _ts_to_key(ts: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(ts, dtype=np.float64) * 10.0).astype(np.int64)


def compute_video_suddenness(
    emb: np.ndarray,
    face_area: np.ndarray,
    visual_shock: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute strictly causal 6D suddenness features for a single sorted video timeline.

    Parameters
    ----------
    emb : (T, D) float array (MobileNetV3 embeddings)
    face_area : (T,) float array (max_face_area_ratio)
    visual_shock : (T,) float array (visual_shock)

    Returns
    -------
    out : (T, 6) float32 array in SUDDENNESS_COLS order.
    """
    e = np.asarray(emb, dtype=np.float32)
    fa = np.asarray(face_area, dtype=np.float32)
    vs = np.asarray(visual_shock, dtype=np.float32)
    T = len(fa)
    assert e.shape[0] == T and vs.shape[0] == T
    out = np.zeros((T, 6), dtype=np.float32)
    if T == 0:
        return out

    # Unit-normalize MobileNetV3 embeddings safely
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    u = e / (norms + eps)

    # 1) mnv3_novelty_1s: 1 - cos(e_t, e_{t-2})
    nov_1s = np.zeros(T, dtype=np.float32)
    if T >= 2:
        nov_1s[1] = np.clip(1.0 - float(np.dot(u[1], u[0])), 0.0, 2.0)
    if T >= 3:
        cos2 = np.sum(u[2:] * u[:-2], axis=1)
        nov_1s[2:] = np.clip(1.0 - cos2, 0.0, 2.0)

    # 2) mnv3_drift_5s: causal rolling mean of 1-step cosine change over [t-10 .. t-1]
    d1 = np.zeros(T, dtype=np.float32)
    if T >= 2:
        cos1 = np.sum(u[1:] * u[:-1], axis=1)
        d1[1:] = np.clip(1.0 - cos1, 0.0, 2.0)
    drift_5s = (
        pd.Series(d1, dtype=np.float64)
        .shift(1)
        .rolling(window=10, min_periods=1)
        .mean()
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    # 3) vis_novelty_burst_ratio
    burst = np.clip(nov_1s / (drift_5s + 1e-4), 0.0, 10.0).astype(np.float32)

    # 4) face_exposure_5s: causal past 5.0s rolling mean (shift=1, window=10)
    face_exp = (
        pd.Series(fa, dtype=np.float64)
        .shift(1)
        .rolling(window=10, min_periods=1)
        .mean()
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )

    # 5) face_sudden_intrusion: max(0, face_area(t) - rolling_max(face_area, window=6, shift=1))
    face_past3_max = (
        pd.Series(fa, dtype=np.float64)
        .shift(1)
        .rolling(window=6, min_periods=1)
        .max()
        .to_numpy(dtype=np.float32)
    )
    face_intr = np.zeros(T, dtype=np.float32)
    if T >= 2:
        face_intr[1:] = np.maximum(0.0, fa[1:] - face_past3_max[1:])

    # 6) vis_shock_first_impulse: max(0, visual_shock(t) - rolling_max(visual_shock, window=6, shift=1))
    vs_past3_max = (
        pd.Series(vs, dtype=np.float64)
        .shift(1)
        .rolling(window=6, min_periods=1)
        .max()
        .to_numpy(dtype=np.float32)
    )
    vs_imp = np.zeros(T, dtype=np.float32)
    if T >= 2:
        vs_imp[1:] = np.maximum(0.0, vs[1:] - vs_past3_max[1:])

    out[:, 0] = nov_1s
    out[:, 1] = drift_5s
    out[:, 2] = burst
    out[:, 3] = face_exp
    out[:, 4] = face_intr
    out[:, 5] = vs_imp
    return out


def verify_causality_unit_test() -> float:
    """Perturb frames > t and assert exact 0.000000 difference at frames <= t."""
    rng = np.random.default_rng(42)
    T, D = 120, 576
    emb = rng.standard_normal((T, D)).astype(np.float32)
    fa = rng.uniform(0.0, 0.3, size=T).astype(np.float32)
    vs = rng.uniform(0.0, 5.0, size=T).astype(np.float32)

    base = compute_video_suddenness(emb, fa, vs)
    max_diff = 0.0
    for t_cut in (0, 1, 2, 10, 50, 99):
        emb_p = emb.copy()
        fa_p = fa.copy()
        vs_p = vs.copy()
        emb_p[t_cut + 1:] = rng.standard_normal((T - t_cut - 1, D)).astype(np.float32) * 50.0
        fa_p[t_cut + 1:] = 999.0
        vs_p[t_cut + 1:] = 999.0
        pert = compute_video_suddenness(emb_p, fa_p, vs_p)
        diff = float(np.max(np.abs(base[: t_cut + 1] - pert[: t_cut + 1])))
        max_diff = max(max_diff, diff)
    assert max_diff == 0.0, f"CAUSALITY VIOLATION! max_diff={max_diff}"
    return max_diff


def build_all_suddenness_table(force_rebuild: bool = False) -> pd.DataFrame:
    """Build or load the 250-video 6D strictly causal suddenness table."""
    if CACHE_PARQUET.exists() and not force_rebuild:
        return pd.read_parquet(CACHE_PARQUET)

    t0 = time.perf_counter()
    df = pd.read_csv(
        SEMANTIC_CSV,
        usecols=["video_id", "timestamp_sec", "max_face_area_ratio", "visual_shock"],
    )
    df["video_id"] = df["video_id"].astype(str)
    df = df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    out_mat = np.empty((n, 6), dtype=np.float32)

    vids = df["video_id"].to_numpy()
    ts_keys = _ts_to_key(df["timestamp_sec"].to_numpy(dtype=np.float64))
    fa_all = df["max_face_area_ratio"].to_numpy(dtype=np.float32)
    vs_all = df["visual_shock"].to_numpy(dtype=np.float32)

    starts = [0] + [i for i in range(1, n) if vids[i] != vids[i - 1]]
    ends = starts[1:] + [n]

    for s, e in zip(starts, ends):
        vid = str(vids[s])
        npz_path = EMBEDDINGS_DIR / f"{vid}_mnv3.npz"
        with np.load(npz_path) as z:
            z_keys = _ts_to_key(z["timestamp_sec"])
            z_emb = z["emb"].astype(np.float32, copy=False)
        req_keys = ts_keys[s:e]
        if req_keys.shape[0] == z_keys.shape[0] and np.array_equal(req_keys, z_keys):
            emb_seg = z_emb
        else:
            pos = np.searchsorted(z_keys, req_keys)
            if np.any(pos >= len(z_keys)) or not np.array_equal(z_keys[pos], req_keys):
                raise ValueError(f"MNv3 timestamp alignment mismatch for {vid}")
            emb_seg = z_emb[pos]
        out_mat[s:e] = compute_video_suddenness(emb_seg, fa_all[s:e], vs_all[s:e])

    if not np.isfinite(out_mat).all():
        raise ValueError("Non-finite values in suddenness features!")

    res = pd.DataFrame(
        {
            "video_id": df["video_id"],
            "timestamp_sec": df["timestamp_sec"].astype(np.float64),
        }
    )
    for i, col in enumerate(SUDDENNESS_COLS):
        res[col] = out_mat[:, i]

    CACHE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(CACHE_PARQUET, index=False)
    print(f"[Track1] Built 6D suddenness table ({len(res)} rows) -> {CACHE_PARQUET} in {time.perf_counter()-t0:.2f}s")
    return res


def merge_suddenness_cols(
    df: pd.DataFrame,
    sudd_table: pd.DataFrame,
    cols: Tuple[str, ...] = SUDDENNESS_COLS,
) -> np.ndarray:
    """Strict (video_id, ts_key) left-merge returning float32 matrix with 0 NaNs."""
    s_tab = sudd_table.copy()
    if "ts_key" not in s_tab.columns:
        s_tab["ts_key"] = _ts_to_key(s_tab["timestamp_sec"].to_numpy(dtype=np.float64))
    keys = pd.DataFrame(
        {
            "video_id": df["video_id"].astype(str).to_numpy(),
            "ts_key": _ts_to_key(df["timestamp_sec"].to_numpy(dtype=np.float64)),
        }
    )
    merged = keys.merge(
        s_tab[["video_id", "ts_key"] + list(cols)],
        on=["video_id", "ts_key"],
        how="left",
        validate="many_to_one",
    )
    arr = merged[list(cols)].to_numpy(dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("NaN/Inf detected after merging suddenness features!")
    return arr


def audit_hitl_univariate_separation(sudd_df: pd.DataFrame) -> Dict[str, Any]:
    """Report univariate AUROC & medians on true_scare vs (false_label + hard_neg) from HITL top-100."""
    hitl = pd.read_csv(HITL_LABELED_CSV)
    hitl = hitl[hitl["human_label"].isin(["true_scare", "false_label", "hard_neg"])].copy()
    hitl["y_bin"] = (hitl["human_label"] == "true_scare").astype(int)

    # Match nearest 0.5s frame (or max over [t-0.5, t+0.5] for peak-aligned impulse)
    s_tab = sudd_df.copy()
    s_tab["ts_key"] = _ts_to_key(s_tab["timestamp_sec"].to_numpy(dtype=np.float64))
    hitl["ts_key"] = _ts_to_key(np.round(hitl["timestamp_sec"].to_numpy(dtype=np.float64) * 2.0) / 2.0)
    m = hitl.merge(s_tab[["video_id", "ts_key"] + list(SUDDENNESS_COLS)], on=["video_id", "ts_key"], how="left")

    y = m["y_bin"].to_numpy()
    report: Dict[str, Any] = {
        "n_true_scare": int(y.sum()),
        "n_non_scare": int((y == 0).sum()),
        "features": {},
    }
    print(f"\n=== Track 1 Univariate Separation on HITL Top-100 (true_scare={y.sum()} vs non_scare={(y==0).sum()}) ===")
    for col in SUDDENNESS_COLS:
        vals = m[col].to_numpy(dtype=np.float64)
        auc = float(roc_auc_score(y, vals))
        med_pos = float(np.median(vals[y == 1]))
        med_neg = float(np.median(vals[y == 0]))
        mean_pos = float(np.mean(vals[y == 1]))
        mean_neg = float(np.mean(vals[y == 0]))
        report["features"][col] = {
            "auroc": round(auc, 4),
            "median_true_scare": round(med_pos, 5),
            "median_non_scare": round(med_neg, 5),
            "mean_true_scare": round(mean_pos, 5),
            "mean_non_scare": round(mean_neg, 5),
        }
        print(
            f"  {col:26s}: AUROC={auc:.4f} | med(pos)={med_pos:.5f} vs med(neg)={med_neg:.5f} "
            f"| mean(pos)={mean_pos:.5f} vs mean(neg)={mean_neg:.5f}"
        )
    return report


def main() -> None:
    max_diff = verify_causality_unit_test()
    print(f"[CAUSALITY UNIT TEST PASS] max_abs_diff when perturbing frames > t: {max_diff:.6f}")

    sudd_df = build_all_suddenness_table(force_rebuild=True)
    sep = audit_hitl_univariate_separation(sudd_df)
    out_json = PROJECT_ROOT / "outputs" / "v21_track1" / "suddenness_univariate_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"causality_max_diff": max_diff, "hitl_separation": sep}, f, indent=2)
    print(f"[Track1] Saved audit -> {out_json}")


if __name__ == "__main__":
    main()
