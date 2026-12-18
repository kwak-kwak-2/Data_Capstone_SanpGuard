"""Track B-1: Self-Supervised Causal Surprise Residual Extractor (3D).

For each fold k in contracts/fold_splits.json (0..4):
- Fits log1p + RobustScaler strictly on TRAIN videos' frames only (30D: audio_cols + video_cols).
- Trains a 1-layer causal GRU predictor unsupervised on TRAIN videos' full timelines only
  to predict step-t scaled audio+video features from the past 20 steps (10.0s).
- Computes strictly causal L2 residuals (`surprise_aud`, `surprise_vis`, `surprise_joint`)
  for all frames of all 250 videos using fold k's predictor.
- Writes `contracts/surprise_fold{k}.parquet` with parquet schema metadata `fold=str(k)`.
- Benchmarks CPU 1-step latency with `torch.set_num_threads(1)`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler


SEED = 42
HIST_STEPS = 20  # 10.0s at 2 FPS
HIDDEN_DIM = 64
EPOCHS = 12
BATCH_SIZE = 256
LR = 1e-3
CLIP_VAL = 5.0


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CausalSurpriseGRU(nn.Module):
    """1-layer causal GRU predicting step-t features from past 20 steps."""

    def __init__(self, in_dim: int, hidden_dim: int = HIDDEN_DIM) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.head = nn.Linear(hidden_dim, in_dim)

    def forward(self, x_hist: torch.Tensor) -> torch.Tensor:
        # x_hist: (B, L, D), strictly causal sequence up to t-1
        out, _ = self.gru(x_hist)
        return self.head(out)


def preprocess_features(
    df: pd.DataFrame,
    feature_cols: List[str],
    log1p_cols: List[str],
    train_mask: np.ndarray,
) -> Tuple[np.ndarray, RobustScaler]:
    """Apply log1p on skewed cols, fit RobustScaler on train_mask only, clip [-5, 5]."""
    X = df[feature_cols].to_numpy(dtype=np.float32, copy=True)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    col_to_idx = {c: i for i, c in enumerate(feature_cols)}
    for c in log1p_cols:
        if c in col_to_idx:
            j = col_to_idx[c]
            X[:, j] = np.log1p(np.maximum(X[:, j], 0.0))

    scaler = RobustScaler()
    scaler.fit(X[train_mask])
    X_scaled = scaler.transform(X).astype(np.float32)
    X_scaled = np.clip(X_scaled, -CLIP_VAL, CLIP_VAL)
    return X_scaled, scaler


def build_video_slices(df: pd.DataFrame) -> Dict[str, Tuple[int, int]]:
    """Map video_id -> (start_idx, end_idx) assuming rows are grouped by video_id."""
    vids = df["video_id"].to_numpy()
    slices: Dict[str, Tuple[int, int]] = {}
    n = len(vids)
    i = 0
    while i < n:
        vid = str(vids[i])
        j = i + 1
        while j < n and vids[j] == vid:
            j += 1
        if vid in slices:
            raise ValueError(f"Non-contiguous video_id {vid} in trainGPU_v2.csv")
        slices[vid] = (i, j)
        i = j
    return slices


def build_train_chunks(
    X_scaled: np.ndarray,
    video_slices: Dict[str, Tuple[int, int]],
    train_vids: List[str],
    seq_len: int = HIST_STEPS,
    stride: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal next-step prediction chunks (x[s:s+L] -> y[s+1:s+L+1]) from train videos only."""
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    for vid in train_vids:
        s0, s1 = video_slices[vid]
        arr = X_scaled[s0:s1]
        T = len(arr)
        if T <= 1:
            continue
        # Left-pad by 1 zero step so step 0 isn't leaked and all steps can be predicted
        for start in range(0, max(1, T - seq_len), stride):
            end = start + seq_len
            if end >= T:
                end = T - 1
                start = max(0, end - seq_len)
            L = end - start
            if L <= 0:
                continue
            x_seg = arr[start:end]
            y_seg = arr[start + 1 : end + 1]
            if L < seq_len:
                pad_len = seq_len - L
                x_seg = np.pad(x_seg, ((pad_len, 0), (0, 0)), mode="constant")
                y_seg = np.pad(y_seg, ((pad_len, 0), (0, 0)), mode="constant")
            xs.append(x_seg)
            ys.append(y_seg)
    return np.stack(xs, axis=0), np.stack(ys, axis=0)


@torch.no_grad()
def predict_video_causal_20step(
    model: CausalSurpriseGRU,
    arr: np.ndarray,
    device: torch.device,
    hist_steps: int = HIST_STEPS,
    batch_size: int = 2048,
) -> np.ndarray:
    """Strictly causal 20-step-window prediction for every step t in [0..T-1].

    For step t, input is strictly arr[max(0, t-hist_steps) : t] left-padded with zeros to length hist_steps.
    """
    T, D = arr.shape
    preds = np.zeros((T, D), dtype=np.float32)
    if T <= 1:
        return preds

    # Build sliding windows using zero-padded prefix: padded[t : t + hist_steps] == arr[t-hist_steps : t]
    padded = np.zeros((T + hist_steps, D), dtype=np.float32)
    padded[hist_steps:] = arr
    # Indices t = 1..T-1 (step t=0 has no prior history -> residual set to 0)
    # Using numpy stride_tricks for zero-copy views
    stride_t, stride_d = padded.strides
    windows = np.lib.stride_tricks.as_strided(
        padded,
        shape=(T, hist_steps, D),
        strides=(stride_t, stride_t, stride_d),
    )

    model.eval()
    for b0 in range(1, T, batch_size):
        b1 = min(T, b0 + batch_size)
        xb = torch.from_numpy(np.ascontiguousarray(windows[b0:b1])).to(device)
        out = model(xb)[:, -1, :]  # prediction for step t from [t-20 .. t-1]
        preds[b0:b1] = out.cpu().numpy()

    # Step 0 has no prior steps; set pred[0] = arr[0] so residual at t=0 is 0.0
    preds[0] = arr[0]
    return preds


def train_one_fold(
    fold_id: int,
    df: pd.DataFrame,
    video_slices: Dict[str, Tuple[int, int]],
    train_vids: List[str],
    val_vids: List[str],
    audio_cols: List[str],
    video_cols: List[str],
    log1p_cols: List[str],
    device: torch.device,
    out_path: Path,
) -> Tuple[CausalSurpriseGRU, Dict[str, float]]:
    set_seed(SEED + fold_id)
    feature_cols = audio_cols + video_cols
    n_aud = len(audio_cols)
    n_tot = len(feature_cols)

    train_vid_set = set(train_vids)
    train_mask = df["video_id"].isin(train_vid_set).to_numpy()
    val_vid_set = set(val_vids)
    val_mask = df["video_id"].isin(val_vid_set).to_numpy()

    X_scaled, _ = preprocess_features(df, feature_cols, log1p_cols, train_mask)
    X_tr, Y_tr = build_train_chunks(X_scaled, video_slices, train_vids, seq_len=HIST_STEPS, stride=5)

    model = CausalSurpriseGRU(in_dim=n_tot, hidden_dim=HIDDEN_DIM).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()

    n_samples = len(X_tr)
    rng = np.random.default_rng(SEED + fold_id)
    t0 = time.perf_counter()

    model.train()
    final_loss = 0.0
    for epoch in range(EPOCHS):
        perm = rng.permutation(n_samples)
        ep_loss = 0.0
        n_batches = 0
        for b0 in range(0, n_samples, BATCH_SIZE):
            idx = perm[b0 : b0 + BATCH_SIZE]
            xb = torch.from_numpy(X_tr[idx]).to(device)
            yb = torch.from_numpy(Y_tr[idx]).to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_loss = ep_loss / max(1, n_batches)

    train_sec = time.perf_counter() - t0

    # Infer strictly causal 20-step residuals for ALL 250 videos
    n_rows = len(df)
    surprise_aud = np.zeros(n_rows, dtype=np.float32)
    surprise_vis = np.zeros(n_rows, dtype=np.float32)
    surprise_joint = np.zeros(n_rows, dtype=np.float32)

    for vid, (s0, s1) in video_slices.items():
        arr = X_scaled[s0:s1]
        preds = predict_video_causal_20step(model, arr, device=device, hist_steps=HIST_STEPS)
        diff = arr - preds
        diff_aud = diff[:, :n_aud]
        diff_vis = diff[:, n_aud:]
        surprise_aud[s0:s1] = np.linalg.norm(diff_aud, axis=1).astype(np.float32)
        surprise_vis[s0:s1] = np.linalg.norm(diff_vis, axis=1).astype(np.float32)
        surprise_joint[s0:s1] = np.linalg.norm(diff, axis=1).astype(np.float32)

    out_df = pd.DataFrame(
        {
            "video_id": df["video_id"].astype(str),
            "timestamp_sec": df["timestamp_sec"].astype(np.float64),
            "surprise_aud": surprise_aud,
            "surprise_vis": surprise_vis,
            "surprise_joint": surprise_joint,
        }
    )

    table = pa.Table.from_pandas(out_df, preserve_index=False)
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[b"fold"] = str(fold_id).encode("utf-8")
    existing_meta[b"hist_steps"] = str(HIST_STEPS).encode("utf-8")
    existing_meta[b"hidden_dim"] = str(HIDDEN_DIM).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)
    pq.write_table(table, out_path, compression="snappy")

    # Sanity stats: val vs train mean residual & onset vs non-onset ratio on val
    onset = df["is_jumpscare_onset"].to_numpy()
    val_pos = val_mask & (onset == 1)
    val_neg = val_mask & (onset == 0)
    stats = {
        "fold": fold_id,
        "train_mse": round(final_loss, 5),
        "train_sec": round(train_sec, 2),
        "val_mean_joint": round(float(surprise_joint[val_mask].mean()), 4),
        "val_onset_mean_joint": round(float(surprise_joint[val_pos].mean()), 4),
        "val_non_onset_mean_joint": round(float(surprise_joint[val_neg].mean()), 4),
        "val_onset_mean_aud": round(float(surprise_aud[val_pos].mean()), 4),
        "val_onset_mean_vis": round(float(surprise_vis[val_pos].mean()), 4),
    }
    print(f"[Fold {fold_id}] {stats} -> {out_path.name}")
    return model, stats


def benchmark_cpu_latency(model: CausalSurpriseGRU, in_dim: int, hist_steps: int = HIST_STEPS) -> Dict[str, float]:
    """Benchmark 1-step CPU latency with torch CPU threads=1 (both 20-step window and stateful 1-step)."""
    torch.set_num_threads(1)
    model_cpu = model.to("cpu").eval()

    x_win = torch.randn(1, hist_steps, in_dim, dtype=torch.float32)
    x_one = torch.randn(1, 1, in_dim, dtype=torch.float32)
    h0 = torch.zeros(1, 1, HIDDEN_DIM, dtype=torch.float32)

    with torch.no_grad():
        for _ in range(50):
            _ = model_cpu(x_win)[:, -1, :]
        t_win = []
        for _ in range(500):
            t0 = time.perf_counter()
            _ = model_cpu(x_win)[:, -1, :]
            t_win.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(50):
            out, h = model_cpu.gru(x_one, h0)
            _ = model_cpu.head(out)
        t_step = []
        for _ in range(500):
            t0 = time.perf_counter()
            out, h = model_cpu.gru(x_one, h0)
            _ = model_cpu.head(out)
            t_step.append((time.perf_counter() - t0) * 1000.0)

    return {
        "cpu_1step_window20_mean_ms": round(float(np.mean(t_win)), 4),
        "cpu_1step_window20_p95_ms": round(float(np.percentile(t_win, 95)), 4),
        "cpu_1step_stateful_mean_ms": round(float(np.mean(t_step)), 4),
        "cpu_1step_stateful_p95_ms": round(float(np.percentile(t_step, 95)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B-1 Self-Supervised Causal Surprise Residual")
    parser.add_argument("--root", type=str, default=None, help="Project root (default: parent of src/)")
    args = parser.parse_args()

    root = Path(args.root) if args.root else Path(__file__).resolve().parent.parent
    set_seed(SEED)

    with open(root / "contracts" / "feature_whitelist.json", "r", encoding="utf-8") as f:
        wl = json.load(f)
    with open(root / "contracts" / "fold_splits.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    audio_cols: List[str] = wl["audio_cols"]
    video_cols: List[str] = wl["video_cols"]
    log1p_cols: List[str] = wl["log1p_skew_cols"]
    need_cols = ["video_id", "timestamp_sec", "is_jumpscare_onset"] + audio_cols + video_cols

    print(f"[Surprise] Loading trainGPU_v2.csv ({len(audio_cols)} audio + {len(video_cols)} video = {len(audio_cols)+len(video_cols)}D)...")
    df = pd.read_csv(root / "data" / "trainGPU_v2.csv", usecols=need_cols)
    video_slices = build_video_slices(df)
    print(f"[Surprise] Loaded {len(df)} rows across {len(video_slices)} videos.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Surprise] Training device: {device}")

    all_stats = []
    bench_res = None
    for fold_info in splits["folds"]:
        k = int(fold_info["fold"])
        out_path = root / "contracts" / f"surprise_fold{k}.parquet"
        model, stats = train_one_fold(
            fold_id=k,
            df=df,
            video_slices=video_slices,
            train_vids=fold_info["train_video_ids"],
            val_vids=fold_info["val_video_ids"],
            audio_cols=audio_cols,
            video_cols=video_cols,
            log1p_cols=log1p_cols,
            device=device,
            out_path=out_path,
        )
        all_stats.append(stats)
        if k == 0:
            bench_res = benchmark_cpu_latency(model, in_dim=len(audio_cols) + len(video_cols))
            print(f"[Surprise] CPU Latency (threads=1): {bench_res}")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = root / "data" / "precursor_features" / "surprise_benchmark.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"folds": all_stats, "cpu_latency": bench_res}, f, indent=2)
    print(f"[Surprise] Done! Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
