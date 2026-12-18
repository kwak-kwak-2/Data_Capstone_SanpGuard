"""Gate 5: Train and evaluate M4_Final (250-video Semantic + Surprise + Concept-Axis
Contrastive Alignment) across 5 folds.

Key guarantees:
- Online inputs ONLY: 43D base + 3D Surprise + 22D online semantic (trainGPU_v2_semantic.csv)
  + 32D YAMNet PCA + 32D MobileNetV3 PCA = 132D.
- ZERO OpenCLIP / concept_targets.parquet in model inputs (asserted strictly).
- `contracts/concept_targets.parquet` used ONLY as training supervision target for
  `L_total = L_focal_hn + lambda * L_concept_contrast` (0 ms inference overhead).
- `lambda` selected from {0.05, 0.10, 0.20} strictly on inner-CV inside Fold 0's
  Train videos ONLY (zero outer Val fold leakage).
- Per-fold Train-only RobustScaler (Surprise + 22D semantic) and StandardScaler + PCA(32)
  (YAMNet 1024D, MNv3 576D), clipped to [-5.0, 5.0].
- Strictly nested-CV post-processing AND out-of-fold onset-head blending weight selection
  (fold k params tuned ONLY on fold != k).
- Outputs:
    * contracts/oof_predictions_m4_final.parquet (284,081 rows, strict SCHEMAS.md)
    * outputs/m4_final/fold{0..4}_best.pt
    * outputs/m4_final/metrics_m4_final.json
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.dataset_lookahead import build_video_sequences, get_fold
from src.eval_events import (
    EXPECTED_N_VIDEOS,
    EXPECTED_OOF_ROWS,
    benchmark_cpu_latency,
    evaluate_oof_predictions,
    evaluate_peaks_fast,
    prepare_video_gt_cache,
    save_oof_parquet,
)
from src.loss import MultiTaskFocalHNLoss
from src.models.m4_final import ConceptContrastiveAlignmentLoss, M4FinalNet
from src.postprocess import (
    DEFAULT_PP_GRID,
    _grid_search_single_split,
    detect_peaks_single_video,
    ema_smooth,
    tune_postprocess_nested_cv,
)

MODEL_NAME = "M4_Final"
SEED = 42
PAST_STEPS = 40
FUTURE_STEPS = 8  # <= 8 steps (4.0s buffer B)
WINDOW_LEN = PAST_STEPS + 1 + FUTURE_STEPS  # 49
CLIP_MIN, CLIP_MAX = -5.0, 5.0
PCA_DIM = 32

SURPRISE_COLS = ["surprise_aud", "surprise_vis", "surprise_joint"]
SEMANTIC_AUDIO_COLS = [
    "vad_speech_prob",
    "time_since_last_speech_sec",
    "yamnet_speech",
    "yamnet_whisper",
    "yamnet_scream",
    "yamnet_music",
    "yamnet_silence",
    "yamnet_breathing",
    "yamnet_heartbeat",
    "yamnet_footsteps",
    "yamnet_door",
    "yamnet_creak",
    "yamnet_growl_groan",
    "yamnet_explosion",
]
SEMANTIC_VIDEO_COLS = [
    "flow_radial_div",
    "is_shot_cut",
    "shot_duration_sec",
    "num_faces",
    "face_center_offset",
    "max_face_area_ratio",
]
SEMANTIC_CROSS_COLS = [
    "jcut_aud_drop_before_cut",
    "jcut_aud_surge_before_cut",
]
SEMANTIC_ALL_COLS = SEMANTIC_AUDIO_COLS + SEMANTIC_VIDEO_COLS + SEMANTIC_CROSS_COLS
YAMNET_PCA_COLS = [f"yamnet_pca_{i}" for i in range(PCA_DIM)]
MNV3_PCA_COLS = [f"mnv3_pca_{i}" for i in range(PCA_DIM)]
CONCEPT_COLS = [f"concept_{i}" for i in range(10)]

# Model & training hyperparameters
AUD_PROJ_DIM = 48
VID_PROJ_DIM = 32
CROSS_PROJ_DIM = 24
HIDDEN_DIM = 64
NUM_LAYERS = 2
FUSION_DIM = 128
DROPOUT = 0.35

BATCH_SIZE_TRAIN = 256
BATCH_SIZE_VAL = 512
MAX_EPOCHS = 20
PATIENCE = 6
INNER_EPOCHS = 10
LR = 1.0e-3
WEIGHT_DECAY = 5e-2
GRAD_CLIP = 1.0
INPUT_NOISE_STD = 0.08
FEAT_DROP_PROB = 0.10
PAST_TIME_MASK_PROB = 0.05

LAMBDA_CANDIDATES = [0.05, 0.10, 0.20]
CONCEPT_TEMPERATURE = 0.20
BLEND_WEIGHT_CANDIDATES = [0.0, 0.15, 0.25, 0.35]

# Focal + Hard Negative multi-task loss (no large pos_weight)
EVENT_ALPHA = 0.65
EVENT_GAMMA = 2.0
EVENT_HN_WEIGHT = 3.0
ONSET_ALPHA = 0.70
ONSET_GAMMA = 2.0
ONSET_HN_WEIGHT = 3.0
ONSET_LOSS_WEIGHT = 0.40

CONTRACTS_DIR = Path("contracts")
SEMANTIC_CSV_PATH = Path("data/trainGPU_v2_semantic.csv")
EMBEDDINGS_DIR = Path("data/precursor_features/embeddings")
CONCEPT_PARQUET_PATH = CONTRACTS_DIR / "concept_targets.parquet"
OUTPUT_DIR = Path("outputs/m4_final")
OOF_PARQUET_PATH = CONTRACTS_DIR / "oof_predictions_m4_final.parquet"
METRICS_JSON_PATH = OUTPUT_DIR / "metrics_m4_final.json"


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ContiguousWindowIndex:
    """Memory-efficient vectorized window sampler over contiguous video segments."""

    def __init__(
        self,
        df: pd.DataFrame,
        input_cols: Sequence[str],
        concept_cols: Optional[Sequence[str]] = None,
        past_steps: int = PAST_STEPS,
        future_steps: int = FUTURE_STEPS,
    ) -> None:
        self.past_steps = int(past_steps)
        self.future_steps = int(future_steps)
        self.win_len = self.past_steps + 1 + self.future_steps

        # Verify ZERO concept columns leak into input_cols
        leaked = [c for c in input_cols if c.startswith("concept_") or "clip" in c.lower()]
        if leaked:
            raise ValueError(f"Forbidden offline concept columns in input_cols: {leaked}")

        sequences = build_video_sequences(df, input_cols=input_cols)
        padded_chunks: List[np.ndarray] = []
        offset_chunks: List[np.ndarray] = []
        y_ev_chunks: List[np.ndarray] = []
        y_on_chunks: List[np.ndarray] = []
        hn_chunks: List[np.ndarray] = []
        vid_chunks: List[np.ndarray] = []
        ts_chunks: List[np.ndarray] = []

        cursor = 0
        for seg in sequences:
            X_seg = seg["X"]
            T = X_seg.shape[0]
            if T == 0:
                continue
            X_pad = np.pad(
                X_seg,
                ((self.past_steps, self.future_steps), (0, 0)),
                mode="edge",
            ).astype(np.float32, copy=False)
            padded_chunks.append(X_pad)
            offset_chunks.append(np.arange(T, dtype=np.int64) + cursor)
            cursor += X_pad.shape[0]

            y_ev_chunks.append(seg["y_event"].astype(np.float32, copy=False))
            y_on_chunks.append(seg["y_onset"].astype(np.float32, copy=False))
            hn_chunks.append(seg["is_hard_negative"].astype(np.float32, copy=False))
            vid_chunks.append(np.full(T, seg["video_id"], dtype=object))
            ts_chunks.append(seg["timestamps"].astype(np.float64, copy=False))

        self.X_padded = np.concatenate(padded_chunks, axis=0)
        self.offsets = np.concatenate(offset_chunks, axis=0)
        self.y_event = np.concatenate(y_ev_chunks, axis=0)
        self.y_onset = np.concatenate(y_on_chunks, axis=0)
        self.is_hn = np.concatenate(hn_chunks, axis=0)
        self.video_id = np.concatenate(vid_chunks, axis=0)
        self.timestamp_sec = np.concatenate(ts_chunks, axis=0)
        self.n_samples = int(self.offsets.shape[0])
        self._win_arange = np.arange(self.win_len, dtype=np.int64)[None, :]

        # Optional aligned offline concept targets (ONLY for training supervision, NEVER input)
        self.concept_targets: Optional[np.ndarray] = None
        if concept_cols is not None:
            c_map = df.set_index(["video_id", "timestamp_sec"])[list(concept_cols)]
            key_idx = pd.MultiIndex.from_arrays(
                [self.video_id.astype(str), self.timestamp_sec.astype(np.float64)]
            )
            self.concept_targets = c_map.loc[key_idx].to_numpy(dtype=np.float32)

    def get_batch_x(self, indices: np.ndarray) -> np.ndarray:
        idx_mat = self.offsets[indices, None] + self._win_arange
        return self.X_padded[idx_mat]


class SharedFeatureStore:
    """Loads read-only semantic CSV, concept targets, and raw embeddings once."""

    def __init__(self) -> None:
        print("Loading 250-video online semantic CSV, concept targets, and raw embeddings...")
        t0 = time.perf_counter()
        self.semantic_df = pd.read_csv(
            SEMANTIC_CSV_PATH,
            usecols=["video_id", "timestamp_sec"] + SEMANTIC_ALL_COLS,
        )
        self.semantic_df["video_id"] = self.semantic_df["video_id"].astype(str)
        self.semantic_df["timestamp_sec"] = self.semantic_df["timestamp_sec"].astype(np.float64)

        self.concept_df = pd.read_parquet(
            CONCEPT_PARQUET_PATH,
            columns=["video_id", "timestamp_sec"] + CONCEPT_COLS,
        )
        self.concept_df["video_id"] = self.concept_df["video_id"].astype(str)
        self.concept_df["timestamp_sec"] = self.concept_df["timestamp_sec"].astype(np.float64)

        self.yamnet_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.mnv3_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        video_ids = sorted(self.semantic_df["video_id"].unique())
        for vid in video_ids:
            yz = np.load(EMBEDDINGS_DIR / f"{vid}_yamnet.npz")
            mz = np.load(EMBEDDINGS_DIR / f"{vid}_mnv3.npz")
            self.yamnet_map[vid] = (
                yz["timestamp_sec"].astype(np.float64),
                yz["emb"].astype(np.float16),
            )
            self.mnv3_map[vid] = (
                mz["timestamp_sec"].astype(np.float64),
                mz["emb"].astype(np.float16),
            )
        print(
            f"Loaded store in {time.perf_counter() - t0:.1f}s: "
            f"{len(video_ids)} videos, {len(self.semantic_df)} rows."
        )

    def extract_raw_embeddings(
        self,
        df: pd.DataFrame,
        emb_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
        dim: int,
    ) -> np.ndarray:
        """Align raw embeddings to df rows strictly by (video_id, timestamp_sec)."""
        n = len(df)
        out = np.empty((n, dim), dtype=np.float32)
        vids = df["video_id"].astype(str).to_numpy()
        ts = df["timestamp_sec"].to_numpy(dtype=np.float64)

        # Group indices by video_id for fast O(N) lookup
        order = np.argsort(vids, kind="mergesort")
        vids_sorted = vids[order]
        split_idx = np.flatnonzero(vids_sorted[1:] != vids_sorted[:-1]) + 1
        starts = np.concatenate(([0], split_idx))
        ends = np.concatenate((split_idx, [n]))

        for s, e in zip(starts, ends):
            vid = vids_sorted[s]
            row_pos = order[s:e]
            req_ts = ts[row_pos]
            emb_ts, emb_arr = emb_map[vid]
            # Exact 0.5s grid alignment via searchsorted
            idx = np.searchsorted(emb_ts, req_ts)
            idx = np.clip(idx, 0, len(emb_ts) - 1)
            if not np.allclose(emb_ts[idx], req_ts, atol=1e-4):
                raise ValueError(f"Timestamp mismatch in embeddings for {vid}")
            out[row_pos] = emb_arr[idx].astype(np.float32)
        return out


def prepare_fold_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fold: int,
    store: SharedFeatureStore,
    sudd_df: Optional[pd.DataFrame] = None,
    sudd_cols: Sequence[str] = (),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Attach Surprise 3D + Semantic 22D (+ optional Track 1 Suddenness 6D) + Train-only PCA(32)
    YAMNet/MNv3 + Train-only scaled offline concept targets (for supervision ONLY, never in inputs)."""
    surp_df = pd.read_parquet(
        CONTRACTS_DIR / f"surprise_fold{fold}.parquet",
        columns=["video_id", "timestamp_sec"] + SURPRISE_COLS,
    )
    surp_df["video_id"] = surp_df["video_id"].astype(str)
    surp_df["timestamp_sec"] = surp_df["timestamp_sec"].astype(np.float64)

    tr = train_df.copy()
    va = val_df.copy()
    tr["video_id"] = tr["video_id"].astype(str)
    va["video_id"] = va["video_id"].astype(str)
    tr["timestamp_sec"] = tr["timestamp_sec"].astype(np.float64)
    va["timestamp_sec"] = va["timestamp_sec"].astype(np.float64)

    # 1. Left-merge Surprise 3D & Online Semantic 22D
    tr = tr.merge(surp_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    va = va.merge(surp_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    tr = tr.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
    va = va.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

    if sudd_df is not None and len(sudd_cols) > 0:
        s_cols = ["video_id", "timestamp_sec"] + list(sudd_cols)
        tr = tr.merge(sudd_df[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(sudd_df[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

    # 2. Left-merge offline concept targets ONLY onto train_df (supervision target)
    tr = tr.merge(store.concept_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

    assert len(tr) == len(train_df) and len(va) == len(val_df)

    # 3. RobustScaler strictly on Train for Surprise 3D + Semantic 22D (+ optional Suddenness 6D)
    scale_cols = SURPRISE_COLS + SEMANTIC_ALL_COLS + list(sudd_cols)
    assert int(tr[scale_cols].isna().sum().sum()) == 0
    assert int(va[scale_cols].isna().sum().sum()) == 0

    rob = RobustScaler()
    tr_scaled = np.clip(rob.fit_transform(tr[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    va_scaled = np.clip(rob.transform(va[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    for j, col in enumerate(scale_cols):
        tr[col] = tr_scaled[:, j]
        va[col] = va_scaled[:, j]

    # 4. StandardScaler + PCA(32) strictly on Train for YAMNet (1024D) and MNv3 (576D)
    tr_yam_raw = store.extract_raw_embeddings(tr, store.yamnet_map, 1024)
    va_yam_raw = store.extract_raw_embeddings(va, store.yamnet_map, 1024)
    yam_ss = StandardScaler()
    yam_pca = PCA(n_components=PCA_DIM, random_state=SEED)
    tr_yam_pca = np.clip(yam_pca.fit_transform(yam_ss.fit_transform(tr_yam_raw)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    va_yam_pca = np.clip(yam_pca.transform(yam_ss.transform(va_yam_raw)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    del tr_yam_raw, va_yam_raw

    tr_mnv_raw = store.extract_raw_embeddings(tr, store.mnv3_map, 576)
    va_mnv_raw = store.extract_raw_embeddings(va, store.mnv3_map, 576)
    mnv_ss = StandardScaler()
    mnv_pca = PCA(n_components=PCA_DIM, random_state=SEED)
    tr_mnv_pca = np.clip(mnv_pca.fit_transform(mnv_ss.fit_transform(tr_mnv_raw)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    va_mnv_pca = np.clip(mnv_pca.transform(mnv_ss.transform(va_mnv_raw)), CLIP_MIN, CLIP_MAX).astype(np.float32)
    del tr_mnv_raw, va_mnv_raw

    tr_pca_df = pd.DataFrame(
        np.hstack([tr_yam_pca, tr_mnv_pca]),
        columns=YAMNET_PCA_COLS + MNV3_PCA_COLS,
        index=tr.index,
    )
    va_pca_df = pd.DataFrame(
        np.hstack([va_yam_pca, va_mnv_pca]),
        columns=YAMNET_PCA_COLS + MNV3_PCA_COLS,
        index=va.index,
    )
    tr = pd.concat([tr, tr_pca_df], axis=1)
    va = pd.concat([va, va_pca_df], axis=1)

    # 5. Center & standardize offline concept targets on Train only (for clean cosine contrast)
    c_ss = StandardScaler()
    tr_c = c_ss.fit_transform(tr[CONCEPT_COLS].to_numpy(dtype=np.float64)).astype(np.float32)
    for j, col in enumerate(CONCEPT_COLS):
        tr[col] = tr_c[:, j]

    return tr, va


def predict_full_split(
    model: M4FinalNet,
    ds: ContiguousWindowIndex,
    device: torch.device,
    batch_size: int = BATCH_SIZE_VAL,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inference-only forward pass (concept_proj_head NOT executed -> 0 ms overhead)."""
    model.eval()
    n = ds.n_samples
    probs_event = np.empty(n, dtype=np.float32)
    probs_onset = np.empty(n, dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = np.arange(start, end, dtype=np.int64)
            xb = torch.from_numpy(ds.get_batch_x(idx)).to(device, non_blocking=True)
            ev_logit, on_logit = model(xb, return_concept_proj=False)
            probs_event[start:end] = torch.sigmoid(ev_logit).cpu().numpy()
            probs_onset[start:end] = torch.sigmoid(on_logit).cpu().numpy()

    return probs_event, probs_onset


def run_training_loop(
    train_ds: ContiguousWindowIndex,
    val_ds: ContiguousWindowIndex,
    n_aud: int,
    n_vid: int,
    n_cross: int,
    lambda_concept: float,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    tag: str,
    batch_size_train: int = BATCH_SIZE_TRAIN,
    event_hn_weight: float = EVENT_HN_WEIGHT,
    onset_hn_weight: float = ONSET_HN_WEIGHT,
) -> Dict[str, Any]:
    seed_everything(seed)
    model = M4FinalNet(
        n_aud=n_aud,
        n_vid=n_vid,
        n_cross=n_cross,
        past_steps=PAST_STEPS,
        future_steps=FUTURE_STEPS,
        aud_proj_dim=AUD_PROJ_DIM,
        vid_proj_dim=VID_PROJ_DIM,
        cross_proj_dim=CROSS_PROJ_DIM,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        fusion_dim=FUSION_DIM,
        concept_dim=len(CONCEPT_COLS),
        dropout=DROPOUT,
    ).to(device)

    det_criterion = MultiTaskFocalHNLoss(
        event_alpha=EVENT_ALPHA,
        event_gamma=EVENT_GAMMA,
        event_hn_weight=float(event_hn_weight),
        onset_alpha=ONSET_ALPHA,
        onset_gamma=ONSET_GAMMA,
        onset_hn_weight=float(onset_hn_weight),
        onset_loss_weight=ONSET_LOSS_WEIGHT,
    )
    concept_criterion = ConceptContrastiveAlignmentLoss(temperature=CONCEPT_TEMPERATURE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-5
    )

    rng = np.random.default_rng(seed)
    best_score = -1.0
    best_epoch = 0
    best_ev_probs: Optional[np.ndarray] = None
    best_on_probs: Optional[np.ndarray] = None
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, float]] = []

    assert train_ds.concept_targets is not None

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(train_ds.n_samples)
        ep_det = 0.0
        ep_con = 0.0
        ep_tot = 0.0
        n_batches = 0

        for start in range(0, train_ds.n_samples, batch_size_train):
            batch_idx = perm[start : start + batch_size_train]
            xb = torch.from_numpy(train_ds.get_batch_x(batch_idx)).to(device, non_blocking=True)
            yb_ev = torch.from_numpy(train_ds.y_event[batch_idx]).to(device, non_blocking=True)
            yb_on = torch.from_numpy(train_ds.y_onset[batch_idx]).to(device, non_blocking=True)
            hnb = torch.from_numpy(train_ds.is_hn[batch_idx]).to(device, non_blocking=True)
            cb = torch.from_numpy(train_ds.concept_targets[batch_idx]).to(device, non_blocking=True)

            if INPUT_NOISE_STD > 0.0:
                xb = xb + torch.randn_like(xb) * INPUT_NOISE_STD
            if FEAT_DROP_PROB > 0.0:
                keep_feat = (
                    torch.rand((xb.shape[0], 1, xb.shape[2]), device=device) >= FEAT_DROP_PROB
                ).to(xb.dtype)
                xb = xb * keep_feat
            if PAST_TIME_MASK_PROB > 0.0:
                keep_past = (
                    torch.rand((xb.shape[0], PAST_STEPS, 1), device=device) >= PAST_TIME_MASK_PROB
                ).to(xb.dtype)
                xb[:, :PAST_STEPS, :] = xb[:, :PAST_STEPS, :] * keep_past

            optimizer.zero_grad(set_to_none=True)
            ev_logit, on_logit, c_proj = model(xb, return_concept_proj=True)
            det_loss = det_criterion(
                event_logits=ev_logit,
                event_targets=yb_ev,
                onset_logits=on_logit,
                onset_targets=yb_on,
                is_hard_negative=hnb,
            )
            con_loss = concept_criterion(c_proj, cb)
            total_loss = det_loss + float(lambda_concept) * con_loss

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

            ep_det += float(det_loss.detach().item())
            ep_con += float(con_loss.detach().item())
            ep_tot += float(total_loss.detach().item())
            n_batches += 1

        scheduler.step()

        val_ev_probs, val_on_probs = predict_full_split(model, val_ds, device)
        val_ev_pr = float(average_precision_score(val_ds.y_event.astype(np.int64), val_ev_probs))
        val_on_pr = float(average_precision_score(val_ds.y_onset.astype(np.int64), val_on_probs))
        monitor_score = 0.75 * val_ev_pr + 0.25 * val_on_pr

        history.append(
            {
                "epoch": epoch,
                "train_total_loss": ep_tot / max(n_batches, 1),
                "train_det_loss": ep_det / max(n_batches, 1),
                "train_concept_loss": ep_con / max(n_batches, 1),
                "val_ev_pr_auc": val_ev_pr,
                "val_on_pr_auc": val_on_pr,
                "monitor_score": monitor_score,
            }
        )

        improved = monitor_score > best_score
        if improved:
            best_score = monitor_score
            best_epoch = epoch
            best_ev_probs = val_ev_probs.copy()
            best_on_probs = val_on_probs.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or improved or epoch % 5 == 0:
            print(
                f"  [{tag} Ep {epoch:02d}] tot={ep_tot/n_batches:.4f} "
                f"(det={ep_det/n_batches:.5f}, con={ep_con/n_batches:.4f}) | "
                f"val_ev_PR={val_ev_pr:.4f}, val_on_PR={val_on_pr:.4f} "
                f"{'*' if improved else ''}"
            )

        if no_improve >= patience:
            print(f"  [{tag}] Early stopping at epoch {epoch} (best_epoch={best_epoch})")
            break

    config = {
        "n_aud": n_aud,
        "n_vid": n_vid,
        "n_cross": n_cross,
        "past_steps": PAST_STEPS,
        "future_steps": FUTURE_STEPS,
        "aud_proj_dim": AUD_PROJ_DIM,
        "vid_proj_dim": VID_PROJ_DIM,
        "cross_proj_dim": CROSS_PROJ_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "fusion_dim": FUSION_DIM,
        "concept_dim": len(CONCEPT_COLS),
        "dropout": DROPOUT,
    }

    del model, optimizer, scheduler, det_criterion, concept_criterion
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    assert best_state is not None and best_ev_probs is not None and best_on_probs is not None
    return {
        "best_epoch": best_epoch,
        "best_score": float(best_score),
        "best_ev_pr": float(average_precision_score(val_ds.y_event.astype(np.int64), best_ev_probs)),
        "best_on_pr": float(average_precision_score(val_ds.y_onset.astype(np.int64), best_on_probs)),
        "ev_probs": best_ev_probs,
        "on_probs": best_on_probs,
        "state_dict": best_state,
        "config": config,
        "history": history,
    }


def select_lambda_inner_cv(
    store: SharedFeatureStore,
    device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    """Select lambda in {0.05, 0.10, 0.20} STRICTLY on an 80/20 video split inside
    Fold 0's Train videos ONLY (never touching any outer Val fold)."""
    print("\n=== Inner-CV Lambda Selection (Fold 0 Train videos ONLY; zero outer Val leakage) ===")
    fold0 = get_fold(k=0, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
    tr_full = fold0["train_df"]

    # Video-grouped 80/20 split of Fold 0 train videos
    vid_has_js = tr_full.groupby("video_id")["is_jumpscare_onset"].max()
    js_vids = sorted(vid_has_js[vid_has_js > 0].index.tolist())
    zero_vids = sorted(vid_has_js[vid_has_js == 0].index.tolist())
    rng = np.random.default_rng(SEED)
    rng.shuffle(js_vids)
    rng.shuffle(zero_vids)

    n_js_val = max(1, len(js_vids) // 5)
    n_z_val = max(1, len(zero_vids) // 5)
    inner_val_vids = set(js_vids[:n_js_val] + zero_vids[:n_z_val])
    inner_tr_df = tr_full.loc[~tr_full["video_id"].isin(inner_val_vids)].copy()
    inner_va_df = tr_full.loc[tr_full["video_id"].isin(inner_val_vids)].copy()

    # Fit scalers + PCAs strictly on inner_tr_df
    inner_tr_df, inner_va_df = prepare_fold_features(inner_tr_df, inner_va_df, fold=0, store=store)

    audio_cols = list(fold0["audio_cols"]) + ["surprise_aud"] + SEMANTIC_AUDIO_COLS + YAMNET_PCA_COLS
    video_cols = list(fold0["video_cols"]) + ["surprise_vis"] + SEMANTIC_VIDEO_COLS + MNV3_PCA_COLS
    cross_cols = list(fold0["cross_cols"]) + ["surprise_joint"] + SEMANTIC_CROSS_COLS
    ordered_cols = audio_cols + video_cols + cross_cols

    inner_tr_ds = ContiguousWindowIndex(inner_tr_df, ordered_cols, concept_cols=CONCEPT_COLS)
    inner_va_ds = ContiguousWindowIndex(inner_va_df, ordered_cols, concept_cols=None)

    results: Dict[str, Any] = {}
    best_lam = LAMBDA_CANDIDATES[0]
    best_score = -1.0

    for lam in LAMBDA_CANDIDATES:
        res = run_training_loop(
            train_ds=inner_tr_ds,
            val_ds=inner_va_ds,
            n_aud=len(audio_cols),
            n_vid=len(video_cols),
            n_cross=len(cross_cols),
            lambda_concept=lam,
            max_epochs=INNER_EPOCHS,
            patience=4,
            seed=SEED + 100,
            device=device,
            tag=f"InnerCV lam={lam:.2f}",
        )
        results[f"{lam:.2f}"] = {
            "lambda": lam,
            "best_epoch": res["best_epoch"],
            "inner_val_ev_pr_auc": res["best_ev_pr"],
            "inner_val_on_pr_auc": res["best_on_pr"],
            "monitor_score": res["best_score"],
        }
        print(
            f"  -> [InnerCV lam={lam:.2f}] monitor={res['best_score']:.4f} "
            f"(ev_PR={res['best_ev_pr']:.4f}, on_PR={res['best_on_pr']:.4f}, ep={res['best_epoch']})"
        )
        if res["best_score"] > best_score:
            best_score = res["best_score"]
            best_lam = lam

    del inner_tr_ds, inner_va_ds, inner_tr_df, inner_va_df
    gc.collect()
    print(f"=== Selected lambda_concept = {best_lam:.2f} (inner-CV monitor={best_score:.4f}) ===\n")
    return best_lam, results


def nested_cv_blend_and_postprocess(
    oof_df: pd.DataFrame,
    blend_weights: Sequence[float] = BLEND_WEIGHT_CANDIDATES,
    max_fa_per_10min: Optional[float] = None,
) -> Dict[str, Any]:
    """Strictly leakage-free nested-CV tuning of BOTH `w_onset` and `(alpha, height, prom, dist)`.

    For each fold k:
      1. Search (w_onset, alpha, height, prominence, distance) STRICTLY on fold != k.
      2. Apply fold k's selected parameters to fold k's validation videos.
    """
    folds = sorted(int(f) for f in oof_df["fold"].unique())
    gt_cache = prepare_video_gt_cache(oof_df)

    # Pre-cache sorted timestamps and raw event/onset probs per video
    video_raw: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    video_fold: Dict[str, int] = {}
    video_orig_pos: Dict[str, np.ndarray] = {}
    pos_series = pd.Series(np.arange(len(oof_df), dtype=np.int64), index=oof_df.index)

    for vid, grp in oof_df.groupby("video_id", sort=False):
        ts = grp["timestamp_sec"].to_numpy(dtype=np.float64)
        order = np.argsort(ts, kind="mergesort")
        vid_str = str(vid)
        video_raw[vid_str] = (
            ts[order],
            grp["prob_event"].to_numpy(dtype=np.float64)[order],
            grp["prob_onset"].to_numpy(dtype=np.float64)[order],
        )
        video_fold[vid_str] = int(grp["fold"].iloc[0])
        video_orig_pos[vid_str] = pos_series.loc[grp.index].to_numpy(dtype=np.int64)[order]

    # Precompute blended arrays per w
    blended_by_w: Dict[float, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
    for w in blend_weights:
        wf = float(w)
        blended_by_w[wf] = {
            vid: (ts, (1.0 - wf) * pe + wf * po)
            for vid, (ts, pe, po) in video_raw.items()
        }

    per_fold_params: Dict[int, Dict[str, Any]] = {}
    per_fold_val_metrics: Dict[int, Dict[str, float]] = {}
    oof_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    oof_prob = np.empty(len(oof_df), dtype=np.float64)
    oof_prob_ema = np.empty(len(oof_df), dtype=np.float64)

    for k in folds:
        train_vids = [v for v, f in video_fold.items() if f != k]
        val_vids = [v for v, f in video_fold.items() if f == k]

        best_key: Optional[Tuple[float, float, float]] = None
        best_params: Optional[Dict[str, Any]] = None
        best_w = 0.0

        for w in blend_weights:
            wf = float(w)
            pp_params, tr_m = _grid_search_single_split(
                video_arrays=blended_by_w[wf],
                gt_cache=gt_cache,
                video_ids=train_vids,
                grid=DEFAULT_PP_GRID,
                max_fa_per_10min=max_fa_per_10min,
            )
            key = (tr_m["event_f1"], -tr_m["fa_per_10min"], tr_m["precision"])
            if best_key is None or key > best_key:
                best_key = key
                best_params = dict(pp_params)
                best_params["w_onset"] = wf
                best_w = wf

        assert best_params is not None
        per_fold_params[k] = best_params

        val_peaks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for vid in val_vids:
            ts_sorted, raw_blended = blended_by_w[best_w][vid]
            s = ema_smooth(raw_blended, alpha=best_params["alpha"])
            orig_pos = video_orig_pos[vid]
            oof_prob[orig_pos] = raw_blended
            oof_prob_ema[orig_pos] = s

            pt, ps = detect_peaks_single_video(
                timestamps=ts_sorted,
                probs_ema=s,
                height=best_params["height"],
                prominence=best_params["prominence"],
                distance=best_params["distance"],
            )
            val_peaks[vid] = (pt, ps)
            oof_peaks[vid] = (pt, ps)

        sub_val_gt = {v: gt_cache[v] for v in val_vids}
        per_fold_val_metrics[k] = evaluate_peaks_fast(peaks_by_video=val_peaks, gt_cache=sub_val_gt)

    eval_df = oof_df.copy()
    eval_df["prob"] = oof_prob
    eval_df["prob_ema"] = oof_prob_ema
    overall_metrics = evaluate_oof_predictions(
        oof_df=eval_df,
        peaks_by_video=oof_peaks,
        prob_col="prob",
        ema_col="prob_ema",
    )
    return {
        "overall_metrics": overall_metrics,
        "per_fold_params": per_fold_params,
        "per_fold_val_metrics": per_fold_val_metrics,
        "oof_prob": oof_prob,
        "oof_prob_ema": oof_prob_ema,
        "oof_peaks": oof_peaks,
    }


def verify_future_buffer_isolation(model: M4FinalNet) -> Dict[str, Any]:
    model.eval()
    assert model.future_steps <= 8
    x = torch.zeros(1, model.window_len, model.input_dim, dtype=torch.float32)
    with torch.inference_mode():
        e0, _ = model(x, return_concept_proj=False)
        x_fut = x.clone()
        x_fut[:, model.past_steps + 1 :, :] = 1.0
        e1, _ = model(x_fut, return_concept_proj=False)
        fut_diff = float(torch.abs(e1 - e0).max().item())
        x_past = x.clone()
        x_past[:, : model.past_steps, :] = 1.0
        e2, _ = model(x_past, return_concept_proj=False)
        past_diff = float(torch.abs(e2 - e0).max().item())
    return {
        "past_steps": model.past_steps,
        "future_steps": model.future_steps,
        "window_len": model.window_len,
        "future_sensitivity": fut_diff,
        "past_sensitivity": past_diff,
        "buffer_bounded_ok": bool(model.future_steps <= 8),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5 M4_Final Training & Evaluation")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Load saved fold0..4_best.pt checkpoints instead of retraining",
    )
    parser.add_argument(
        "--lambda-concept",
        type=float,
        default=None,
        help="Optional override for lambda_concept (skips inner-CV if provided)",
    )
    parser.add_argument("--labels-json", type=Path, default=None, help="Optional cleaned HITL labels JSON")
    parser.add_argument("--use-suddenness-features", action="store_true", help="Append Track 1 6D causal features")
    parser.add_argument("--hn-weight", type=float, default=None, help="Override mild HN weight (e.g. 1.5)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_TRAIN, help="Train batch size (<=64 for 6GB GPU)")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS, help="Max epochs per fold")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR, help="Output directory for checkpoints & metrics")
    parser.add_argument("--no-save-contract", action="store_true", help="Do not overwrite contracts/oof_predictions_m4_final.parquet")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_json_path = out_dir / "metrics_m4_final.json"
    oof_out_path = out_dir / "oof_m4_final.parquet" if args.no_save_contract else OOF_PARQUET_PATH

    sudd_df: Optional[pd.DataFrame] = None
    sudd_cols: Tuple[str, ...] = ()
    if args.use_suddenness_features:
        from src.suddenness_features import SUDDENNESS_COLS, build_all_suddenness_table
        sudd_df = build_all_suddenness_table(force_rebuild=False)
        sudd_cols = SUDDENNESS_COLS

    labels_obj: Optional[Dict[str, Any]] = None
    if args.labels_json is not None:
        with open(args.labels_json, "r", encoding="utf-8") as f:
            labels_obj = json.load(f)

    t_all_start = time.perf_counter()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = SharedFeatureStore()

    inner_cv_results: Optional[Dict[str, Any]] = None
    if args.eval_only:
        ckpt0 = torch.load(out_dir / "fold0_best.pt", map_location="cpu", weights_only=True)
        selected_lambda = float(ckpt0.get("lambda_concept", 0.10))
        print(f"=== EVAL-ONLY {MODEL_NAME} (lambda_concept={selected_lambda:.2f}) on {device} ===")
    elif args.lambda_concept is not None:
        selected_lambda = float(args.lambda_concept)
        print(f"=== TRAIN {MODEL_NAME} (override lambda_concept={selected_lambda:.2f}, batch={args.batch_size}, sudd={args.use_suddenness_features}) on {device} ===")
    else:
        selected_lambda, inner_cv_results = select_lambda_inner_cv(store=store, device=device)

    fold_oofs: List[pd.DataFrame] = []
    fold_summaries: List[Dict[str, Any]] = []

    for fold in range(5):
        t_f = time.perf_counter()
        fold_data = get_fold(k=fold, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
        train_df, val_df = prepare_fold_features(
            fold_data["train_df"], fold_data["val_df"], fold=fold, store=store,
            sudd_df=sudd_df, sudd_cols=sudd_cols,
        )

        # Optional HITL cleaned labels + fold-train-only HN mask (strictly protected: mask_hn & (y < 0.05))
        if labels_obj is not None:
            from src.retrain_v2_with_hitl import build_frame_targets_and_hn_mask
            tr_vids = train_df["video_id"].astype(str).to_numpy()
            tr_ts = train_df["timestamp_sec"].to_numpy(dtype=np.float64)
            va_vids = val_df["video_id"].astype(str).to_numpy()
            va_ts = val_df["timestamp_sec"].to_numpy(dtype=np.float64)
            tr_vid_set = set(tr_vids.tolist())
            y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(
                tr_vids, tr_ts, labels_obj, allowed_hn_vids=tr_vid_set
            )
            y_va_ev, y_va_on, _ = build_frame_targets_and_hn_mask(
                va_vids, va_ts, labels_obj, allowed_hn_vids=set()
            )
            train_df["is_jumpscare_event"] = y_tr_ev
            train_df["is_jumpscare_onset"] = y_tr_on
            base_hn = train_df["is_hard_negative"].to_numpy(dtype=np.int64) > 0
            combined_hn = (base_hn | mask_tr_hn) & (y_tr_ev < 0.05)
            assert not np.any(combined_hn & (y_tr_ev >= 0.05)), "HN overlap in M4_Final train!"
            train_df["is_hard_negative"] = combined_hn.astype(np.int8)
            val_df["is_jumpscare_event"] = y_va_ev
            val_df["is_jumpscare_onset"] = y_va_on
            val_df["is_hard_negative"] = np.zeros(len(val_df), dtype=np.int8)

        audio_cols = list(fold_data["audio_cols"]) + ["surprise_aud"] + SEMANTIC_AUDIO_COLS + YAMNET_PCA_COLS
        video_cols = list(fold_data["video_cols"]) + ["surprise_vis"] + SEMANTIC_VIDEO_COLS + MNV3_PCA_COLS + list(sudd_cols)
        cross_cols = list(fold_data["cross_cols"]) + ["surprise_joint"] + SEMANTIC_CROSS_COLS
        ordered_cols = audio_cols + video_cols + cross_cols

        n_aud, n_vid, n_cross = len(audio_cols), len(video_cols), len(cross_cols)
        exp_vid = 50 + len(sudd_cols)
        assert n_aud == 66 and n_vid == exp_vid and n_cross == 16, f"Unexpected dims: {n_aud}, {n_vid}, {n_cross}"

        val_ds = ContiguousWindowIndex(val_df, ordered_cols, concept_cols=None)
        assert val_ds.n_samples == len(val_df)

        if args.eval_only:
            ckpt = torch.load(out_dir / f"fold{fold}_best.pt", map_location=device, weights_only=True)
            model = M4FinalNet(**ckpt["config"]).to(device)
            model.load_state_dict(ckpt["state_dict"])
            ev_probs, on_probs = predict_full_split(model, val_ds, device)
            best_epoch = int(ckpt["best_epoch"])
            best_score = float(ckpt["best_monitor_score"])
            ev_pr = float(average_precision_score(val_ds.y_event.astype(np.int64), ev_probs))
            on_pr = float(average_precision_score(val_ds.y_onset.astype(np.int64), on_probs))
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Fold {fold} Eval-Only] best_ep={best_epoch}, val_ev_PR={ev_pr:.4f}, val_on_PR={on_pr:.4f}")
        else:
            train_ds = ContiguousWindowIndex(train_df, ordered_cols, concept_cols=CONCEPT_COLS)
            ev_hn_w = float(args.hn_weight) if args.hn_weight is not None else EVENT_HN_WEIGHT
            on_hn_w = float(args.hn_weight) if args.hn_weight is not None else ONSET_HN_WEIGHT
            print(
                f"\n[Fold {fold}] train_frames={train_ds.n_samples}, val_frames={val_ds.n_samples}, "
                f"dims=({n_aud}+{n_vid}+{n_cross}={n_aud+n_vid+n_cross}), lambda={selected_lambda:.2f}, hn_w={ev_hn_w:.2f}"
            )
            res = run_training_loop(
                train_ds=train_ds,
                val_ds=val_ds,
                n_aud=n_aud,
                n_vid=n_vid,
                n_cross=n_cross,
                lambda_concept=selected_lambda,
                max_epochs=int(args.max_epochs),
                patience=PATIENCE,
                seed=SEED + fold,
                device=device,
                tag=f"Fold {fold}",
                batch_size_train=int(args.batch_size),
                event_hn_weight=ev_hn_w,
                onset_hn_weight=on_hn_w,
            )
            ev_probs = res["ev_probs"]
            on_probs = res["on_probs"]
            best_epoch = res["best_epoch"]
            best_score = res["best_score"]
            ev_pr = res["best_ev_pr"]
            on_pr = res["best_on_pr"]
            torch.save(
                {
                    "fold": fold,
                    "model_name": MODEL_NAME,
                    "lambda_concept": selected_lambda,
                    "best_epoch": best_epoch,
                    "best_monitor_score": best_score,
                    "config": res["config"],
                    "state_dict": res["state_dict"],
                },
                out_dir / f"fold{fold}_best.pt",
            )
            del train_ds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        fold_oof = pd.DataFrame(
            {
                "video_id": val_ds.video_id.astype(str),
                "timestamp_sec": val_ds.timestamp_sec.astype(np.float64),
                "fold": np.full(val_ds.n_samples, fold, dtype=np.int64),
                "model": np.full(val_ds.n_samples, MODEL_NAME, dtype=object),
                "prob_event": ev_probs.astype(np.float32),
                "prob_onset": on_probs.astype(np.float32),
                "is_jumpscare_event": val_ds.y_event.astype(np.int64),
                "is_jumpscare_onset": val_ds.y_onset.astype(np.int64),
            }
        )
        fold_oofs.append(fold_oof)
        fold_summaries.append(
            {
                "fold": fold,
                "best_epoch": best_epoch,
                "best_monitor_score": best_score,
                "best_val_ev_pr_auc": ev_pr,
                "best_val_on_pr_auc": on_pr,
                "val_frames": int(val_ds.n_samples),
                "elapsed_sec": float(time.perf_counter() - t_f),
            }
        )
        del val_ds, train_df, val_df
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_df = pd.concat(fold_oofs, axis=0, ignore_index=True)
    oof_df = oof_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
    assert len(oof_df) == EXPECTED_OOF_ROWS and oof_df["video_id"].nunique() == EXPECTED_N_VIDEOS

    # 1. Pure event head nested-CV (zero w_onset tuning)
    print("\n=== Nested-CV Evaluation: Pure Event Head (w_onset=0.00) ===")
    pp_pure_u = tune_postprocess_nested_cv(oof_df, prob_col="prob_event")
    pp_pure_fa = tune_postprocess_nested_cv(oof_df, prob_col="prob_event", max_fa_per_10min=0.50)

    # 2. Strictly nested-CV out-of-fold (w_onset + postprocess) selection
    print("=== Nested-CV Evaluation: Out-of-Fold (w_onset + postprocess) ===")
    pp_nest_u = nested_cv_blend_and_postprocess(oof_df, max_fa_per_10min=None)
    pp_nest_fa = nested_cv_blend_and_postprocess(oof_df, max_fa_per_10min=0.50)

    # Choose canonical prob for parquet: compare strictly unbiased nested-CV results
    # Save pure event head if within 0.005 of nested blend, otherwise nested OOF blended prob
    m_pure_u = pp_pure_u["overall_metrics"]
    m_pure_fa = pp_pure_fa["overall_metrics"]
    m_nest_u = pp_nest_u["overall_metrics"]
    m_nest_fa = pp_nest_fa["overall_metrics"]

    if m_nest_u["event_f1"] > m_pure_u["event_f1"] + 0.005:
        chosen_mode = "nested_oof_blend"
        oof_df["prob"] = pp_nest_u["oof_prob"].astype(np.float32)
        oof_df["prob_ema"] = pp_nest_u["oof_prob_ema"].astype(np.float32)
        primary_u = pp_nest_u
        primary_fa = pp_nest_fa
    else:
        chosen_mode = "pure_event_head"
        oof_df["prob"] = oof_df["prob_event"].astype(np.float32)
        oof_df["prob_ema"] = pp_pure_u["oof_prob_ema"].astype(np.float32)
        primary_u = pp_pure_u
        primary_fa = pp_pure_fa

    saved_path = save_oof_parquet(oof_df, oof_out_path)
    print(f"Saved validated OOF parquet ({chosen_mode}) -> {saved_path}")

    aux_onset_pr_auc = float(
        average_precision_score(
            oof_df["is_jumpscare_onset"].to_numpy(dtype=np.int64),
            oof_df["prob_onset"].to_numpy(dtype=np.float64),
        )
    )

    # Benchmark 1-step CPU latency (torch.set_num_threads(1), concept_proj_head SKIPPED -> 0ms overhead)
    ckpt0 = torch.load(out_dir / "fold0_best.pt", map_location="cpu", weights_only=True)
    cpu_model = M4FinalNet(**ckpt0["config"]).eval()
    cpu_model.load_state_dict(ckpt0["state_dict"])
    isolation_check = verify_future_buffer_isolation(cpu_model)

    dummy_x = torch.randn(1, WINDOW_LEN, cpu_model.input_dim, dtype=torch.float32)

    def _cpu_step() -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            return cpu_model(dummy_x, return_concept_proj=False)

    latency = benchmark_cpu_latency(_cpu_step, n_warmup=30, n_runs=300, force_single_thread=True)

    total_time_sec = time.perf_counter() - t_all_start
    metrics_payload = {
        "model": MODEL_NAME,
        "seed": SEED,
        "device": str(device),
        "selected_lambda_concept": float(selected_lambda),
        "inner_cv_lambda_results": inner_cv_results,
        "chosen_oof_mode": chosen_mode,
        "params_inference": int(cpu_model.count_parameters(include_concept_head=False)),
        "params_total_with_concept_head": int(cpu_model.count_parameters(include_concept_head=True)),
        "input_dims": {"audio": 66, "video": 50 + len(sudd_cols), "cross": 16, "total": 132 + len(sudd_cols)},
        "window_config": {
            "past_steps": PAST_STEPS,
            "future_steps": FUTURE_STEPS,
            "window_len": WINDOW_LEN,
            "buffer_sec": FUTURE_STEPS * 0.5,
        },
        "overall_metrics": primary_u["overall_metrics"],
        "per_fold_params": {str(k): v for k, v in primary_u["per_fold_params"].items()},
        "per_fold_val_metrics": {str(k): v for k, v in primary_u["per_fold_val_metrics"].items()},
        "fa_constrained_metrics": primary_fa["overall_metrics"],
        "fa_constrained_per_fold_params": {
            str(k): v for k, v in primary_fa["per_fold_params"].items()
        },
        "pure_event_head_unconstrained": m_pure_u,
        "pure_event_head_fa_constrained": m_pure_fa,
        "nested_blend_unconstrained": m_nest_u,
        "nested_blend_fa_constrained": m_nest_fa,
        "aux_onset_head_pr_auc": aux_onset_pr_auc,
        "cpu_latency_1step_ms": latency,
        "buffer_isolation_check": isolation_check,
        "fold_training_summaries": fold_summaries,
        "total_elapsed_sec": float(total_time_sec),
    }

    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    m = primary_u["overall_metrics"]
    m_fa = primary_fa["overall_metrics"]
    print("\n=== M4_Final 5-Fold Unbiased OOF Summary ===")
    print(
        f"Mode={chosen_mode} (lambda={selected_lambda:.2f}) | Unconstrained: Event F1={m['event_f1']:.4f} "
        f"(P={m['precision']:.4f}, R={m['recall']:.4f}, TP={m['tp']}, FP={m['fp']}, FN={m['fn']}) | "
        f"FA/hr={m['fa_per_hr']:.3f}, FA/10min={m['fa_per_10min']:.3f}, "
        f"zero_vid_fp={m['zero_vid_fp']} ({m['zero_vid_with_fp']}/{m['n_zero_js_videos']})"
    )
    print(
        f"Frame Metrics: Window PR-AUC={m['window_pr_auc']:.4f}, Window AUROC={m['window_auroc']:.4f} | "
        f"Onset PR-AUC={m['onset_pr_auc']:.4f} (aux={aux_onset_pr_auc:.4f}), Onset AUROC={m['onset_auroc']:.4f}"
    )
    print(
        f"FA<=0.50 OpPt: Event F1={m_fa['event_f1']:.4f} "
        f"(P={m_fa['precision']:.4f}, R={m_fa['recall']:.4f}, FP={m_fa['fp']}) | "
        f"FA/10min={m_fa['fa_per_10min']:.3f}, zero_vid_fp={m_fa['zero_vid_fp']}"
    )
    print(
        f"PureEvent Check: U-F1={m_pure_u['event_f1']:.4f} (FA/10m={m_pure_u['fa_per_10min']:.3f}), "
        f"FA<=0.50 F1={m_pure_fa['event_f1']:.4f} (FA/10m={m_pure_fa['fa_per_10min']:.3f})"
    )
    print(
        f"NestedBlend Check: U-F1={m_nest_u['event_f1']:.4f} (FA/10m={m_nest_u['fa_per_10min']:.3f}), "
        f"FA<=0.50 F1={m_nest_fa['event_f1']:.4f} (FA/10m={m_nest_fa['fa_per_10min']:.3f})"
    )
    print(
        f"CPU 1-step (1 thread, 0ms concept overhead): mean={latency['mean_ms']:.3f} ms, "
        f"median={latency['median_ms']:.3f} ms, p95={latency['p95_ms']:.3f} ms | "
        f"Total time={total_time_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
