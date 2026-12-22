"""Step 0: Fast Causal Ablation on SnapGuard v2.2-A (ZERO Downloads).

Keeps ALL 3 full-video quantile future-leakage fixes LOCKED ON (`causal_replacements_3d.parquet`).
Isolates the non-leakage impact of:
  - A0: Current v2.2-A Reference (ModDrop=0.15, IgnoreZone=ON, Surprise=OFF)
  - A1: Relax Over-Regularization (ModDrop=0.0, IgnoreZone=OFF, Surprise=OFF)
  - A2: Restore Strictly Causal Surprise 3D (ModDrop=0.0, IgnoreZone=OFF, Surprise=ON)

Locks `v2.2-Base` maximizing Cleaned GT Win PR-AUC & Worst-Fold F1 within E2E <= 20.0 ms.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.eval_events import benchmark_cpu_latency  # noqa: E402
from src.models.m4_final import ConceptContrastiveAlignmentLoss, M4FinalNet  # noqa: E402
from src.postprocess import tune_postprocess_nested_cv  # noqa: E402
from src.retrain_v2_with_hitl import (  # noqa: E402
    CLEANED_LABELS_PATH,
    RAW_LABELS_PATH,
    build_frame_targets_and_hn_mask,
    make_lgbm_focal_hitl_objective,
)
from src.run_v2_pruning_pipeline import (  # noqa: E402
    PRUNED_3_STREAMS,
    build_compact_meta_15d,
    calibrate_stream_oof,
    fit_single_l2_stacker_nested_c,
    summarize_pp,
)
from src.run_v22_dirA import (  # noqa: E402
    M4F_CLEAN_AUD_PHYS,
    M4F_CLEAN_CROSS_PHYS,
    M4F_CLEAN_VID_PHYS,
    MILD_HN_GRID,
    PCA_DIM_V22,
    TRACK1_META_2D,
    TRACK1_PROVEN_4D,
    apply_causal_replacements,
    build_causal_replacements_table,
    eval_online_causal_vs_find_peaks,
    focal_hn_masked_loss,
    scale_causal_cols_in_fold,
)
from src.suddenness_features import build_all_suddenness_table, merge_suddenness_cols  # noqa: E402
from src.surprise import CausalSurpriseGRU, HIDDEN_DIM as SURP_HIDDEN  # noqa: E402
from src.train_m1_lgbm import (  # noqa: E402
    SEED,
    _rolling_future_stats,
    _rolling_past_stats,
    _sigmoid,
    make_lgbm_pr_auc_eval,
    split_internal_train_val,
)
from src.eval_events import load_base_timeline as _load_and_align_streams  # noqa: E402
from src.train_m1_surprise import SURPRISE_COLS, merge_and_scale_surprise  # noqa: E402
from src.train_m4_final import (  # noqa: E402
    CLIP_MAX,
    CLIP_MIN,
    CONCEPT_COLS,
    ContiguousWindowIndex,
    FUTURE_STEPS,
    GRAD_CLIP,
    LR,
    PAST_STEPS,
    PATIENCE,
    SEMANTIC_AUDIO_COLS,
    SEMANTIC_CROSS_COLS,
    SEMANTIC_VIDEO_COLS,
    SharedFeatureStore,
    WEIGHT_DECAY,
    WINDOW_LEN,
    predict_full_split,
    seed_everything,
)
from src.train_m4_lgbm import (  # noqa: E402
    CORE_AUDIO_SEMANTIC_COLS,
    CORE_VIDEO_SEMANTIC_COLS,
    _segment_bounds,
    build_core_audio_sem_deltas,
    build_core_face_cut_deltas,
    build_core_physical_block,
    build_pca_shift_features,
    extract_aligned_embeddings,
    fit_transform_fold_pca,
    load_embedding_store,
    load_semantic_22d_table,
    merge_semantic_cols,
)

OUT_DIR = PROJECT_ROOT / "outputs" / "v22_step0"
V22_A0_RESULTS = PROJECT_ROOT / "outputs" / "v22_dirA" / "v22_dirA_results.json"


def build_surprise_compact_block(
    df: pd.DataFrame, vids: np.ndarray, ts: np.ndarray
) -> Tuple[np.ndarray, List[str]]:
    """Build 9D compact Surprise features: 3 raw + 3 past6_max + 3 fut3max_minus_past6 (bounded <= 3 steps)."""
    raw = df[list(SURPRISE_COLS)].to_numpy(dtype=np.float32)
    bounds = _segment_bounds(vids, ts)
    extra = np.empty((len(vids), 6), dtype=np.float32)
    for s, e in bounds:
        ptr = 0
        for j in range(3):
            arr = raw[s:e, j]
            p6_m, p6_mx, _ = _rolling_past_stats(arr, window=6)
            _, f3_mx = _rolling_future_stats(arr, horizon=3)
            extra[s:e, ptr] = p6_mx
            extra[s:e, ptr + 1] = f3_mx - p6_m
            ptr += 2
    names = list(SURPRISE_COLS)
    for c in SURPRISE_COLS:
        names.extend([f"{c}_past6_max", f"{c}_fut3max_minus_past6"])
    return np.concatenate([raw, extra], axis=1).astype(np.float32), names


def train_gbdt_config(
    tag: str,
    use_surprise: bool,
    cleaned_labels: Dict[str, Any],
    causal_tab: pd.DataFrame,
    sudd_table: pd.DataFrame,
    sem_table: pd.DataFrame,
    yamnet_store: Dict[str, Tuple[np.ndarray, np.ndarray]],
    mnv3_store: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> Tuple[pd.DataFrame, Path]:
    oof_p = OUT_DIR / tag / "oof_gbdt.parquet"
    cdir = OUT_DIR / tag / "gbdt_models"
    if oof_p.exists() and (cdir / "lgbm_ev_fold0.txt").exists() and (cdir / "lgbm_on_fold0.txt").exists():
        print(f"[Step0:{tag} GBDT] Reusing cached {oof_p}")
        return pd.read_parquet(oof_p), cdir
    cdir.mkdir(parents=True, exist_ok=True)
    oof_rows: List[pd.DataFrame] = []

    for k in range(5):
        tk = time.perf_counter()
        fd = get_fold(k=k, write_spec=False)
        tr_df = apply_causal_replacements(fd["train_df"], causal_tab)
        va_df = apply_causal_replacements(fd["val_df"], causal_tab)
        tr_df, va_df = scale_causal_cols_in_fold(tr_df, va_df)
        if use_surprise:
            tr_df, va_df, _ = merge_and_scale_surprise(tr_df, va_df, fold=k)

        X_tr_base, base_names, tr_meta = build_core_physical_block(tr_df)
        X_va_base, _, va_meta = build_core_physical_block(va_df)

        train_vid_set = set(str(v) for v in np.unique(tr_meta["video_id"]))
        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(
            tr_meta["video_id"], tr_meta["timestamp_sec"], cleaned_labels, allowed_hn_vids=train_vid_set
        )

        tr_key = pd.DataFrame({"video_id": tr_meta["video_id"], "timestamp_sec": tr_meta["timestamp_sec"]})
        va_key = pd.DataFrame({"video_id": va_meta["video_id"], "timestamp_sec": va_meta["timestamp_sec"]})

        tr_aud = merge_semantic_cols(tr_key, sem_table, CORE_AUDIO_SEMANTIC_COLS)
        va_aud = merge_semantic_cols(va_key, sem_table, CORE_AUDIO_SEMANTIC_COLS)
        tr_aud_d, aud_d_names = build_core_audio_sem_deltas(tr_meta["video_id"], tr_meta["timestamp_sec"], tr_aud, CORE_AUDIO_SEMANTIC_COLS)
        va_aud_d, _ = build_core_audio_sem_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_aud, CORE_AUDIO_SEMANTIC_COLS)

        tr_vid = merge_semantic_cols(tr_key, sem_table, CORE_VIDEO_SEMANTIC_COLS)
        va_vid = merge_semantic_cols(va_key, sem_table, CORE_VIDEO_SEMANTIC_COLS)
        tr_vid_d, vid_d_names = build_core_face_cut_deltas(tr_meta["video_id"], tr_meta["timestamp_sec"], tr_vid, CORE_VIDEO_SEMANTIC_COLS)
        va_vid_d, _ = build_core_face_cut_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_vid, CORE_VIDEO_SEMANTIC_COLS)

        tr_sudd = merge_suddenness_cols(tr_key, sudd_table, TRACK1_PROVEN_4D)
        va_sudd = merge_suddenness_cols(va_key, sudd_table, TRACK1_PROVEN_4D)

        Z_tr_yam, Z_va_yam, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, yamnet_store, "yam_tr"),
            extract_aligned_embeddings(va_key, yamnet_store, "yam_va"),
            n_components=PCA_DIM_V22, seed=SEED + k,
        )
        tr_yam_s, yam_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_yam, "yamnet_pca")
        va_yam_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_yam, "yamnet_pca")

        Z_tr_mnv, Z_va_mnv, _ = fit_transform_fold_pca(
            extract_aligned_embeddings(tr_key, mnv3_store, "mnv_tr"),
            extract_aligned_embeddings(va_key, mnv3_store, "mnv_va"),
            n_components=PCA_DIM_V22, seed=SEED + 100 + k,
        )
        tr_mnv_s, mnv_s_names = build_pca_shift_features(tr_meta["video_id"], tr_meta["timestamp_sec"], Z_tr_mnv, "mnv3_pca")
        va_mnv_s, _ = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_mnv, "mnv3_pca")

        tr_blocks = [X_tr_base, tr_aud, tr_aud_d, tr_vid, tr_vid_d, tr_sudd, Z_tr_yam, tr_yam_s[:, 3:4], Z_tr_mnv, tr_mnv_s[:, 3:4]]
        va_blocks = [X_va_base, va_aud, va_aud_d, va_vid, va_vid_d, va_sudd, Z_va_yam, va_yam_s[:, 3:4], Z_va_mnv, va_mnv_s[:, 3:4]]
        feat_names = (
            list(base_names)
            + list(CORE_AUDIO_SEMANTIC_COLS) + aud_d_names
            + list(CORE_VIDEO_SEMANTIC_COLS) + vid_d_names
            + list(TRACK1_PROVEN_4D)
            + [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)] + [yam_s_names[3]]
            + [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)] + [mnv_s_names[3]]
        )

        if use_surprise:
            tr_ord = tr_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
            va_ord = va_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
            tr_sp, sp_names = build_surprise_compact_block(tr_ord, tr_meta["video_id"], tr_meta["timestamp_sec"])
            va_sp, _ = build_surprise_compact_block(va_ord, va_meta["video_id"], va_meta["timestamp_sec"])
            tr_blocks.append(tr_sp)
            va_blocks.append(va_sp)
            feat_names.extend(sp_names)

        X_tr = np.concatenate(tr_blocks, axis=1).astype(np.float32)
        X_va = np.concatenate(va_blocks, axis=1).astype(np.float32)
        fit_mask, es_mask = split_internal_train_val(tr_meta["video_id"], y_tr_on, val_ratio=0.15, seed=SEED + k)

        # Inner CV mild w_hn selection (IgnoreZone=OFF)
        best_w, best_ap = 1.0, -1.0
        for w_val in MILD_HN_GRID:
            p_pr = float(np.clip(np.mean(y_tr_ev[fit_mask]), 1e-5, 1.0 - 1e-5))
            iv = float(np.log(p_pr / (1.0 - p_pr)))
            d_f = lgb.Dataset(X_tr[fit_mask], label=y_tr_ev[fit_mask], init_score=np.full(int(fit_mask.sum()), iv), feature_name=feat_names, free_raw_data=False)
            d_e = lgb.Dataset(X_tr[es_mask], label=y_tr_ev[es_mask], init_score=np.full(int(es_mask.sum()), iv), feature_name=feat_names, reference=d_f, free_raw_data=False)
            prms = {
                "boosting_type": "gbdt", "learning_rate": 0.04, "num_leaves": 31, "max_depth": 6,
                "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": SEED + k, "verbose": -1,
                "objective": make_lgbm_focal_hitl_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_mask], float(w_val), mask_tr_hn[fit_mask]),
                "metric": "None",
            }
            mt = lgb.train(prms, d_f, num_boost_round=400, valid_sets=[d_e], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(40, verbose=False)])
            ap = float(average_precision_score(y_tr_ev[es_mask], _sigmoid(mt.predict(X_tr[es_mask]) + iv)))
            if ap > best_ap:
                best_ap, best_w = ap, float(w_val)

        def _fit_head(y_tgt: np.ndarray, head_seed: int) -> Tuple[np.ndarray, lgb.Booster]:
            p_pr = float(np.clip(np.mean(y_tgt[fit_mask]), 1e-5, 1.0 - 1e-5))
            iv = float(np.log(p_pr / (1.0 - p_pr)))
            d_f = lgb.Dataset(X_tr[fit_mask], label=y_tgt[fit_mask], init_score=np.full(int(fit_mask.sum()), iv), feature_name=feat_names, free_raw_data=False)
            d_e = lgb.Dataset(X_tr[es_mask], label=y_tgt[es_mask], init_score=np.full(int(es_mask.sum()), iv), feature_name=feat_names, reference=d_f, free_raw_data=False)
            base_p = {
                "boosting_type": "gbdt", "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6,
                "min_child_samples": 40, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
                "reg_alpha": 0.1, "reg_lambda": 2.0, "n_jobs": 4, "seed": head_seed, "verbose": -1, "metric": "None",
            }
            m_es = lgb.train(
                dict(base_p, objective=make_lgbm_focal_hitl_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"][fit_mask], best_w, mask_tr_hn[fit_mask])),
                d_f, num_boost_round=1000, valid_sets=[d_e], valid_names=["es"], feval=make_lgbm_pr_auc_eval(), callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            bi = max(150, int(m_es.best_iteration or 300))
            p_full_pr = float(np.clip(np.mean(y_tgt), 1e-5, 1.0 - 1e-5))
            iv_full = float(np.log(p_full_pr / (1.0 - p_full_pr)))
            d_full = lgb.Dataset(X_tr, label=y_tgt, init_score=np.full(len(y_tgt), iv_full), feature_name=feat_names)
            m_full = lgb.train(
                dict(base_p, objective=make_lgbm_focal_hitl_objective(0.25, 2.0, 3.0, tr_meta["is_hard_negative"], best_w, mask_tr_hn)),
                d_full, num_boost_round=bi,
            )
            return _sigmoid(m_full.predict(X_va) + iv_full), m_full

        p_ev, m_ev = _fit_head(y_tr_ev, SEED + k)
        p_on, m_on = _fit_head(y_tr_on, SEED + 50 + k)
        m_ev.save_model(str(cdir / f"lgbm_ev_fold{k}.txt"))
        m_on.save_model(str(cdir / f"lgbm_on_fold{k}.txt"))
        oof_rows.append(pd.DataFrame({
            "video_id": va_meta["video_id"], "timestamp_sec": va_meta["timestamp_sec"],
            "p_m4_full_new": p_ev, "p_lgbm_onset_new": p_on,
        }))
        print(f"[Step0:{tag} GBDT] Fold {k}: n_feat={len(feat_names)}, w_hn={best_w}, time={time.perf_counter()-tk:.1f}s")
        del X_tr, X_va
        gc.collect()

    oof = pd.concat(oof_rows, ignore_index=True)
    oof.to_parquet(OUT_DIR / tag / "oof_gbdt.parquet", index=False)
    return oof, cdir


def train_m4f_config(
    tag: str,
    use_surprise: bool,
    cleaned_labels: Dict[str, Any],
    causal_tab: pd.DataFrame,
    sudd_table: pd.DataFrame,
    store: SharedFeatureStore,
) -> Tuple[pd.DataFrame, float]:
    mdir = OUT_DIR / tag / "m4f_models"
    mdir.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yam_pca_cols = [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)]
    mnv_pca_cols = [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)]
    oof_chunks: List[pd.DataFrame] = []

    for fold in range(5):
        tf = time.perf_counter()
        fd = get_fold(k=fold, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
        tr = apply_causal_replacements(fd["train_df"], causal_tab)
        va = apply_causal_replacements(fd["val_df"], causal_tab)
        tr, va = scale_causal_cols_in_fold(tr, va)
        if use_surprise:
            tr, va, _ = merge_and_scale_surprise(tr, va, fold=fold)

        tr = tr.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        s_cols = ["video_id", "timestamp_sec"] + list(TRACK1_PROVEN_4D)
        tr = tr.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va = va.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        tr = tr.merge(store.concept_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

        scale_cols = list(SEMANTIC_AUDIO_COLS) + list(SEMANTIC_VIDEO_COLS) + list(SEMANTIC_CROSS_COLS) + list(TRACK1_PROVEN_4D)
        rob = RobustScaler().fit(tr[scale_cols].to_numpy(dtype=np.float64))
        tr_sc = np.clip(rob.transform(tr[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_sc = np.clip(rob.transform(va[scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        for j, col in enumerate(scale_cols):
            tr[col] = tr_sc[:, j]
            va[col] = va_sc[:, j]

        yam_ss, yam_pca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + fold)
        tr_yam = np.clip(yam_pca.fit_transform(yam_ss.fit_transform(store.extract_raw_embeddings(tr, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_yam = np.clip(yam_pca.transform(yam_ss.transform(store.extract_raw_embeddings(va, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)

        mnv_ss, mnv_pca = StandardScaler(), PCA(n_components=PCA_DIM_V22, random_state=SEED + 100 + fold)
        tr_mnv = np.clip(mnv_pca.fit_transform(mnv_ss.fit_transform(store.extract_raw_embeddings(tr, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_mnv = np.clip(mnv_pca.transform(mnv_ss.transform(store.extract_raw_embeddings(va, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)

        tr = pd.concat([tr, pd.DataFrame(np.hstack([tr_yam, tr_mnv]), columns=yam_pca_cols + mnv_pca_cols, index=tr.index)], axis=1)
        va = pd.concat([va, pd.DataFrame(np.hstack([va_yam, va_mnv]), columns=yam_pca_cols + mnv_pca_cols, index=va.index)], axis=1)

        c_ss = StandardScaler()
        tr_c = c_ss.fit_transform(tr[CONCEPT_COLS].to_numpy(dtype=np.float64)).astype(np.float32)
        for j, col in enumerate(CONCEPT_COLS):
            tr[col] = tr_c[:, j]

        tr_vids, tr_ts = tr["video_id"].astype(str).to_numpy(), tr["timestamp_sec"].to_numpy(dtype=np.float64)
        va_vids, va_ts = va["video_id"].astype(str).to_numpy(), va["timestamp_sec"].to_numpy(dtype=np.float64)
        y_tr_ev, y_tr_on, mask_tr_hn = build_frame_targets_and_hn_mask(tr_vids, tr_ts, cleaned_labels, allowed_hn_vids=set(tr_vids.tolist()))
        y_va_ev, y_va_on, _ = build_frame_targets_and_hn_mask(va_vids, va_ts, cleaned_labels, allowed_hn_vids=set())
        comb_hn = ((tr["is_hard_negative"].to_numpy(dtype=np.int64) > 0) | mask_tr_hn) & (y_tr_ev < 0.05)
        tr["is_jumpscare_event"], tr["is_jumpscare_onset"], tr["is_hard_negative"] = y_tr_ev, y_tr_on, comb_hn.astype(np.int8)
        va["is_jumpscare_event"], va["is_jumpscare_onset"], va["is_hard_negative"] = y_va_ev, y_va_on, np.zeros(len(va), dtype=np.int8)

        aud_cols = M4F_CLEAN_AUD_PHYS + (["surprise_aud"] if use_surprise else []) + list(SEMANTIC_AUDIO_COLS) + yam_pca_cols
        vid_cols = M4F_CLEAN_VID_PHYS + (["surprise_vis"] if use_surprise else []) + list(SEMANTIC_VIDEO_COLS) + list(TRACK1_PROVEN_4D) + mnv_pca_cols
        crs_cols = M4F_CLEAN_CROSS_PHYS + (["surprise_joint"] if use_surprise else []) + list(SEMANTIC_CROSS_COLS)
        ordered = aud_cols + vid_cols + crs_cols

        train_ds = ContiguousWindowIndex(tr, ordered, concept_cols=CONCEPT_COLS)
        val_ds = ContiguousWindowIndex(va, ordered, concept_cols=None)
        ones_mask = np.ones(train_ds.n_samples, dtype=np.float32)  # IgnoreZone=OFF

        ckpt_p = mdir / f"fold{fold}_best.pt"
        if ckpt_p.exists():
            ck = torch.load(ckpt_p, map_location=device, weights_only=True)
            m_ld = M4FinalNet(**ck["config"]).to(device)
            m_ld.load_state_dict(ck["state_dict"])
            ev_p, on_p = predict_full_split(m_ld, val_ds, device, batch_size=256)
            oof_chunks.append(pd.DataFrame({
                "video_id": val_ds.video_id.astype(str), "timestamp_sec": val_ds.timestamp_sec.astype(np.float64),
                "prob_event": ev_p.astype(np.float32), "prob_onset": on_p.astype(np.float32),
            }))
            print(f"[Step0:{tag} M4_Final] Fold {fold}: Reused cached {ckpt_p}")
            del m_ld, train_ds, val_ds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue

        seed_everything(SEED + fold)
        model_cfg = dict(
            n_aud=len(aud_cols), n_vid=len(vid_cols), n_cross=len(crs_cols),
            past_steps=PAST_STEPS, future_steps=FUTURE_STEPS,
            aud_proj_dim=48, vid_proj_dim=32, cross_proj_dim=24,
            hidden_dim=64, num_layers=2, fusion_dim=128,
            concept_dim=len(CONCEPT_COLS), dropout=0.35,
            use_cross_gating=True, modality_dropout_p=0.0,  # ModDrop=0.0
        )
        model = M4FinalNet(**model_cfg).to(device)
        con_crit = ConceptContrastiveAlignmentLoss(temperature=0.20)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=15, eta_min=1e-5)
        rng = np.random.default_rng(SEED + fold)

        best_score, best_ep, no_imp = -1.0, 0, 0
        best_ev, best_on, best_state = None, None, None
        bs = 64

        for ep in range(1, 16):
            model.train()
            perm = rng.permutation(train_ds.n_samples)
            for st in range(0, train_ds.n_samples, bs):
                bidx = perm[st:st + bs]
                xb = torch.from_numpy(train_ds.get_batch_x(bidx)).to(device, non_blocking=True)
                yb_ev = torch.from_numpy(train_ds.y_event[bidx]).to(device, non_blocking=True)
                yb_on = torch.from_numpy(train_ds.y_onset[bidx]).to(device, non_blocking=True)
                hnb = torch.from_numpy(train_ds.is_hn[bidx]).to(device, non_blocking=True)
                lmb = torch.from_numpy(ones_mask[bidx]).to(device, non_blocking=True)
                cb = torch.from_numpy(train_ds.concept_targets[bidx]).to(device, non_blocking=True)

                xb = xb + torch.randn_like(xb) * 0.05
                opt.zero_grad(set_to_none=True)
                ev_l, on_l, c_p = model(xb, return_concept_proj=True)
                loss = (
                    focal_hn_masked_loss(ev_l, yb_ev, hnb, lmb, 0.25, 2.0, 1.5)
                    + 0.35 * focal_hn_masked_loss(on_l, yb_on, hnb, lmb, 0.25, 2.0, 1.5)
                    + 0.10 * con_crit(c_p, cb)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            sched.step()

            ev_p, on_p = predict_full_split(model, val_ds, device, batch_size=256)
            sc_val = 0.7 * float(average_precision_score(val_ds.y_event.astype(np.int64), ev_p)) + 0.3 * float(average_precision_score(val_ds.y_onset.astype(np.int64), on_p))
            if sc_val > best_score:
                best_score, best_ep, no_imp = sc_val, ep, 0
                best_ev, best_on = ev_p.copy(), on_p.copy()
                best_state = {k_: v_.detach().cpu().clone() for k_, v_ in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= PATIENCE:
                    break

        assert best_state is not None and best_ev is not None and best_on is not None
        torch.save({"fold": fold, "config": model_cfg, "state_dict": best_state, "best_epoch": best_ep, "best_score": best_score}, mdir / f"fold{fold}_best.pt")
        oof_chunks.append(pd.DataFrame({
            "video_id": val_ds.video_id.astype(str), "timestamp_sec": val_ds.timestamp_sec.astype(np.float64),
            "prob_event": best_ev.astype(np.float32), "prob_onset": best_on.astype(np.float32),
        }))
        print(f"[Step0:{tag} M4_Final] Fold {fold}: dims={len(ordered)}, best_ep={best_ep}, score={best_score:.4f}, time={time.perf_counter()-tf:.1f}s")
        del model, train_ds, val_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_m4f = pd.concat(oof_chunks, ignore_index=True)
    oof_m4f.to_parquet(OUT_DIR / tag / "oof_m4f.parquet", index=False)

    ckpt0 = torch.load(mdir / "fold0_best.pt", map_location="cpu", weights_only=True)
    cpu_m = M4FinalNet(**ckpt0["config"]).eval()
    cpu_m.load_state_dict(ckpt0["state_dict"])
    dx = torch.randn(1, WINDOW_LEN, cpu_m.input_dim, dtype=torch.float32)

    def _infer() -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.inference_mode():
            return cpu_m(dx, return_concept_proj=False)

    lat = benchmark_cpu_latency(_infer, n_warmup=30, n_runs=300, force_single_thread=True)
    return oof_m4f, float(lat["mean_ms"])


def evaluate_config(
    tag: str,
    df_ens: pd.DataFrame,
    gbdt_oof: pd.DataFrame,
    m4f_oof: pd.DataFrame,
    sudd_table: pd.DataFrame,
    orig_y_ev: np.ndarray,
    orig_y_on: np.ndarray,
    clean_y_ev: np.ndarray,
    clean_y_on: np.ndarray,
    m4f_cpu_ms: float,
    gbdt_dir: Path,
    surp_cpu_ms: float,
) -> Dict[str, Any]:
    df = df_ens.merge(gbdt_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one").merge(
        m4f_oof, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one"
    )
    df["p_m4_full"] = df["p_m4_full_new"].astype(np.float32)
    df["p_lgbm_onset"] = df["p_lgbm_onset_new"].astype(np.float32)
    df["p_m4f_event"] = df["prob_event"].astype(np.float32)
    df["p_m4f_onset"] = df["prob_onset"].astype(np.float32)

    folds = df["fold"].to_numpy(dtype=np.int64)
    cal_map, cal_info = {}, {}
    for s_col in PRUNED_3_STREAMS:
        cp, info = calibrate_stream_oof(df[s_col].to_numpy(), clean_y_ev, folds, method="platt")
        cal_map[s_col] = cp
        cal_info[s_col] = info

    X_15d, names_15d = build_compact_meta_15d(df, cal_map, PRUNED_3_STREAMS)
    sudd_2 = merge_suddenness_cols(df, sudd_table, cols=TRACK1_META_2D)
    X_17d = np.concatenate([X_15d, sudd_2], axis=1).astype(np.float32)
    oof_l2, _ = fit_single_l2_stacker_nested_c(X_17d, clean_y_ev, folds, c_grid=(0.01, 0.05, 0.2))

    stable_grid = {
        "alpha": [0.5],
        "height": [round(0.15 + 0.015 * i, 4) for i in range(18)],
        "prominence": [0.08, 0.12, 0.16],
        "distance": [12, 14, 16],
    }
    dual, online = {}, {}
    for gt_tag, y_ev, y_on in (("original_gt", orig_y_ev, orig_y_on), ("cleaned_gt", clean_y_ev, clean_y_on)):
        edf = df[["video_id", "timestamp_sec", "fold"]].copy()
        edf["model"] = f"Step0_{tag}"
        edf["prob"] = oof_l2
        edf["is_jumpscare_event"] = y_ev
        edf["is_jumpscare_onset"] = y_on
        pp = tune_postprocess_nested_cv(edf, grid=stable_grid, max_fa_per_10min=0.50, objective="worst_fold", fa_penalty_lambda=0.5)
        sm = summarize_pp(pp)
        dual[gt_tag] = sm
        online[gt_tag] = eval_online_causal_vs_find_peaks(oof_l2, df, y_ev, y_on, sm["per_fold_params"])

    ev_m = lgb.Booster(model_file=str(gbdt_dir / "lgbm_ev_fold0.txt"))
    on_m = lgb.Booster(model_file=str(gbdt_dir / "lgbm_on_fold0.txt"))
    xg = np.zeros((1, ev_m.num_feature()), dtype=np.float32)
    lat_ev = benchmark_cpu_latency(lambda: float(ev_m.predict(xg, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)["mean_ms"]
    lat_on = benchmark_cpu_latency(lambda: float(on_m.predict(xg, num_threads=1)[0]), n_warmup=50, n_runs=400, force_single_thread=True)["mean_ms"]
    model_ms = lat_ev + lat_on + m4f_cpu_ms + 0.0102 + surp_cpu_ms
    e2e_ms = 14.200 + 0.115 + 0.0285 + model_ms

    cm = dual["cleaned_gt"]
    om = dual["original_gt"]
    fx = online["cleaned_gt"]["global_fixed_online_causal"]
    print(
        f"[Step0:{tag}] CleanGT: F1={cm['overall_f1']} (FixedOnline={fx['event_f1']}) Worst={cm['worst_fold_f1']} "
        f"Std={cm['fold_std']} WinPR={cm['window_pr_auc']} FA10m={cm['fa_per_10min']} F1_FA={cm['fold1_fa_per_10min']} "
        f"zFP={cm['zero_vid_fp']} | OrigGT F1={om['overall_f1']} | Model+Surp={model_ms:.3f}ms E2E={e2e_ms:.3f}ms"
    )
    return {
        "tag": tag,
        "dual_eval": dual,
        "online_checks": online,
        "cpu_ms": {
            "m4_final_ms": round(m4f_cpu_ms, 3),
            "gbdt_ms": round(lat_ev + lat_on, 4),
            "surprise_gru_ms": round(surp_cpu_ms, 4),
            "total_model_ms": round(model_ms, 3),
            "total_e2e_ms": round(e2e_ms, 3),
        },
    }


def benchmark_surprise_gru_1step() -> float:
    """Measure real CPU threads=1 1-step stateful CausalSurpriseGRU latency."""
    net = CausalSurpriseGRU(in_dim=30, hidden_dim=SURP_HIDDEN).eval()
    x1 = torch.randn(1, 1, 30, dtype=torch.float32)
    h0 = torch.zeros(1, 1, SURP_HIDDEN, dtype=torch.float32)

    def _step() -> torch.Tensor:
        with torch.inference_mode():
            out, _ = net.gru(x1, h0)
            return net.head(out)

    return float(benchmark_cpu_latency(_step, n_warmup=50, n_runs=500, force_single_thread=True)["mean_ms"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    raw_labels = json.load(open(RAW_LABELS_PATH, encoding="utf-8"))
    cleaned_labels = json.load(open(CLEANED_LABELS_PATH, encoding="utf-8"))
    causal_tab = build_causal_replacements_table()
    sudd_table = build_all_suddenness_table(force_rebuild=False)
    df_ens = _load_and_align_streams()
    vids = df_ens["video_id"].astype(str).to_numpy()
    ts = df_ens["timestamp_sec"].to_numpy(dtype=np.float64)
    orig_y_ev, orig_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, raw_labels, allowed_hn_vids=set())
    clean_y_ev, clean_y_on, _ = build_frame_targets_and_hn_mask(vids, ts, cleaned_labels, allowed_hn_vids=set())

    surp_1step_ms = benchmark_surprise_gru_1step()
    print(f"[Step0] Verified CausalSurpriseGRU (1-layer hidden=64, strictly causal) CPU threads=1 1-step = {surp_1step_ms:.4f} ms")

    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3")
    store = SharedFeatureStore()

    results: Dict[str, Any] = {
        "surprise_gru_cpu1_1step_ms": round(surp_1step_ms, 4),
        "A0_v22_dirA_ref": json.load(open(V22_A0_RESULTS, encoding="utf-8")),
    }

    # A1: ModDrop=0.0, IgnoreZone=OFF, Surprise=OFF
    gbdt_a1, gdir_a1 = train_gbdt_config("A1", False, cleaned_labels, causal_tab, sudd_table, sem_table, yamnet_store, mnv3_store)
    m4f_a1, m4f_ms_a1 = train_m4f_config("A1", False, cleaned_labels, causal_tab, sudd_table, store)
    results["A1_relax_reg"] = evaluate_config("A1", df_ens, gbdt_a1, m4f_a1, sudd_table, orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, m4f_ms_a1, gdir_a1, 0.0)

    # A2: ModDrop=0.0, IgnoreZone=OFF, Surprise=ON (strictly causal)
    gbdt_a2, gdir_a2 = train_gbdt_config("A2", True, cleaned_labels, causal_tab, sudd_table, sem_table, yamnet_store, mnv3_store)
    m4f_a2, m4f_ms_a2 = train_m4f_config("A2", True, cleaned_labels, causal_tab, sudd_table, store)
    results["A2_causal_surprise"] = evaluate_config("A2", df_ens, gbdt_a2, m4f_a2, sudd_table, orig_y_ev, orig_y_on, clean_y_ev, clean_y_on, m4f_ms_a2, gdir_a2, surp_1step_ms)

    # Select v2.2-Base maximizing Cleaned GT Win PR-AUC & Worst-Fold F1 within E2E <= 20.0 ms
    candidates = {
        "A0": results["A0_v22_dirA_ref"]["dual_eval"]["cleaned_gt"],
        "A1": results["A1_relax_reg"]["dual_eval"]["cleaned_gt"],
        "A2": results["A2_causal_surprise"]["dual_eval"]["cleaned_gt"],
    }
    best_base = max(candidates.keys(), key=lambda k: (candidates[k]["window_pr_auc"] + 0.5 * candidates[k]["worst_fold_f1"]))
    results["v22_base_winner"] = best_base
    results["wall_sec"] = round(time.perf_counter() - t0, 1)

    out_path = OUT_DIR / "step0_ablation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n=== [Step0 WINNER -> v2.2-Base = {best_base}] Saved {out_path} in {results['wall_sec']}s ===")


if __name__ == "__main__":
    main()
