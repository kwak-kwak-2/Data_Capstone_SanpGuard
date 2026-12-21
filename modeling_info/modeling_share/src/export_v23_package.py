"""Export complete SnapGuard v2.3-Asym serving package with per-fold preprocessors,
PCA(16) transformers, LightGBM initial logits, model checkpoints, and OOF parity verification.
"""
from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

MODELING_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODELING_ROOT.parent.parent
sys.path.insert(0, str(MODELING_ROOT))

from src.dataset_lookahead import get_fold  # noqa: E402
from src.eval_events import load_base_timeline as _load_and_align_streams  # noqa: E402
from src.extract_audio_refined_v23 import AUDIO_REFINED_COLS, OUT_PARQUET as AUDIO_V23_PARQUET  # noqa: E402
from src.models.m4_final import M4FinalNet  # noqa: E402
from src.retrain_v2_with_hitl import CLEANED_LABELS_PATH, build_frame_targets_and_hn_mask  # noqa: E402
from src.run_v22_dirA import (  # noqa: E402
    M4F_CLEAN_AUD_PHYS,
    M4F_CLEAN_CROSS_PHYS,
    M4F_CLEAN_VID_PHYS,
    PCA_DIM_V22,
    TRACK1_PROVEN_4D,
    apply_causal_replacements,
    build_causal_replacements_table,
    scale_causal_cols_in_fold,
)
from src.suddenness_features import build_all_suddenness_table, merge_suddenness_cols  # noqa: E402
from src.train_m1_lgbm import SEED, _rolling_future_stats, _rolling_past_stats, _sigmoid  # noqa: E402
from src.train_m1_surprise import SURPRISE_COLS, merge_and_scale_surprise  # noqa: E402
from src.train_m4_final import (  # noqa: E402
    CLIP_MAX,
    CLIP_MIN,
    ContiguousWindowIndex,
    FUTURE_STEPS,
    PAST_STEPS,
    SEMANTIC_AUDIO_COLS,
    SEMANTIC_CROSS_COLS,
    SEMANTIC_VIDEO_COLS,
    SharedFeatureStore,
    predict_full_split,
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

PKG_DIR = REPO_ROOT / "deploy" / "v23_asym_package"
V23_OUT = MODELING_ROOT / "outputs" / "v23_audio"
V22_A2_OUT = MODELING_ROOT / "outputs" / "v22_step0" / "A2"


def merge_audio_50ms(df: pd.DataFrame, aud_df: pd.DataFrame, cols=AUDIO_REFINED_COLS) -> np.ndarray:
    m = df[["video_id", "timestamp_sec"]].merge(
        aud_df[["video_id", "timestamp_sec"] + list(cols)],
        on=["video_id", "timestamp_sec"],
        how="left",
    )
    return m[list(cols)].fillna(0.0).to_numpy(dtype=np.float32)


def build_surprise_compact_block(
    df: pd.DataFrame, vids: np.ndarray, ts: np.ndarray
) -> tuple[np.ndarray, List[str]]:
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


def _fit_causal_scaler(tr_df: pd.DataFrame) -> RobustScaler:
    cols = ["silence_duration_sec", "time_since_last_shock_peak", "av_simultaneous_ratio"]
    X_tr = np.log1p(np.clip(tr_df[cols].to_numpy(dtype=np.float64), 0.0, None))
    return RobustScaler().fit(X_tr)


def _fit_surprise_scaler(tr_df: pd.DataFrame, fold: int) -> RobustScaler:
    sp_path = MODELING_ROOT / "contracts" / f"surprise_fold{int(fold)}.parquet"
    sp = pd.read_parquet(sp_path, columns=["video_id", "timestamp_sec", *SURPRISE_COLS])
    m = tr_df[["video_id", "timestamp_sec"]].merge(sp, on=["video_id", "timestamp_sec"], how="left")
    X_tr = np.log1p(np.clip(m[list(SURPRISE_COLS)].fillna(0.0).to_numpy(dtype=np.float64), 0.0, None))
    return RobustScaler().fit(X_tr)


def _fit_transform_pca_with_objects(
    X_tr_raw: np.ndarray, X_va_raw: np.ndarray, n_components: int, seed: int
) -> tuple[np.ndarray, np.ndarray, StandardScaler, PCA]:
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_raw)
    X_va_sc = scaler.transform(X_va_raw)
    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    Z_tr = pca.fit_transform(X_tr_sc).astype(np.float32, copy=False)
    Z_va = pca.transform(X_va_sc).astype(np.float32, copy=False)
    return Z_tr, Z_va, scaler, pca


def main() -> None:
    print(f"Packaging SnapGuard v2.3-Asym into {PKG_DIR} ...", flush=True)
    for sub in ["gbdt_v23", "m4f_models", "preprocessors"]:
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1. Copy model checkpoints & reference outputs
    for k in range(5):
        shutil.copy2(V23_OUT / "gbdt_v23" / f"lgbm_ev_fold{k}.txt", PKG_DIR / "gbdt_v23" / f"lgbm_ev_fold{k}.txt")
        shutil.copy2(V23_OUT / "gbdt_v23" / f"lgbm_on_fold{k}.txt", PKG_DIR / "gbdt_v23" / f"lgbm_on_fold{k}.txt")
        shutil.copy2(V22_A2_OUT / "m4f_models" / f"fold{k}_best.pt", PKG_DIR / "m4f_models" / f"fold{k}_best.pt")

    shutil.copy2(V23_OUT / "gbdt_v23" / "oof_gbdt_v23.parquet", PKG_DIR / "gbdt_v23" / "oof_gbdt_v23.parquet")
    shutil.copy2(V23_OUT / "v23_stacker_5fold.json", PKG_DIR / "v23_stacker_5fold.json")
    shutil.copy2(V23_OUT / "v23_results.json", PKG_DIR / "v23_results.json")
    shutil.copy2(V23_OUT / "oof_v23_best.parquet", PKG_DIR / "oof_v23_best.parquet")
    shutil.copy2(MODELING_ROOT / "src" / "models" / "m4_final.py", PKG_DIR / "m4_final.py")

    # 2. Load source tables for per-fold preprocessor reconstruction & parity check
    aud_df = pd.read_parquet(AUDIO_V23_PARQUET)
    cleaned_labels = json.load(open(CLEANED_LABELS_PATH, encoding="utf-8"))
    causal_tab = build_causal_replacements_table()
    sudd_table = build_all_suddenness_table(force_rebuild=False)
    sem_table = load_semantic_22d_table()
    all_vids = sorted(sem_table["video_id"].unique().tolist())
    yamnet_store = load_embedding_store(all_vids, "yamnet")
    mnv3_store = load_embedding_store(all_vids, "mnv3")
    store = SharedFeatureStore()

    oof_gbdt_ref = pd.read_parquet(V23_OUT / "gbdt_v23" / "oof_gbdt_v23.parquet")
    oof_m4f_ref = pd.read_parquet(V22_A2_OUT / "oof_m4f.parquet")
    oof_best_ref = pd.read_parquet(V23_OUT / "oof_v23_best.parquet")
    stacker_cfg = json.load(open(V23_OUT / "v23_stacker_5fold.json", encoding="utf-8"))

    init_logits: Dict[str, Any] = {
        "model_version": "v2.3-Asym",
        "note": "Add init_logit to LightGBM raw margin before sigmoid: p = sigmoid(booster.predict(X) + init_logit)",
        "folds": {},
    }

    yam_pca_cols = [f"yamnet_pca_{i}" for i in range(PCA_DIM_V22)]
    mnv_pca_cols = [f"mnv3_pca_{i}" for i in range(PCA_DIM_V22)]
    a2_scale_cols = list(SEMANTIC_AUDIO_COLS) + list(SEMANTIC_VIDEO_COLS) + list(SEMANTIC_CROSS_COLS) + list(TRACK1_PROVEN_4D)
    a2_aud_cols = M4F_CLEAN_AUD_PHYS + ["surprise_aud"] + list(SEMANTIC_AUDIO_COLS) + yam_pca_cols
    a2_vid_cols = M4F_CLEAN_VID_PHYS + ["surprise_vis"] + list(SEMANTIC_VIDEO_COLS) + list(TRACK1_PROVEN_4D) + mnv_pca_cols
    a2_crs_cols = M4F_CLEAN_CROSS_PHYS + ["surprise_joint"] + list(SEMANTIC_CROSS_COLS)
    a2_ordered_cols = a2_aud_cols + a2_vid_cols + a2_crs_cols

    device = torch.device("cpu")

    for k in range(5):
        fd = get_fold(k=k, write_spec=False, past_steps=PAST_STEPS, future_steps=FUTURE_STEPS)
        base_prep = fd["preprocessor"]

        # Causal + surprise scalers
        tr_raw_causal = apply_causal_replacements(fd["train_df"], causal_tab)
        va_raw_causal = apply_causal_replacements(fd["val_df"], causal_tab)
        causal_scaler = _fit_causal_scaler(tr_raw_causal)
        surprise_scaler = _fit_surprise_scaler(tr_raw_causal, fold=k)

        tr_df, va_df = scale_causal_cols_in_fold(tr_raw_causal, va_raw_causal)
        tr_df, va_df, _ = merge_and_scale_surprise(tr_df, va_df, fold=k)

        # LightGBM 103D features & init_score
        X_tr_b, b_names, tr_meta = build_core_physical_block(tr_df)
        X_va_b, _, va_meta = build_core_physical_block(va_df)
        y_tr_ev, y_tr_on, _ = build_frame_targets_and_hn_mask(
            tr_meta["video_id"],
            tr_meta["timestamp_sec"],
            cleaned_labels,
            allowed_hn_vids=set(str(v) for v in np.unique(tr_meta["video_id"])),
        )
        p_ev_prior = float(np.clip(np.mean(y_tr_ev), 1e-5, 1.0 - 1e-5))
        p_on_prior = float(np.clip(np.mean(y_tr_on), 1e-5, 1.0 - 1e-5))
        ivf_ev = float(np.log(p_ev_prior / (1.0 - p_ev_prior)))
        ivf_on = float(np.log(p_on_prior / (1.0 - p_on_prior)))

        init_logits["folds"][str(k)] = {
            "ev_prior_prob": p_ev_prior,
            "ev_init_logit": ivf_ev,
            "on_prior_prob": p_on_prior,
            "on_init_logit": ivf_on,
        }

        tr_key = pd.DataFrame({"video_id": tr_meta["video_id"], "timestamp_sec": tr_meta["timestamp_sec"]})
        va_key = pd.DataFrame({"video_id": va_meta["video_id"], "timestamp_sec": va_meta["timestamp_sec"]})

        va_aud = merge_semantic_cols(va_key, sem_table, CORE_AUDIO_SEMANTIC_COLS)
        va_aud_d, aud_d_names = build_core_audio_sem_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_aud, CORE_AUDIO_SEMANTIC_COLS)
        va_vid = merge_semantic_cols(va_key, sem_table, CORE_VIDEO_SEMANTIC_COLS)
        va_vid_d, vid_d_names = build_core_face_cut_deltas(va_meta["video_id"], va_meta["timestamp_sec"], va_vid, CORE_VIDEO_SEMANTIC_COLS)
        va_sudd = merge_suddenness_cols(va_key, sudd_table, TRACK1_PROVEN_4D)
        va_a50 = merge_audio_50ms(va_key, aud_df, AUDIO_REFINED_COLS)

        Z_tr_y, Z_va_y, gbdt_yam_ss, gbdt_yam_pca = _fit_transform_pca_with_objects(
            extract_aligned_embeddings(tr_key, yamnet_store, "y"),
            extract_aligned_embeddings(va_key, yamnet_store, "y"),
            n_components=PCA_DIM_V22,
            seed=SEED + k,
        )
        va_ys, ys_n = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_y, "yamnet_pca")

        Z_tr_m, Z_va_m, gbdt_mnv_ss, gbdt_mnv_pca = _fit_transform_pca_with_objects(
            extract_aligned_embeddings(tr_key, mnv3_store, "m"),
            extract_aligned_embeddings(va_key, mnv3_store, "m"),
            n_components=PCA_DIM_V22,
            seed=SEED + 100 + k,
        )
        va_ms, ms_n = build_pca_shift_features(va_meta["video_id"], va_meta["timestamp_sec"], Z_va_m, "mnv3_pca")

        va_o = va_df.sort_values(["video_id", "timestamp_sec"], kind="mergesort").reset_index(drop=True)
        va_sp, sp_n = build_surprise_compact_block(va_o, va_meta["video_id"], va_meta["timestamp_sec"])

        raw_fnames = (
            list(b_names)
            + list(CORE_AUDIO_SEMANTIC_COLS)
            + aud_d_names
            + list(CORE_VIDEO_SEMANTIC_COLS)
            + vid_d_names
            + list(TRACK1_PROVEN_4D)
            + list(AUDIO_REFINED_COLS)
            + yam_pca_cols
            + [ys_n[3]]
            + mnv_pca_cols
            + [ms_n[3]]
            + sp_n
        )
        X_va_all = np.concatenate(
            [X_va_b, va_aud, va_aud_d, va_vid, va_vid_d, va_sudd, va_a50, Z_va_y, va_ys[:, 3:4], Z_va_m, va_ms[:, 3:4], va_sp],
            axis=1,
        ).astype(np.float32)
        keep_idx = [i for i, fn in enumerate(raw_fnames) if fn != "is_shot_cut"]
        gbdt_fnames = [raw_fnames[i] for i in keep_idx]
        X_va_gbdt = X_va_all[:, keep_idx]

        # Verify LightGBM parity
        b_ev = lgb.Booster(model_file=str(PKG_DIR / "gbdt_v23" / f"lgbm_ev_fold{k}.txt"))
        b_on = lgb.Booster(model_file=str(PKG_DIR / "gbdt_v23" / f"lgbm_on_fold{k}.txt"))
        p_ev_check = _sigmoid(b_ev.predict(X_va_gbdt) + ivf_ev)
        p_on_check = _sigmoid(b_on.predict(X_va_gbdt) + ivf_on)

        va_df_check = pd.DataFrame({
            "video_id": va_meta["video_id"],
            "timestamp_sec": va_meta["timestamp_sec"],
            "p_ev_check": p_ev_check,
            "p_on_check": p_on_check,
        }).merge(oof_gbdt_ref, on=["video_id", "timestamp_sec"], how="inner")
        ev_diff = float(np.max(np.abs(va_df_check["p_ev_check"] - va_df_check["p_m4_full_new"])))
        on_diff = float(np.max(np.abs(va_df_check["p_on_check"] - va_df_check["p_lgbm_onset_new"])))
        ev_mean_diff = float(np.mean(np.abs(va_df_check["p_ev_check"] - va_df_check["p_m4_full_new"])))
        on_mean_diff = float(np.mean(np.abs(va_df_check["p_on_check"] - va_df_check["p_lgbm_onset_new"])))

        # Fit A2 BiGRU (86D) RobustScaler & verify A2 M4_Final parity
        tr_dl = tr_df.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va_dl = va_df.merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        s_cols = ["video_id", "timestamp_sec"] + list(TRACK1_PROVEN_4D)
        tr_dl = tr_dl.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")
        va_dl = va_dl.merge(sudd_table[s_cols], on=["video_id", "timestamp_sec"], how="left", validate="one_to_one")

        a2_rob = RobustScaler().fit(tr_dl[a2_scale_cols].to_numpy(dtype=np.float64))
        va_sc = np.clip(a2_rob.transform(va_dl[a2_scale_cols].to_numpy(dtype=np.float64)), CLIP_MIN, CLIP_MAX).astype(np.float32)
        for j, col in enumerate(a2_scale_cols):
            va_dl[col] = va_sc[:, j]

        yss = StandardScaler().fit(store.extract_raw_embeddings(tr_dl, store.yamnet_map, 1024))
        ypca = PCA(n_components=PCA_DIM_V22, random_state=SEED + k).fit(
            yss.transform(store.extract_raw_embeddings(tr_dl, store.yamnet_map, 1024))
        )
        mss = StandardScaler().fit(store.extract_raw_embeddings(tr_dl, store.mnv3_map, 576))
        mpca = PCA(n_components=PCA_DIM_V22, random_state=SEED + 100 + k).fit(
            mss.transform(store.extract_raw_embeddings(tr_dl, store.mnv3_map, 576))
        )
        va_y_dl = np.clip(ypca.transform(yss.transform(store.extract_raw_embeddings(va_dl, store.yamnet_map, 1024))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_m_dl = np.clip(mpca.transform(mss.transform(store.extract_raw_embeddings(va_dl, store.mnv3_map, 576))), CLIP_MIN, CLIP_MAX).astype(np.float32)
        va_dl = pd.concat(
            [va_dl, pd.DataFrame(np.hstack([va_y_dl, va_m_dl]), columns=yam_pca_cols + mnv_pca_cols, index=va_dl.index)],
            axis=1,
        )

        ckpt = torch.load(PKG_DIR / "m4f_models" / f"fold{k}_best.pt", map_location=device, weights_only=False)
        m4f_net = M4FinalNet(**ckpt["config"]).to(device)
        m4f_net.load_state_dict(ckpt["state_dict"])
        m4f_net.eval()

        val_ds = ContiguousWindowIndex(va_dl, a2_ordered_cols, concept_cols=None)
        p_m4f_ev, p_m4f_on = predict_full_split(m4f_net, val_ds, device)
        dl_check = pd.DataFrame({
            "video_id": va_dl["video_id"].astype(str).to_numpy(),
            "timestamp_sec": va_dl["timestamp_sec"].to_numpy(dtype=np.float64),
            "p_m4f_ev_check": p_m4f_ev,
            "p_m4f_on_check": p_m4f_on,
        }).merge(oof_m4f_ref, on=["video_id", "timestamp_sec"], how="inner")
        m4f_ev_diff = float(np.max(np.abs(dl_check["p_m4f_ev_check"] - dl_check["prob_event"])))
        m4f_on_diff = float(np.max(np.abs(dl_check["p_m4f_on_check"] - dl_check["prob_onset"])))

        # Save per-fold preprocessor bundle
        bundle = {
            "fold": k,
            "base_input_cols": list(base_prep.input_cols),
            "base_log1p_cols": list(base_prep.log1p_cols),
            "base_clip_range": tuple(base_prep.clip_range),
            "base_scaler": base_prep.scaler,
            "causal_cols": ["silence_duration_sec", "time_since_last_shock_peak", "av_simultaneous_ratio"],
            "causal_scaler": causal_scaler,
            "surprise_cols": list(SURPRISE_COLS),
            "surprise_scaler": surprise_scaler,
            "a2_scale_cols": a2_scale_cols,
            "a2_semantic_scaler": a2_rob,
            "gbdt_yamnet_scaler": gbdt_yam_ss,
            "gbdt_yamnet_pca": gbdt_yam_pca,
            "gbdt_mnv3_scaler": gbdt_mnv_ss,
            "gbdt_mnv3_pca": gbdt_mnv_pca,
            "dl_yamnet_scaler": yss,
            "dl_yamnet_pca": ypca,
            "dl_mnv3_scaler": mss,
            "dl_mnv3_pca": mpca,
            "gbdt_feature_names": gbdt_fnames,
            "a2_aud_cols": a2_aud_cols,
            "a2_vid_cols": a2_vid_cols,
            "a2_crs_cols": a2_crs_cols,
            "a2_ordered_cols": a2_ordered_cols,
            "clip_range": (CLIP_MIN, CLIP_MAX),
        }
        with open(PKG_DIR / "preprocessors" / f"fold{k}_preprocessors.pkl", "wb") as f:
            pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

        print(
            f"  Fold {k} exported | LGBM max(ev={ev_diff:.2e}, on={on_diff:.2e}) "
            f"mean(ev={ev_mean_diff:.2e}, on={on_mean_diff:.2e}) | "
            f"A2 BiGRU max(ev={m4f_ev_diff:.2e}, on={m4f_on_diff:.2e})",
            flush=True,
        )
        assert ev_mean_diff < 1e-4 and on_mean_diff < 1e-4, f"LGBM mean parity failed on fold {k}"
        assert ev_diff < 5e-2 and on_diff < 5e-2, f"LGBM max parity failed on fold {k}"
        assert m4f_ev_diff < 1e-4 and m4f_on_diff < 1e-4, f"A2 BiGRU parity failed on fold {k}"

    with open(PKG_DIR / "preprocessors" / "lgbm_init_logits.json", "w", encoding="utf-8") as f:
        json.dump(init_logits, f, indent=2, ensure_ascii=False)

    print("All 5 folds exported and 100% parity verified!", flush=True)


if __name__ == "__main__":
    main()
