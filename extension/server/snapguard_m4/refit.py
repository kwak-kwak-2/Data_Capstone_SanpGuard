"""M4_Final 전처리 값과 Onset 사전 로짓을 민재 전체 압축본(new_version/)에서 다시 뽑아 bundle/derived/ 에 저장한다.

번들(team_handoff)에는 M4_Final 의 RobustScaler(놀람 3D + 의미 22D)와 자체 PCA(seed 42)가 없다.
민재 train_m4_final.prepare_fold_features 와 같은 호출로 학습 fold 에서 다시 맞추고 (학습은 안 함),
그 값으로 fold 검증 영상을 다시 예측해 민재 OOF 예측(contracts/oof_predictions_m4_final.parquet)과 비교한다.
Onset 513D 사전 로짓은 checkpoints/m4_ensemble/onset_513d_metrics.json 을 그대로 복사한다.

  cd server && .venv/bin/python -m snapguard_m4.refit <압축본>/Data_analyze_jump_scare/new_version   # 결과: bundle/derived/
"""
import os, sys, json, time
import numpy as np, pandas as pd
import shutil
from pathlib import Path
N = str(Path(sys.argv[1]).resolve())
OUT = str((Path(__file__).resolve().parent.parent / "bundle" / "derived"))
folds = [int(x) for x in sys.argv[2:]] or [0, 1, 2, 3, 4]
os.chdir(N); sys.path.insert(0, N)
import lightgbm  # noqa  (OpenMP 순서)
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler
import src.train_m4_final as T
from src.dataset_lookahead import get_fold
os.makedirs(OUT, exist_ok=True)
shutil.copy(Path(N) / "checkpoints" / "m4_ensemble" / "onset_513d_metrics.json", Path(OUT) / "onset_513d_metrics.json")
store = T.SharedFeatureStore()
oof = pd.read_parquet(T.OOF_PARQUET_PATH)
for k in folds:
    t0 = time.time()
    fd = get_fold(k=k, write_spec=False, past_steps=T.PAST_STEPS, future_steps=T.FUTURE_STEPS)
    tr, va = fd["train_df"].copy(), fd["val_df"].copy()
    surp = pd.read_parquet(T.CONTRACTS_DIR / f"surprise_fold{k}.parquet", columns=["video_id", "timestamp_sec"] + T.SURPRISE_COLS)
    for d in (tr, va):
        d["video_id"] = d["video_id"].astype(str); d["timestamp_sec"] = d["timestamp_sec"].astype(np.float64)
    surp["video_id"] = surp["video_id"].astype(str)
    tr = tr.merge(surp, on=["video_id", "timestamp_sec"], how="left").merge(store.semantic_df, on=["video_id", "timestamp_sec"], how="left")
    scale_cols = T.SURPRISE_COLS + T.SEMANTIC_ALL_COLS
    rob = RobustScaler().fit(tr[scale_cols].to_numpy(np.float64))
    yam = store.extract_raw_embeddings(tr, store.yamnet_map, 1024)
    yss = StandardScaler().fit(yam); ypca = PCA(n_components=T.PCA_DIM, random_state=T.SEED).fit(yss.transform(yam)); del yam
    mnv = store.extract_raw_embeddings(tr, store.mnv3_map, 576)
    mss = StandardScaler().fit(mnv); mpca = PCA(n_components=T.PCA_DIM, random_state=T.SEED).fit(mss.transform(mnv)); del mnv
    np.savez(f"{OUT}/m4_final_prep_fold{k}.npz", scale_cols=np.array(scale_cols), rob_center=rob.center_, rob_scale=rob.scale_,
             yam_mean=yss.mean_, yam_scale=yss.scale_, yam_pca_mean=ypca.mean_, yam_pca_comp=ypca.components_,
             mnv_mean=mss.mean_, mnv_scale=mss.scale_, mnv_pca_mean=mpca.mean_, mnv_pca_comp=mpca.components_)
    print(f"fold {k} fit {time.time()-t0:.0f}s solver yam={ypca._fit_svd_solver} mnv={mpca._fit_svd_solver}", flush=True)
    # 검증: 원래 함수로 val 특징을 만들어 체크포인트 예측 → OOF 와 비교
    trp, vap = T.prepare_fold_features(fd["train_df"], fd["val_df"], fold=k, store=store)
    ac = list(fd["audio_cols"]) + ["surprise_aud"] + T.SEMANTIC_AUDIO_COLS + T.YAMNET_PCA_COLS
    vc = list(fd["video_cols"]) + ["surprise_vis"] + T.SEMANTIC_VIDEO_COLS + T.MNV3_PCA_COLS
    cc = list(fd["cross_cols"]) + ["surprise_joint"] + T.SEMANTIC_CROSS_COLS
    ds = T.ContiguousWindowIndex(vap, ac + vc + cc, concept_cols=None)
    ck = torch.load(f"outputs/m4_final/fold{k}_best.pt", map_location="cpu", weights_only=True)
    m = T.M4FinalNet(**ck["config"]); m.load_state_dict(ck["state_dict"]); m.eval()
    ev, on = T.predict_full_split(m, ds, torch.device("cpu"))
    o = oof[oof["fold"] == k] if "fold" in oof.columns else oof
    mine = pd.DataFrame({"video_id": ds.video_id.astype(str), "timestamp_sec": ds.timestamp_sec, "ev": ev})
    j = mine.merge(o, on=["video_id", "timestamp_sec"], how="inner")
    print(f"  fold {k} 민재 OOF 예측과 비교: {len(j)}틱 최대 차이 {np.max(np.abs(j['ev'] - j['prob'])):.2e} 상관 {np.corrcoef(j['ev'], j['prob'])[0, 1]:.6f}", flush=True)
    del trp, vap, ds
