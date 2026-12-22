"""민재 M4_Ensemble 을 로컬 서버 Engine 으로 감싼 것.

흐름 (틱 i 기준, L = 지금까지 받은 마지막 틱):
  1) 틱이 오면: 18D 기본 피처(민재 extract_features 함수) + 전조 피처(YAMNet·VAD·컷·얼굴·MobileNet)를 틱 하나씩 계산해 쌓는다.
     전조 피처는 22,050→16,000Hz 변환에 다음 틱 소리가 필요해서 1틱 늦게 계산한다.
  2) i = L-9 가 되면 (미래 8틱 피처 + 파생 피처의 1틱 선행) 기본 모델 7개의 확률을 낸다.
     M4_LGBM Full / AudioOnly, Onset 513D, M4_Final 사건·시작, M3_Surprise, M1_Surprise
  3) j = i-8 이 되면 (스태커의 미래 8틱) 97D 메타 피처 → 0.45·logreg + 0.55·meta_lgbm_bin → EMA(0.5) → 점수.
  그래서 점수는 17틱(8.5초) 늦게 나온다. 확장은 보통 15초 이상 앞서 틱을 보낸다.

피처 계산은 학습 코드 함수를 그대로 부른다 (최근 WINDOW 틱만 잘라서, 결과는 처음부터 계산한 것과 같다).
학습 때 맞춘 값 (m4_runtime/derived/, refit_m4final.py 로 민재 학습 데이터에서 다시 뽑음, OOF 예측과 오차 5e-5 이하):
  m4_final_prep_fold{k}.npz  M4_Final 의 RobustScaler(놀람 3D + 의미 22D), YAMNet/MobileNet StandardScaler + PCA(32)
  onset_513d_metrics.json    Onset 513D 의 fold별 사전 로짓 (민재 checkpoints/m4_ensemble)

환경변수
  SNAPGUARD_M4_FOLDS   쓸 fold 목록 (기본 "0,1,2,3,4", 평균). 대조용으로는 "0".
  SNAPGUARD_M4_BUNDLE  번들 위치 (기본 server/m4_runtime)
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.signal import resample_poly

from snapguard_server.engine import Engine, Score, Session, SessionInfo, Tick

from . import minjae as mj
from .derived import add_derived
from .precursor import SEMANTIC_COLS, PrecursorModels, PrecursorState

BASE_LAG = 9  # 기본 모델 확률이 확정되는 지연 (미래 8틱 + 파생 피처 1틱 선행)
META_LAG = 8  # 스태커 메타 피처의 미래 8틱
LOOKAHEAD = BASE_LAG + META_LAG
WINDOW = 128  # 기본 피처를 다시 계산하는 최근 틱 수. GRU 20 + 롤링 12 + 모델 과거 40 + 여유
META_WINDOW = 96  # 메타 피처 (과거 60틱 중앙값 + 미래 8틱)
EMA_ALPHA = 0.5
THRESHOLD = 0.275


SURPRISE_COLS = ["surprise_aud", "surprise_vis", "surprise_joint"]
PROB_COLS = ["p_m4_full", "p_m4_audio", "p_lgbm_onset", "p_m4f_event", "p_m4f_onset", "p_m3_surp", "p_m1_surp"]


def _sig(x):
    return mj.m1l._sigmoid(np.asarray(x, dtype=np.float64))


def _embedding_pca(x, mean, scale, pca_mean, components):
    # sklearn StandardScaler와 PCA의 계산 순서와 입력 정밀도를 유지한다.
    z = x.copy()
    z -= mean
    z /= scale
    return (z @ components.T - pca_mean @ components.T).astype(np.float32)


def _load_preprocessing(sp, k, cols, log_cols):
    path = sp / f"preprocess_fold{k}.npz"
    if path.exists() or not os.environ.get("SNAPGUARD_M4_BUNDLE"):
        with np.load(path, allow_pickle=False) as params:
            return dict(params)

    # 기존 개발 환경에서 명시적으로 지정한 로컬 번들과의 호환용.
    import pickle
    with (sp / f"1_surprise_gru_30d_scaler_fold{k}.pkl").open("rb") as f:
        gs = pickle.load(f)
    if list(gs["columns"]) != cols or set(gs["log1p_cols"]) != log_cols:
        raise RuntimeError(f"fold{k}: GRU 스케일러 열 구성이 다릅니다")
    data = {"gru_center": gs["scaler"].center_, "gru_scale": gs["scaler"].scale_}
    with (sp / f"3_yamnet_mobilenet_std_pca32_fold{k}.pkl").open("rb") as f:
        pca = pickle.load(f)
    for name in ("yamnet", "mobilenet"):
        ss, proj = pca[name + "_standard_scaler"], pca[name + "_pca32"]
        data[name + "_mean"], data[name + "_scale"] = ss.mean_, ss.scale_
        data[name + "_pca_mean"], data[name + "_pca_comp"] = proj.mean_, proj.components_
    return data


class FoldModels:
    def __init__(self, k: int) -> None:
        B = mj.BUNDLE
        ck, sp = B / "checkpoints", B / "scalers_and_params"
        self.k = k
        spec = json.loads((B / "contracts" / f"feature_spec_fold{k}.json").read_text())
        self.input_cols: List[str] = spec["input_cols"]
        self.audio_cols, self.video_cols, self.cross_cols = spec["audio_cols"], spec["video_cols"], spec["cross_cols"]
        self.log1p_cols = set(spec["log1p_cols"])
        self.center = np.asarray(spec["scaler_params"]["center"], dtype=np.float64)
        self.scale = np.asarray(spec["scaler_params"]["scale"], dtype=np.float64)

        g = torch.load(ck / f"surprise_gru_fold{k}.pt", map_location="cpu", weights_only=True)
        self.gru = mj.CausalSurpriseGRU(in_dim=g["in_dim"], hidden_dim=g["hidden_dim"])
        self.gru.load_state_dict(g["state_dict"])
        self.gru.eval()
        self.gru_cols = self.audio_cols + self.video_cols
        params = _load_preprocessing(sp, k, self.gru_cols, self.log1p_cols)
        self.gru_center, self.gru_scale = params["gru_center"], params["gru_scale"]
        suffixes = ("_mean", "_scale", "_pca_mean", "_pca_comp")
        self.yam_pca = tuple(params["yamnet" + key] for key in suffixes)
        self.mnv_pca = tuple(params["mobilenet" + key] for key in suffixes)

        s2 = json.loads((sp / "2_m4_lgbm_surprise_scalers_5fold.json").read_text())[str(k)]
        self.surp_lgbm_c, self.surp_lgbm_s = np.asarray(s2["center"]), np.asarray(s2["scale"])

        m3 = torch.load(ck / f"m3_surprise_fold{k}_best.pt", map_location="cpu", weights_only=True)
        self.m3 = mj.m3s.BiGRUSurpriseMT(**m3["config"])
        self.m3.load_state_dict(m3["state_dict"])
        self.m3.eval()
        self.surp_m3_c = np.asarray(m3["surprise_scaler"]["center"])
        self.surp_m3_s = np.asarray(m3["surprise_scaler"]["scale"])

        m4 = torch.load(ck / f"m4_final_fold{k}_best.pt", map_location="cpu", weights_only=True)
        self.m4f = mj.M4FinalNet(**m4["config"])
        self.m4f.load_state_dict(m4["state_dict"])
        self.m4f.eval()

        lb = mj.lightgbm.Booster
        self.lgb_full = lb(model_file=str(ck / f"lgbm_full_fold{k}.txt"))
        self.lgb_audio = lb(model_file=str(ck / f"lgbm_audioonly_fold{k}.txt"))
        self.lgb_onset = lb(model_file=str(ck / f"lgbm_onset_513d_fold{k}.txt"))
        self.lgb_m1 = lb(model_file=str(ck / f"lgbm_surprise_fold{k}.txt"))
        self.meta_bin = lb(model_file=str(ck / f"meta_lgbm_bin_fold{k}.txt"))

        st = json.loads((sp / "4_stacker_scaler_logreg_weights_5fold.json").read_text())
        f = st["folds"][str(k)]
        self.meta_names: List[str] = st["feature_names"]
        self.lr_mean = np.asarray(f["standard_scaler_mean"])
        self.lr_scale = np.asarray(f["standard_scaler_scale"])
        self.lr_coef = np.asarray(f["logreg_coef"]).reshape(-1)
        self.lr_int = float(np.asarray(f["logreg_intercept"]).reshape(-1)[0])
        self.w_lr, self.w_bin = st["blend_weights"]["logreg"], st["blend_weights"]["meta_lgbm_bin"]

        # M4_Final 전처리 (train_m4_final.prepare_fold_features 와 같은 값)
        d = B / "derived"
        fp = np.load(d / f"m4_final_prep_fold{k}.npz")
        if list(fp["scale_cols"]) != SURPRISE_COLS + list(mj.m4f.SEMANTIC_ALL_COLS):
            raise RuntimeError(f"fold{k}: M4_Final 스케일러 열 구성이 다릅니다")
        self.m4f_c, self.m4f_s = fp["rob_center"], fp["rob_scale"]
        self.m4f_yam = (fp["yam_mean"], fp["yam_scale"], fp["yam_pca_mean"], fp["yam_pca_comp"])
        self.m4f_mnv = (fp["mnv_mean"], fp["mnv_scale"], fp["mnv_pca_mean"], fp["mnv_pca_comp"])
        info = json.loads((d / "onset_513d_metrics.json").read_text())["fold_info"]
        self.onset_init = float(next(x["init_logit"] for x in info if int(x["fold"]) == k))
        self.checked_names = False

    # ---- 기본 모델 7개 ----
    def base_probs(self, raw: pd.DataFrame, sem: pd.DataFrame, yam: np.ndarray, mnv: np.ndarray, idx: int) -> Dict[str, float]:
        """raw/sem/yam/mnv: 최근 창(같은 행 순서). idx: 창 안에서 점수를 낼 행."""
        n = len(raw)
        X = raw[self.input_cols].to_numpy(dtype=np.float64).copy()
        for j, c in enumerate(self.input_cols):
            if c in self.log1p_cols:
                X[:, j] = np.log1p(np.clip(X[:, j], 0.0, None))
        X43 = np.clip((X - self.center) / self.scale, -5.0, 5.0).astype(np.float32)

        # 놀람 GRU (30D, 과거 20틱)
        G = raw[self.gru_cols].to_numpy(dtype=np.float32).copy()
        G = np.nan_to_num(G, nan=0.0, posinf=0.0, neginf=0.0)
        for j, c in enumerate(self.gru_cols):
            if c in self.log1p_cols:
                G[:, j] = np.log1p(np.maximum(G[:, j], 0.0))
        G -= self.gru_center
        G /= self.gru_scale
        G = np.clip(G, -5.0, 5.0)
        pred = mj_surprise_predict(self.gru, G)
        diff = G - pred
        na = len(self.audio_cols)
        surp = np.stack([np.linalg.norm(diff[:, :na], axis=1), np.linalg.norm(diff[:, na:], axis=1), np.linalg.norm(diff, axis=1)], axis=1)
        s_lgbm = np.clip((np.log1p(np.clip(surp, 0.0, None)) - self.surp_lgbm_c) / self.surp_lgbm_s, -5.0, 5.0).astype(np.float32)
        s_m3 = np.clip((surp - self.surp_m3_c) / self.surp_m3_s, -5.0, 5.0).astype(np.float32)

        vids = np.full(n, "v", dtype=object)
        ts = raw["timestamp_sec"].to_numpy(dtype=np.float64)
        d46 = pd.DataFrame(X43, columns=self.input_cols)
        for j, c in enumerate(SURPRISE_COLS):
            d46[c] = s_lgbm[:, j]
        d46.insert(0, "timestamp_sec", ts)
        d46.insert(0, "video_id", vids)
        d46["is_jumpscare_event"] = 0
        d46["is_jumpscare_onset"] = 0
        base46 = self.input_cols + SURPRISE_COLS
        X286, names286, _ = mj.m1s.build_surprise_temporal_features(d46, base46)

        A = sem[list(mj.m4l.AUDIO_SEMANTIC_COLS)].to_numpy(dtype=np.float32)
        aud_blk, aud_names = mj.m4l.build_semantic_temporal_block(vids, ts, A, mj.m4l.AUDIO_SEMANTIC_COLS, mj.m4l.AUDIO_TEMPORAL_COLS)
        Zy = _embedding_pca(yam, *self.yam_pca)
        ysh, ysh_names = mj.m4l.build_pca_shift_features(vids, ts, Zy, "yamnet_pca")
        V = sem[list(mj.m4l.VIDEO_SEMANTIC_COLS)].to_numpy(dtype=np.float32)
        vid_blk, vid_names = mj.m4l.build_semantic_temporal_block(vids, ts, V, mj.m4l.VIDEO_SEMANTIC_COLS, mj.m4l.VIDEO_SEMANTIC_COLS)
        Zm = _embedding_pca(mnv, *self.mnv_pca)
        msh, msh_names = mj.m4l.build_pca_shift_features(vids, ts, Zm, "mnv3_pca")

        r = slice(idx, idx + 1)
        audio_row = np.concatenate([X286[r], aud_blk[r], Zy[r], ysh[r]], axis=1)
        full_row = np.concatenate([audio_row, vid_blk[r], Zm[r], msh[r]], axis=1)
        if not self.checked_names:
            pca = mj.m4l.PCA_DIM
            audio_names = list(names286) + aud_names + [f"yamnet_pca_{i}" for i in range(pca)] + ysh_names
            full_names = audio_names + vid_names + [f"mnv3_pca_{i}" for i in range(pca)] + msh_names
            for b, nm in ((self.lgb_full, full_names), (self.lgb_onset, full_names), (self.lgb_audio, audio_names), (self.lgb_m1, list(names286))):
                if b.feature_name() != nm:
                    raise RuntimeError(f"fold{self.k}: 피처 이름/순서가 모델과 다릅니다 ({b.num_feature()}개)")
            self.checked_names = True

        out = {
            "p_m1_surp": float(_sig(self.lgb_m1.predict(X286[r], num_threads=1))[0]),
            "p_m4_full": float(_sig(self.lgb_full.predict(full_row, num_threads=1))[0]),
            "p_m4_audio": float(_sig(self.lgb_audio.predict(audio_row, num_threads=1))[0]),
            "p_lgbm_onset": float(_sig(self.lgb_onset.predict(full_row, num_threads=1) + self.onset_init)[0]),
        }

        # 시퀀스 모델: [idx-40, idx+8], 영상 처음/끝은 가장자리 값 반복 (학습의 np.pad mode="edge")
        P, F = mj.m3s.PAST_STEPS, mj.m3s.FUTURE_STEPS
        widx = np.clip(np.arange(idx - P, idx + F + 1), 0, n - 1)
        col = {c: X43[:, j] for j, c in enumerate(self.input_cols)}
        for j, c in enumerate(SURPRISE_COLS):
            col[c] = s_m3[:, j]
        m3_cols = self.audio_cols + ["surprise_aud"] + self.video_cols + ["surprise_vis"] + self.cross_cols + ["surprise_joint"]
        xm3 = np.stack([col[c] for c in m3_cols], axis=1)[widx][None].astype(np.float32)

        # M4_Final: 놀람 3D(원래 값) + 의미 22D 를 한 RobustScaler 로, 임베딩은 M4_Final 자체 PCA 로 (M4_LGBM 과 다름)
        R = np.concatenate([surp, sem[mj.m4f.SEMANTIC_ALL_COLS].to_numpy(dtype=np.float64)], axis=1)
        R = np.clip((R - self.m4f_c) / self.m4f_s, -5.0, 5.0).astype(np.float32)
        m4_m3 = dict(col)
        for j, c in enumerate(SURPRISE_COLS + list(mj.m4f.SEMANTIC_ALL_COLS)):
            m4_m3[c] = R[:, j]
        Zy4, Zm4 = _pca(yam, *self.m4f_yam), _pca(mnv, *self.m4f_mnv)
        for i in range(mj.m4f.PCA_DIM):
            m4_m3[f"yamnet_pca_{i}"] = Zy4[:, i]
            m4_m3[f"mnv3_pca_{i}"] = Zm4[:, i]
        m4_cols = (
            self.audio_cols + ["surprise_aud"] + mj.m4f.SEMANTIC_AUDIO_COLS + mj.m4f.YAMNET_PCA_COLS
            + self.video_cols + ["surprise_vis"] + mj.m4f.SEMANTIC_VIDEO_COLS + mj.m4f.MNV3_PCA_COLS
            + self.cross_cols + ["surprise_joint"] + mj.m4f.SEMANTIC_CROSS_COLS
        )
        xm4 = np.stack([m4_m3[c] for c in m4_cols], axis=1)[widx][None].astype(np.float32)
        with torch.inference_mode():
            ev3, _ = self.m3(torch.from_numpy(xm3))
            ev4, on4 = self.m4f(torch.from_numpy(xm4), return_concept_proj=False)
        out["p_m3_surp"] = float(torch.sigmoid(ev3).reshape(-1)[0])
        out["p_m4f_event"] = float(torch.sigmoid(ev4).reshape(-1)[0])
        out["p_m4f_onset"] = float(torch.sigmoid(on4).reshape(-1)[0])
        return out

    # ---- 스태커 ----
    def stack(self, meta: pd.DataFrame, jdx: int) -> float:
        X, names = mj.ens.build_meta_features(meta)
        if names != self.meta_names or self.meta_bin.feature_name() != names:
            raise RuntimeError(f"fold{self.k}: 메타 피처 이름/순서가 다릅니다")
        x = X[jdx:jdx + 1].astype(np.float64)
        z = ((x - self.lr_mean) / self.lr_scale) @ self.lr_coef + self.lr_int
        p_lr = float(1.0 / (1.0 + np.exp(-z[0])))
        p_bin = float(self.meta_bin.predict(x, num_threads=1)[0])
        return self.w_lr * p_lr + self.w_bin * p_bin


def _pca(x: np.ndarray, mean, scale, pca_mean, comp) -> np.ndarray:
    """StandardScaler → PCA.transform (whiten 없음) → ±5 자르기. sklearn 객체 없이 같은 계산"""
    z = (np.asarray(x, dtype=np.float64) - mean) / scale
    return np.clip((z - pca_mean) @ comp.T, -5.0, 5.0).astype(np.float32)


def mj_surprise_predict(model, arr: np.ndarray) -> np.ndarray:
    from m4_runtime.src.surprise import predict_video_causal_20step

    return predict_video_causal_20step(model, arr, device=torch.device("cpu"))


CTX_RAW = ["visual_shock", "abs_darkness_deriv", "rms_surge", "hf_scream", "av_shock_prod", "time_since_last_shock_peak",
           "is_intro_15s", "is_outro_20s", "relative_progress"]
CTX_SEM = ["vad_speech_prob", "yamnet_scream", "yamnet_music", "yamnet_silence", "flow_radial_div", "is_shot_cut",
           "shot_duration_sec", "num_faces", "max_face_area_ratio"]


class M4Session(Session):
    def __init__(self, eng: "M4Engine", info: SessionInfo) -> None:
        self.e = eng
        self.info = info
        self.pre = PrecursorState(eng.pre_models)
        self.ts: List[float] = []
        self.base_rows: List[Dict[str, float]] = []
        self.prev_spec = None
        self.prev_gray: Optional[np.ndarray] = None
        self.a22: List[np.ndarray] = []  # 최근 몇 틱의 22,050Hz (16k 변환용)
        self.frames: List[np.ndarray] = []  # 전조 피처가 아직 안 된 틱의 320x180 BGR
        self.probs: List[Dict[str, float]] = []  # 행 i 의 기본 확률 (폴드별 리스트)
        self.ctx: List[Dict[str, float]] = []
        self.ema: Optional[float] = None
        self.timing_ms: List[float] = []

    # 학습 ETL 과 같은 크기로 바꾸기
    @staticmethod
    def _frames(tick: Tick):
        rgb = tick.frame
        gray160 = getattr(tick, "gray160", None)
        if gray160 is None:
            small = cv2.resize(rgb, (mj.ef.VIDEO_WIDTH, mj.ef.VIDEO_HEIGHT), interpolation=cv2.INTER_AREA).astype(np.float64)
            gray160 = (0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) / 255.0
        bgr320 = getattr(tick, "bgr320", None)
        if bgr320 is None:
            bgr320 = cv2.cvtColor(cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        return gray160, bgr320

    def _push_base(self, tick: Tick, gray: np.ndarray) -> None:
        a = tick.audio.astype(np.float64)
        if tick.sample_rate != mj.ef.SR or len(a) != mj.ef.SAMPLES_PER_FRAME:
            raise ValueError(f"오디오는 {mj.ef.SR}Hz {mj.ef.SAMPLES_PER_FRAME}샘플이어야 합니다")
        feats, self.prev_spec = mj.ef.compute_audio_frame_features(a, self.prev_spec)
        if self.prev_gray is None:
            flow = shock = 0.0
        else:
            flow = mj.ef.compute_single_scale_block_flow(self.prev_gray, gray)
            shock = float(np.mean(np.abs(gray - self.prev_gray)))
        self.prev_gray = gray
        feats.update(flow_mag=flow, visual_shock=shock, darkness=1.0 - float(np.mean(gray)))
        self.base_rows.append(feats)

    def _push_precursor(self) -> None:
        """다음 틱 소리가 들어온 틱까지 전조 피처 계산 (16k 변환 가장자리 효과를 피하려고 1틱 늦게)."""
        i = len(self.pre.rows)
        while i < len(self.ts) - 1:
            a16 = self._audio16(i)
            self.pre.push(self.ts[i], a16, self.frames[i])
            self.frames[i] = None  # 메모리
            i += 1

    def _audio16(self, i: int) -> np.ndarray:
        a16 = self._a16_override.get(i) if hasattr(self, "_a16_override") else None
        if a16 is not None:
            return a16
        lo = max(0, i - 2)
        seg = np.concatenate([self.a22[k] for k in range(lo, min(i + 2, len(self.a22)))])
        y = resample_poly(seg, 320, 441).astype(np.float32)
        off = (i - lo) * 8000
        return y[off:off + 8000]

    def _raw_window(self, lo: int, hi: int) -> pd.DataFrame:
        df = pd.DataFrame(self.base_rows)
        df.insert(0, "timestamp_sec", np.asarray(self.ts))
        # 학습 extract_features_from_media 의 후처리 (영상 전체 기준) 를 그대로
        df["rms_surge"] = (df["rms"] - df["rms"].shift(1).rolling(window=10, min_periods=1).mean()).fillna(0.0).clip(lower=0.0)
        df["rms_deriv"] = df["rms"].diff().fillna(0.0)
        df["attack_accel"] = df["rms_deriv"].diff().fillna(0.0)
        valid = (df["rms"] >= mj.ef.NOISE_GATE_RMS) & (df["rms"].shift(1, fill_value=0.0) >= mj.ef.NOISE_GATE_RMS)
        df["centroid_slope"] = np.where(valid, df["centroid"].diff().fillna(0.0), 0.0)
        df["ewma_diff_rms"] = df["rms"].ewm(alpha=0.60, adjust=False).mean() - df["rms"].ewm(alpha=0.15, adjust=False).mean()
        df["flow_deriv"] = df["flow_mag"].diff().fillna(0.0)
        df["darkness_deriv"] = df["darkness"].diff().fillna(0.0)
        df["ewma_diff_flow"] = df["flow_mag"].ewm(alpha=0.60, adjust=False).mean() - df["flow_mag"].ewm(alpha=0.15, adjust=False).mean()
        df = add_derived(df, self.info.duration)
        df["video_id"] = "v"
        df = mj.pre.add_jcut_proxy_feature(df)
        return df.iloc[lo:hi].reset_index(drop=True)

    def push(self, tick: Tick) -> List[Score]:
        t0 = time.perf_counter()
        gray, bgr = self._frames(tick)
        self.ts.append(float(tick.t))
        self.a22.append(tick.audio.astype(np.float64))
        if len(self.a22) > 4:
            self.a22[-5] = None  # 16k 변환엔 최근 4틱만 필요
        a16 = getattr(tick, "audio16k", None)
        if a16 is not None:
            if not hasattr(self, "_a16_override"):
                self._a16_override = {}
            self._a16_override[len(self.ts) - 1] = a16
        self.frames.append(bgr)
        self._push_base(tick, gray)
        self._push_precursor()

        out: List[Score] = []
        L = len(self.ts) - 1
        i = L - BASE_LAG
        if i >= 0 and len(self.pre.rows) > i + META_LAG:
            self._score_base(i)
            j = i - META_LAG
            if j >= 0:
                p = self._score_meta(j)
                self.ema = p if self.ema is None else EMA_ALPHA * p + (1 - EMA_ALPHA) * self.ema
                out.append(Score(t=self.ts[j], score=float(self.ema), alert=None))
        self.timing_ms.append((time.perf_counter() - t0) * 1000)
        return out

    def _score_base(self, i: int) -> None:
        hi = len(self.pre.rows)  # 전조 피처가 있는 행까지
        lo = max(0, hi - WINDOW)
        raw = self._raw_window(lo, hi)
        sem = pd.DataFrame(self.pre.rows[lo:hi])
        yam = np.stack(self.pre.yamnet_emb[lo:hi])
        mnv = np.stack(self.pre.mnv3_emb[lo:hi])
        per_fold = [f.base_probs(raw, sem, yam, mnv, i - lo) for f in self.e.folds]
        self.probs.append(per_fold)
        r = raw.iloc[i - lo]
        ctx = {c: float(r[c]) for c in CTX_RAW}
        ctx.update({c: float(self.pre.rows[i][c]) for c in CTX_SEM})
        self.ctx.append(ctx)

    def _score_meta(self, j: int) -> float:
        hi = len(self.probs)
        lo = max(0, hi - META_WINDOW)
        ps = []
        for fi, f in enumerate(self.e.folds):
            rows = [{**self.probs[r][fi], **self.ctx[r]} for r in range(lo, hi)]
            meta = pd.DataFrame(rows)
            meta.insert(0, "timestamp_sec", np.asarray(self.ts[lo:hi]))
            meta.insert(0, "video_id", "v")
            ps.append(f.stack(meta, j - lo))
        return float(np.mean(ps))


class M4Engine(Engine):
    name = "m4-ensemble-v1"
    lookahead_ticks = LOOKAHEAD
    default_threshold = THRESHOLD

    def __init__(self) -> None:
        torch.set_num_threads(int(os.environ.get("SNAPGUARD_M4_THREADS", "2")))
        folds = [int(x) for x in os.environ.get("SNAPGUARD_M4_FOLDS", "0,1,2,3,4").split(",") if x.strip()]
        self.folds = [FoldModels(k) for k in folds]
        self.pre_models = PrecursorModels(mj.BUNDLE / "models", threads=int(os.environ.get("SNAPGUARD_M4_THREADS", "2")))
        self.name = f"m4-ensemble-v1 (fold {','.join(map(str, folds))})"

    def new_session(self, info: SessionInfo) -> Session:
        return M4Session(self, info)


def create() -> Engine:
    return M4Engine()
