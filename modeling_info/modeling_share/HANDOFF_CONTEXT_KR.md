# SnapGuard v2.3-Asym 팀원 인수인계 및 전체 맥락 공유 가이드

> **최종 챔피언 모델**: **`SnapGuard v2.3-Asym`** (완전 무누수, `Lookahead B = 4.0s`, `2 FPS` 스트리밍)  
> **패키지 기준일**: 2026-12-18

---

## 1. 한눈에 보는 현재 상태 및 최종 성능

이 패키지(`modeling_share.zip`)에는 **SnapGuard v2.3-Asym**의 최종 학습 모델, 전처리·추출·학습·평가 코드, 정제 데이터셋·임베딩, 그리고 `v1.0 → v2.3`까지의 모든 실험·오류 분석 맥락이 100% 포함되어 있습니다.

| 핵심 지표 (5-Fold `StratifiedGroupKFold`, `video_id` 격리) | `v2.3-Asym` 실측 수치 | 비고 |
|---|---:|---|
| **Cleaned GT Fixed Online F1** (`OnlinePeakDetector`, `h=0.315`) | **0.5026** | 무누수 최초 `0.50+` 돌파 (`P 0.5455 / R 0.4660`, `TP=96, FP=80`) |
| **Worst-Fold F1 (최악 Fold 0)** | **0.4138** | 전 Fold `≥ 0.41` 안정권 |
| **5-Fold 표준편차 (Std)** | **0.0584** | Fold 간 편차 극소화 |
| **오경보율 (`FA/10min` / `zero_vid_fp`)** | **0.3379 / 20건** | 무점프스케어 `123`편 중 `107`편(`87.0%`) 오탐 `0`건 |
| **Original GT Fixed F1 (`high`-only)** | **0.4512 (`0.4619`)** | 정제 전 라벨 기준에서도 회귀 없음 |
| **CPU `threads=1` 1-Step 지연시간 (`Train–Serve Skew = 0.0000`)** | **Model 3.703 ms / E2E 19.465 ms** | 오디오 추출 `1.418 ms` 포함, `≤ 20.0 ms` 실시간 예산 통과 |

---

## 2. 왜 이 구조(`v2.3-Asym`)로 수렴했는가? (핵심 맥락 요약)

1. **누수 제거 (`v1.0 → v2.2-A`)**: 초기 `build_trainGPU_v2.py`에서 전체 영상 끝까지 참조하던 분위수 누수 3건(`silence_duration_sec`, `time_since_last_shock_peak`, `av_simultaneous_ratio`)을 모두 **과거 60초 `rolling(120).quantile().shift(1)`**로 교체했고, `OnlinePeakDetector`로 후처리 미래 참조도 0-스텝으로 잠갔습니다.
2. **HITL 라벨 정제 (`v2.0 → v2.1`)**: 상위 충돌 100건을 육안 검수([hitl_review_top100_labeled.csv](reports/hitl_review_top100_labeled.csv))하여 오기재 AI 라벨 `30`건 삭제 + 누락된 실제 점프스케어 `7`건 복원 + 하드네거티브 `27`개 구간을 구축해 [labels_v2_hitl_cleaned.json](data/labels_v2_hitl_cleaned.json)(`206`건)을 확정했습니다.
3. **비대칭 피처 라우팅 (`v2.2-Hybrid → v2.3-Asym`)**:
   - Stage 3에서 `[t-0.5s, t]` 인과 `50ms` 서브프레임 + `STFT-HPSS` (`hop=320, k=7`, 무클립 `log1p`) 오디오 피처 6D를 추출했습니다([extract_audio_refined_v23.py](src/extract_audio_refined_v23.py)).
   - **결정적 실험 결과**: 이 6D 오디오를 GBDT와 DL 양쪽에 모두 넣은 `v2.3-Unified`는 DL이 단기 오디오 스파이크에 과반응해 오류가 동조화(`F1 0.4634`)된 반면, **초단기 오디오 물리는 `103D` LightGBM(`v2.3`)이 전담하고, 장기 시공간 맥락(`49 steps = [t-20s..t+4s]`)은 `86D` `A2 M4_Final` BiGRU(HPSS 미투입)가 전담**한 **`v2.3-Asym`**이 최고 성능(`0.5026`)을 달성했습니다.

---

## 3. 폴더 및 파일 맵

- **`docs/` (필독 기술 문서 2종)**:
  1. `docs/v23_audio_unification_report.md` — **최종 `v2.3-Asym` 성능·커널 통합·CPU 레이턴시 보고서**
  2. `docs/SNAPGUARD_V22_MASTER_MODEL_REPORT.md` — **전체 데이터·피처 138종·아키텍처·오류 분석 마스터 보고서**
- **`outputs/` (최종 학습 완료 모델 아티팩트)**:
  - `outputs/v23_audio/gbdt_v23/lgbm_{ev,on}_fold0..4.txt`: `103D` Dual-Head LightGBM 5-Fold 부스터
  - `outputs/v22_step0/A2/m4f_models/fold0..4_best.pt`: `86D` Sigmoid Cross-Modal Gated `M4_Final` BiGRU 5-Fold 체크포인트
  - `outputs/v23_audio/v23_stacker_5fold.json`: Fold별 Platt 보정 파라미터 `(a, b)`, `14D` L2 로지스틱 스태커 가중치, `OnlinePeakDetector` 고정 임계값(`alpha=0.5, height=0.315, prom=0.08, dist=14`)
  - `outputs/v23_audio/oof_v23_best.parquet` & `v23_results.json`: 최종 284,081행 OOF 예측 및 전체 평가 결과
- **`data/` & `contracts/` & `reports/`**:
  - 250편 물리/시맨틱 CSV, `audio_refined_50ms_v23_hop320.parquet`, 정제/원본 라벨 JSON, `YAMNet`/`MobileNetV3` 임베딩(`.npz`), 5-Fold 분할(`fold_splits.json`), 인과 `Surprise 3D` 파케이(`surprise_fold0..4.parquet`), HITL 100건 검수 CSV
- **`src/`**: 리팩토링된 21개 핵심 파이프라인 모듈 (레거시 의존성 0건)

---

## 4. 압축 해제 후 바로 실행해보는 검증 명령어

```bash
# 패키지 루트(new_version/)에서 실행
pip install -r requirements_gpu.txt

# 1) v2.3 오디오 추출기 인과성(0.000000) & CPU threads=1 지연시간(<=1.9ms) 셀프테스트
python src/extract_audio_refined_v23.py --self-test

# 2) 저장된 v2.3-Asym 모델·데이터 일체 무결성 로드 확인
python -c "import json, lightgbm as lgb, pandas as pd, torch; from src.eval_events import load_base_timeline; from src.models.m4_final import M4FinalNet; df=load_base_timeline(); st=json.load(open('outputs/v23_audio/v23_stacker_5fold.json')); b=lgb.Booster(model_file='outputs/v23_audio/gbdt_v23/lgbm_ev_fold0.txt'); ck=torch.load('outputs/v22_step0/A2/m4f_models/fold0_best.pt', map_location='cpu', weights_only=True); m=M4FinalNet(**ck['config']).eval(); m.load_state_dict(ck['state_dict']); print('OK:', len(df), b.num_feature(), m.input_dim, st['model_version'])"

# 3) (선택) 전체 v2.3-Asym 학습 · Dual-GT 평가 · CPU 벤치마크 처음부터 재현
python src/run_v23_audio_unification.py
```
