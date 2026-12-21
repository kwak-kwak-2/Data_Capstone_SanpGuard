# SnapGuard v2.3-Asym 크롬 확장 연동 패키지

크롬 확장 프로그램 로컬 판정 서버(`127.0.0.1`)에 `SnapGuard v2.3-Asym` 모델을 바로 붙일 수 있도록 구성한 독립 배포 패키지입니다.

## 1. 패키지 구성 파일

| 경로 | 설명 |
|---|---|
| `gbdt_v23/lgbm_ev_fold{0..4}.txt` | 103차원 Dual-Head LightGBM Event 모델 (5-Fold) |
| `gbdt_v23/lgbm_on_fold{0..4}.txt` | 103차원 Dual-Head LightGBM Onset 모델 (5-Fold) |
| `gbdt_v23/oof_gbdt_v23.parquet` | LightGBM 5-Fold OOF 예측 결과 (대조용) |
| `m4f_models/fold{0..4}_best.pt` | 86차원 `A2 M4_Final` Gated BiGRU 체크포인트 (5-Fold) |
| `m4_final.py` | `M4FinalNet` PyTorch 모델 정의 |
| `preprocessors/fold{0..4}_preprocessors.pkl` | Fold별 `FoldPreprocessor`, `causal_scaler`, `surprise_scaler`, `a2_semantic_scaler`, `YAMNet/MNv3 StandardScaler + PCA(16)` 및 컬럼 순서 리스트 |
| `preprocessors/lgbm_init_logits.json` | Fold별 LightGBM `init_score` 초기 로짓값 (`ev_init_logit`, `on_init_logit`) |
| `v23_stacker_5fold.json` | Fold별 Platt Scaling `(a, b)`, 14차원 L2 Stacker (`scaler_mean`, `scaler_scale`, `coef`, `intercept`), `OnlinePeakDetector` 고정 임계값(`alpha=0.5, height=0.315, distance=14, prominence=0.08`) |
| `v23_results.json` | `v2.3-Asym` 공식 평가 메트릭 요약 |
| `oof_v23_best.parquet` | `v2.3-Asym` 최종 5-Fold OOF 예측 결과 (대조용) |
| `infer_v23_asym.py` | 독립 실행 가능한 실시간/배치 추론 클래스 (`SnapGuardV23AsymPredictor`, `OnlinePeakDetector`) |

## 2. 중요 추론 규칙 (주의사항)

1. **LightGBM 초기 로짓 합산 필수**:
   `lgbm_ev_fold{k}.txt` / `lgbm_on_fold{k}.txt`는 `init_score`를 사용해 학습되었으므로, 추론 시 반드시 `lgbm_init_logits.json`의 초기 로짓값을 더한 뒤 시그모이드를 취해야 합니다.
   ```python
   p_ev = sigmoid(booster_ev.predict(X_103d) + ev_init_logit)
   p_on = sigmoid(booster_on.predict(X_103d) + on_init_logit)
   ```
2. **비대칭 피처 라우팅 (`103D` vs `86D`)**:
   - `LightGBM` (`103D`): `50ms/HPSS` 오디오 6D + `PCA(16)` + `Surprise` 롤링 포함 `103D` 벡터 사용.
   - `A2 M4_Final BiGRU` (`86D`): `50ms/HPSS` 오디오 6D를 **제외**한 `86D` (`43D Audio + 33D Video + 10D Cross`) 49스텝 시퀀스(`[t-40 .. t+8]`, 과거 20초 + 선행 버퍼 4초) 사용.
3. **사전 검증 실행**:
   ```bash
   python infer_v23_asym.py --self-test
   ```
