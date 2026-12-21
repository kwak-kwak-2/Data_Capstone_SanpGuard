# SnapGuard v2.2-Hybrid (`Hybrid_Core`) 마스터 기술 명세 및 심층 분석 보고서

> **문서 버전**: SnapGuard v2.2-Hybrid Master Technical Report (Ground-Truth Introspection Edition)  
> **작성 기준일**: 2026-12-05  
> **단일 진실 공급원 (SSOT)**: [master_model_facts.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v22_hybrid/master_model_facts.json) ([inspect_v22_master_facts.py](file:///e:/Data_analyze_jump_scare/new_version/src/inspect_v22_master_facts.py)를 통해 실제 디스크 체크포인트·부스터·OOF 파케이에서 직접 추출)  
> **검증 프로토콜**: 5-Fold `StratifiedGroupKFold` (`video_id` 단위 완전 격리), 100% 전체 길이 영상 스트리밍 평가(`284,081` 프레임, `39.46`시간), Zero-Storage 준수(임시 미디어 파일 `0`개).

---

## 1. Executive Summary (한눈에 보는 SnapGuard v2.2-Hybrid 핵심 요약)

### 1.1 시스템 목적 및 실시간 스트리밍 완충(HCI Cushioning) 패러다임
**SnapGuard**는 공포 영화·단편 호러 스트리밍 시청 중 발생하는 갑작스러운 시청각 타격(Jump Scare)으로부터 시청자의 심혈관·청각적 충격을 완화하기 위해 설계된 **실시간 멀티모달 이벤트 탐지 및 사전 완충 시스템**입니다.

순수 과거 프레임(`B = 0.0s`)만으로는 타격 직전까지 아무런 전조가 없는 기습형(Zero-Precursor) 점프스케어와 단순 효과음 페이크(Fake-out)를 원천적으로 구분하기 어렵습니다. 이에 SnapGuard v2.2는 미디어 플레이어의 입력 디코딩 헤드를 실제 화면 재생 시점 `t`보다 **`B = 4.0초` (`2 FPS` 기준 `8 steps`) 앞서 읽는 유계 선행 버퍼(Bounded Lookahead Buffer)** 아키텍처를 채택합니다. 재생 시점 `t` 기준으로 `[t - 20.0s, t + 4.0s]` 범위 내의 유계 시공간 문맥을 `19.38 ms` 이내(스텝 예산 `500 ms`의 `3.9%`)에 추론하여 피크가 확정되면, 실제 충격이 시청자에게 도달하기 전에 **4단계 다중 모달 HCI 완충 액션**을 순차 발동합니다:
1. **사전 시각 배지 알림 (`t_scare - 2.0s`)**: 화면 모서리에 비침습적 미세 경고 인디케이터 점등.
2. **적응형 오디오 더킹 및 고주파 리미팅 (`t_scare - 1.0s ~ +1.5s`)**: 비명·타격음 대역(`2~6 kHz` 및 서브베이스)의 급격한 음압 상승(Crest Surge)을 부드럽게 압축.
3. **주변부 비네팅 디밍 (`t_scare - 0.5s ~ +1.0s`)**: 급격한 명암 반전(Flash/Strobe) 및 괴물 클로즈업의 시각적 자극 감쇠.
4. **충격 후 복원 (`t_scare + 2.0s`)**: 원래 음량 및 밝기로 지수적 페이드인 복귀 및 `7.0초`(`14 steps`) 재발동 쿨다운 유지.

### 1.2 최종 챔피언 모델 요약: `SnapGuard v2.2-Hybrid` (`Hybrid_Core`, 14D)
수차례의 누수 감사, 아키텍처 프루닝, 인간 참여형(HITL) 라벨 정제, 인과 대체(Causal Replacement), 50ms/HPSS 초단기 오디오 추출 및 하이브리드 교차 스태킹을 거쳐 확정된 최종 챔피언은 **`Hybrid_Core` (14D 단일 L2 로지스틱 스태커)**입니다.
- **교차 모달·교차 패밀리 비대칭 결합**:
  - **트리 분기 (`v2.2-B` LightGBM, `104D`, Event + Onset 2헤드)**: `50ms` 서브프레임 파고율·어택 기울기·미세 정적 드롭 및 `STFT-HPSS` 화성/타악 분리 오디오(`6D`)의 극단적 비선형 서지(왜도 `+5.44`)를 스케일 불변 트리 분기로 포착합니다.
  - **신경망 분기 (`A2` `M4_Final` BiGRU, `86D`, Event + Onset 2헤드)**: 무누수 인과 `CausalSurpriseGRU` (`3D`)와 **시그모이드 크로스모달 게이팅(Sigmoid Cross-Modal Gating)**이 결합된 49-스텝(`[t-40 .. t+8]`) 2-Layer BiGRU로, 비로그 왜도가 큰 `50ms/HPSS` 피처를 의도적으로 배제하여 게이트 포화를 방지하고 시공간 맥락과 급침입/노출 대조(`Track 1`)를 안정적으로 인코딩합니다.
  - **보정 및 경량 스태킹**: Fold 내부에서만 적합된 **Platt Scaling**으로 4개 스트림의 확률 눈금을 정렬(`ECE 0.02946 → 0.00027`)한 뒤, **14차원 단일 L2 로지스틱 회귀**와 미래 참조 0-스텝 **`OnlinePeakDetector`**(`alpha=0.5, height=0.300, prominence=0.08, distance=14`)로 최종 경보를 확정합니다.

### 1.3 마스터 성과 스코어카드: `v1.0` (초기 누수 기준선) vs. `v2.2-Hybrid` (최종 무누수 챔피언)

| 핵심 평가 지표 (KPI) | 목표 게이트 | `v1.0` 기준선 (`full_6`, 97D 2단 스태커) | `v2.2-Hybrid` (`Hybrid_Core`, 14D) | 변화량 및 엔지니어링 의의 |
|---|:---:|---:|---:|---|
| **미래 데이터/분위수 누수** | **0건** | 3개 전체영상 분위수 누수 + Fold-0 단일 내보내기 편향 | **완전 무누수 (0건)** | `build_trainGPU_v2.py` 미래 분위수 3건 과거 60s `shift(1)` 대체 완료 |
| **Overall Event F1 (Cleaned GT, Nested / Fixed)** | 최대화 | *(미정제 GT 0.4978 — Fold 붕괴 동반)* | **0.4948 / 0.4961** | 완전 무누수 상태에서 `TP=96, FP=85, FN=110` (`P=0.5304, R=0.4660`) |
| **Overall Event F1 (Original GT, 전체 / `high`-only)** | 무회귀 | 0.4978 / 0.5086 *(누수 포함)* | **0.4488 / 0.4599** | 오기재 라벨 30건이 포함된 구 GT에서도 `Precision 0.5083` 유지 |
| **Worst-Fold Event F1 (최악 Fold 하한)** | **`≥ 0.380`** | 0.2647 (Fold 0 붕괴) | **0.3860** (PASS) | 최악 Fold 성능 **`+0.1213` (`+45.8%`) 수직 상승** |
| **5-Fold 표준편차 (Fold Std)** | **`≤ 0.095`** | 0.1463 (`Gap 0.3875`) | **0.0744** (PASS) | Fold 간 성능 분산 **`-49.1%` 축소** (`Gap 0.2093`) |
| **전체 오경보율 (`FA/10min`, Nested / Fixed)** | **`≤ 0.500`** | 0.4731 | **0.3633 / 0.3591** (PASS) | 시간당 오경보 `2.15회` 수준으로 **`-24.1%` 감축** |
| **Fold 1 오경보율 (`Fold 1 FA/10min`)** | **`≤ 0.550`** | 0.9624 (오탐 폭발) | **0.3062** (PASS) | 고난도 Fold 1 오경보율 **`-68.2%` 억제** |
| **무점프스케어 영상 오탐 (`zero_vid_fp`)** | `≤ 18` (도전) | 32건 (110편 기준) | **23건** (123편 중 18편) | 구 기준 대비 `-28.1%` 감축 (`105/123`편[`85.4%`] 오탐 **0건**) |
| **임계값 안정성 (`height` Max − Min)** | **`≤ 0.030`** | 0.150 (Fold별 출렁임) | **0.000** (PASS) | 5개 전 Fold 최적 임계값 **`height = 0.300` 단일 수렴** |
| **확률 보정 오차 (Platt 평균 ECE)** | 최소화 | 미보정 (`~0.0475`) | **0.00027** (PASS) | 보정 전 `0.02946` 대비 **109배 정밀 보정** (`Brier 0.00312`) |
| **CPU `threads=1` 순수 모델 지연시간** | **`≤ 4.9 ms`** | 11.600 ms | **3.676 ms** (PASS) | 1-스텝 추론 연산량 **`-68.3%` 경량화** (PyTorch Eager 기준) |
| **CPU `threads=1` 전체 E2E 지연시간** | **`≤ 20.0 ms`** | 35.090 ms | **19.376 ms** (PASS) | 고속 STFT-HPSS(`1.357 ms`) 기준 실시간 예산 통과 (`-44.8%`) |

---

## 2. 데이터셋 · 라벨 정제 · 무누수 분할 명세 (Data, Labels & Zero-Leakage Protocol)

### 2.1 코퍼스 물리 스펙 및 테이블 구성
- **대상 영상 코퍼스**: 서구권 크리처·초자연 단편 호러 영화 **`250`편** (`ALTER`, `Crypt TV`, `Featured Creature`, `Screamfest`, `Bloody Cuts` 등 다채널 단편).
- **시간 해상도 및 규모**: `2.0 FPS` (`0.5초` 등간격 타임스탬프 그리드), 총 **`284,081` 프레임**, 누적 평가 재생 시간 **`142,040.5초` (`39.4557`시간)**.
- **디스크 원천 데이터 자산 (100% Zero-Storage)**:
  1. [trainGPU_v2.csv](file:///e:/Data_analyze_jump_scare/new_version/data/trainGPU_v2.csv): `284,081행 × 48열` (오디오·비디오·크로스모달 기본 물리 신호 43D + 메타·타깃 열).
  2. [trainGPU_v2_semantic.csv](file:///e:/Data_analyze_jump_scare/new_version/data/trainGPU_v2_semantic.csv): `284,081행 × 70열` (온라인 경량 백본 `Silero VAD`, `YAMNet`, `MobileNetV3-Small`, Haar 얼굴, 광류 방사 발산, 샷 컷 등 22D 시맨틱 신호 포함).
  3. `data/embeddings/{yamnet_emb,mnv3_emb}.npz`: 프레임 정렬된 원시 임베딩 저장소(Fold 내부 무누수 `PCA(16)` 적합용).
  4. [audio_refined_50ms.parquet](file:///e:/Data_analyze_jump_scare/new_version/data/audio_refined_50ms.parquet): Stage 3에서 오디오 스트림만 일시 추출 후 즉시 파기하여 생성한 **`284,081행 × 8열`** (`video_id`, `timestamp_sec` + `6D` 50ms 서브프레임·STFT-HPSS 피처). 전체 `250`편 중 **`248`편(`99.2%`) 추출 성공**, 현재 원본 비공개·삭제된 `2`편(`yt_G0h3fvgtGWc`, `yt_kSVWcmd8pdI`)만 `0.0` 안전 패딩 처리되었으며 디스크 내 임시 미디어 파일(`.mp4`, `.wav`, `.part`) 잔존 수는 **`0`개**입니다.

### 2.2 Ground-Truth 라벨 진화: `labels_ai_250.json` → HITL Top-100 → `labels_v2_hitl_cleaned.json`
초기 AI 합의 라벨([labels_ai_250.json](file:///e:/Data_analyze_jump_scare/new_version/data/labels_ai_250.json))과 모델 예측 간 상위 충돌 구간 **100건**([hitl_review_top100_labeled.csv](file:///e:/Data_analyze_jump_scare/new_version/reports/hitl_review_top100_labeled.csv))을 Zero-Storage 웹 리뷰어([hitl_reviewer_app.py](file:///e:/Data_analyze_jump_scare/new_version/src/hitl_reviewer_app.py))로 전수 육안 검수하여 정제 라벨([labels_v2_hitl_cleaned.json](file:///e:/Data_analyze_jump_scare/new_version/data/labels_v2_hitl_cleaned.json))을 구축했습니다.

| 검수 카테고리 (`hitl_review_top100.csv`) | 검수 건수 | `false_label` (AI 오기재 삭제) | `true_scare` (실제 점프스케어 확정) | `hard_neg` (유사 충격 비점프스케어) | `uncertain` (경계 모호) | 핵심 발견 |
|---|---:|---:|---:|---:|---:|---|
| **`FN_HIGH`** (`high` 라벨이나 모델이 낮게 예측한 미탐) | 45 | **25 (55.6%)** | 10 | 8 | 2 | 모델이 놓친 줄 알았던 상위 FN의 **과반수(55.6%)가 AI 오기재 거짓 라벨**이었음 |
| **`FP_ZERO_VID`** (무점프스케어 영상 내 모델 고확률 피크) | 25 | 6 | **5 (20.0%)** | **11 (44.0%)** | 3 | Zero-JS로 분류됐던 영상에서도 미기재 실제 점프스케어 5건 발굴 |
| **`FP_STANDARD`** (일반 영상 내 모델 고확률 오탐) | 20 | 4 | **11 (55.0%)** | 4 | 1 | 고확률 FP의 절반 이상이 실제로는 누락된 진짜 점프스케어였음 |
| **`BOUNDARY_UNCERTAIN`** (경계/중간 신뢰도 충돌) | 10 | 5 | 1 | 4 | 0 | 전조 긴장감만 있고 타격이 없는 구간 9건 정리 |
| **합계 (Total)** | **100** | **40** *(기존 AI 마크 30건 삭제)* | **27** *(신규 마크 7건 복원)* | **27** *(HN 구간 27개 등록)* | **6** | **정제 전 `229`건 → 정제 후 `206`건 (`-30 + 7 = -23`건)** |

- **정제 전 (`Original GT`, `labels_ai_250.json`)**: 총 **`229`건** (`high=193`, `medium=36`), 점프스케어 보유 영상 `140`편 / 무점프스케어(`Zero-JS`) 영상 `110`편, 이벤트 양성 프레임 `1,145`개(`0.403%`, 온셋 주변 `[-1.0s, +1.0s]` 5프레임), 온셋 프레임 `229`개(`0.081%`).
- **정제 후 (`Cleaned GT`, `labels_v2_hitl_cleaned.json`)**: 총 **`206`건** (`high=164`, `medium=35`, `human_recovered=7`), 점프스케어 보유 영상 **`127`편** / 무점프스케어(`Zero-JS`) 영상 **`123`편**, 이벤트 양성 프레임 **`1,030`개(`0.363%`)**, 온셋 프레임 **`206`개(`0.073%`)**, 학습 전용 하드네거티브 구간 `27`개, 모호(`uncertain`) 기록 `6`개.

### 2.3 5-Fold 무누수 교차검증 분할 명세 ([fold_splits.json](file:///e:/Data_analyze_jump_scare/new_version/contracts/fold_splits.json))
모든 분할은 `video_id`를 그룹으로 묶어 동일 영화의 프레임이 학습과 검증에 절대 동시에 등장하지 않도록 격리(`50`편 × `5` Folds = `250`편)했습니다.

| Fold | 영상 수 | JS 영상 수 (Orig / Clean) | Zero-JS 영상 수 (Orig / Clean) | 프레임 수 (`2 FPS`) | 재생 시간 (`hr`) | GT 이벤트 수 (Orig / Clean) | 양성 이벤트 프레임 수 (Orig / Clean) | 양성 프레임 비율 (Orig / Clean) |
|:---:|---:|:---:|:---:|---:|---:|:---:|:---:|:---:|
| **Fold 0** | 50 | 28 / 22 | 22 / 28 | 62,196 | 8.638 | 40 / 30 | 200 / 150 | 0.322% / 0.241% |
| **Fold 1** | 50 | 28 / 28 | 22 / 22 | 54,863 | 7.620 | 49 / 47 | 245 / 235 | 0.447% / 0.428% |
| **Fold 2** | 50 | 28 / 27 | 22 / 23 | 55,392 | 7.693 | 50 / 47 | 250 / 235 | 0.451% / 0.424% |
| **Fold 3** | 50 | 28 / 27 | 22 / 23 | 56,190 | 7.804 | 48 / 46 | 240 / 230 | 0.427% / 0.409% |
| **Fold 4** | 50 | 28 / 23 | 22 / 27 | 55,440 | 7.700 | 42 / 36 | 210 / 180 | 0.379% / 0.325% |
| **전체 합계** | **250** | **140 / 127** | **110 / 123** | **284,081** | **39.456** | **229 / 206** | **1,145 / 1,030** | **0.403% / 0.363%** |

> [!NOTE]
> **Fold 0이 역사적으로 가장 어려웠던 구조적 이유**: Fold 0은 평균 영상 길이가 가장 길면서(`8.638시간`, `62,196` 프레임) HITL 정제 과정에서 오기재 AI 라벨 10건(`40 → 30`건)이 제거되어 실제 양성 밀도가 전체 최저인 **`0.241%`**(다른 Fold의 절반 수준)이고 Zero-JS 영상이 **`28`편(`56%`)**에 달하는 가장 가혹한 저밀도 테스트베드입니다.

### 2.4 엄격한 무누수(Zero-Leakage) 보장 및 미래 분위수 누수 영구 수정 내역
1. **전체 영상 분위수 미래 누수 3건 적발 및 과거 60초 인과 대체 (`v2.2-A` 감사)**:
   - 기존 `src/build_trainGPU_v2.py` 정밀 코드 감사에서 전체 영화 끝까지의 배열에 `np.nanpercentile` / `np.nanquantile`을 호출하던 은밀한 미래 누수 3건을 적발했습니다:
     - `silence_duration_sec` (`L94`): 전체 영상 `rms` 하위 25% 분위수(`np.nanpercentile(rms, 25)`) 참조 → **과거 60초(`120 steps`) `rolling(120, min_periods=10).quantile(0.25).shift(1)`** 인과 임계값으로 대체.
     - `time_since_last_shock_peak` (`L110`): 전체 영상 `rms_surge`·`visual_shock` 상위 10% 분위수(`q90`) 참조(인과 대체본과 상관계수 `0.359`, 평균 절대 오차 `11.23초` 괴리 확인) → **과거 60초 `rolling(120, min_periods=10).quantile(0.90).shift(1)`** 인과 피크 경과 시간으로 대체.
     - `av_simultaneous_ratio` (`L163-164`): 전체 영상 `q90` 동시 충격 비율 → **과거 60초 `shift(1)` 동시 충격 비율**로 대체.
2. **Fold-내부 전처리·학습·보정·후처리 완전 격리**:
   - `RobustScaler` / `StandardScaler`, `YAMNet/MNv3 PCA(16)`, `CausalSurpriseGRU`, LightGBM 조기종료(`split_internal_train_val`, `15%` 그룹 분리), Mild HN 가중치(`allowed_hn_vids`를 `fold != k` 학습 영상으로만 제한하여 검증 영상의 HN 마킹 정보 유출 원천 차단), Platt 보정 파라미터 `(a, b)`, L2 스태커 정규화 상수 `C` 내부 CV, 그리고 후처리 피크 탐색 그리드(`tune_postprocess_nested_cv`, `objective="worst_fold"`)까지 **모든 적합 연산이 100% `fold != k` 내부에서만 수행**됩니다.
3. **스트리밍 평가 및 유계 수용장 검증**:
   - 검증 Fold의 영상은 양성 주변만 자르지 않고 **처음부터 끝까지 100% 전체 프레임**에 대해 평가합니다.
   - 이벤트 매칭은 예측 피크가 실제 온셋 기준 **`[t_scare - 1.5s, t_scare + 2.0s]`** 이내에 들어올 때만 1:1 그리디 매칭(`match_events_single_video`)으로 TP를 인정하며, 중복 경보나 범위 밖 경보는 모두 가차 없이 FP로 집계합니다.

---

## 3. 투입 피처 전수 명세서 (Complete Feature Inventory & Model-to-Feature Routing)

`SnapGuard v2.2-Hybrid` 파이프라인 전체에서 활용되는 신호는 **원시·파생 입력 신호 138종**과 **2단계 메타 스태킹 피처 14종**으로 구성됩니다. 가장 핵심적인 설계 원칙은 **비대칭 피처 라우팅(Asymmetric Feature Routing)**으로, 모델 패밀리(트리 vs 신경망)의 수학적 강점과 취약점에 맞춰 입력 피처를 엄격히 분리 투입합니다.

### 3.1 모델별 피처 라우팅 요약 매트릭스 (Feature Routing Matrix)

| 피처 카테고리 | 세부 피처 구성 (정확한 컬럼명) | 차원 수 | `CausalSurpriseGRU` (`30D`) | `v2.2-B` GBDT (`104D`) | `A2` `M4_Final` BiGRU (`86D`) | `Hybrid_Core` L2 (`14D`) | 전처리 및 인과/버퍼 범위 |
|---|---|:---:|:---:|:---:|:---:|:---:|---|
| **1. 물리 오디오 기본 & 대조** | `rms`, `rms_surge`, `rms_deriv`, `attack_accel`, `sub_bass_ratio`, `hf_scream`, `spectral_flux`, `centroid_slope`, `contrast_rms` (공통 9D) + `spectral_flatness`, `silence_duration_sec`*(인과60s)*, `contrast_hf` (`Surprise`+`DL` 3D) + `bass_punch`, `hf_ratio`, `ewma_diff_rms`, `centroid_riser_3s`, `centroid_riser_5s`, `sub_bass_sustained_3s`, `pre_rms_mean_3s` (`Surprise` 전용 7D) | 19D | **19D** | **9D** | **12D** *(Audio 분기)* | - | `t` 이하 순수 인과; 왜도 컬럼 `log1p` 후 Fold-Train `RobustScaler` + `[-5, +5]` 클립 |
| **2. 물리 비디오 기본 & 대조** | `visual_shock`, `abs_darkness_deriv`, `flow_deriv`, `darkness`, `contrast_vshock` (공통 5D) + `ewma_diff_flow` (`Surprise`+`DL` 1D) + `flow_mag`, `darkness_deriv`, `abs_flow_deriv`, `pre_vshock_mean_3s`, `pre_darkness_mean_3s` (`Surprise` 전용 5D) | 11D | **11D** | **5D** | **6D** *(Video 분기)* | `ctx_visual_shock` *(1D)* | `t` 이하 순수 인과 (`160×90` 광류·명암); Fold-Train `RobustScaler` |
| **3. 크로스모달 물리 & 위치** | `time_since_last_shock_peak`*(인과60s)*, `av_flash_scream` (공통 2D) + `av_shock_prod`, `av_simultaneous_ratio`*(인과60s)*, `av_corr_5s`, `is_intro_15s`, `is_outro_20s` (`DL` 전용 5D) | 7D | - | **2D** | **7D** *(Cross 분기)* | - | 과거 60초 `shift(1)` 인과 대체 적용 완료 |
| **4. 유계 과거/미래 충격 롤링** | 5개 핵심 충격(`rms_surge`, `hf_scream`, `visual_shock`, `abs_darkness_deriv`, `av_flash_scream`) × (`_past6_max`, `_fut3_max`, `_fut3max_minus_past6`) | 15D | - | **15D** | - *(BiGRU가 시퀀스 직접 학습)* | - | 과거 `3.0s`(`6 steps`) 및 유계 미래 `1.5s`(`eff_h=3 steps ≤ B`) 최대값·차분 |
| **5. 온라인 오디오 시맨틱** | `vad_speech_prob`, `yamnet_{speech,scream,music,silence,explosion}` (공통 6D) + `time_since_last_speech_sec`, `yamnet_{whisper,breathing,heartbeat,footsteps,door,creak,growl_groan}` (`DL` Audio 8D) + `jcut_aud_{drop,surge}_before_cut` (공통 2D: `DL` Cross) + `yamnet_{scream,explosion,silence}_{fut3_max,fut3max_minus_past6}` (`GBDT` 전용 6D) | 22D | - | **14D** | **14D** *(Audio 12D + Cross 2D)* | `ctx_yamnet_music` *(1D)* | 경량 `Silero VAD` + `YAMNet` 온라인 추론 및 `1.5s` 유계 미래 시맨틱 급등량 |
| **6. 온라인 비디오 시맨틱** | `flow_radial_div`, `is_shot_cut`, `shot_duration_sec`, `max_face_area_ratio` (공통 4D) + `num_faces`, `face_center_offset` (`DL` Video 2D) + `max_face_area_ratio_delta`, `is_shot_cut_fut3max` (`GBDT` 전용 2D) | 8D | - | **6D** | **6D** *(Video 분기)* | - | 방사형 줌인/돌진 발산도, 샷 컷 전환, Haar 정면 얼굴 비율 |
| **7. Track 1 급침입 vs 노출** | `mnv3_drift_5s`, `vis_novelty_burst_ratio`, `face_exposure_5s`, `mnv3_novelty_1s` | 4D | - | **4D** | **4D** *(Video 분기)* | **2D** *(`burst_ratio`, `face_exp_5s`)* | 100% 과거 인과(`shift(1)`, 비인과 차이 `0.000000` 검증 완료) |
| **8. Stage 3 `50ms/HPSS` 오디오** | `sub50_crest_factor`, `sub50_attack_slope_max`, `sub50_micro_silence_drop`, `hpss_perc_surge`, `hpss_harm_hf_surge`, `hpss_harm_to_perc_ratio` | 6D | - | **6D** | **0D (완전 배제)** | - *(16D 실험 후 배제)* | `[t-0.5s, t]` 인과 청크 내 50ms 10-서브프레임 + STFT 중앙값 필터 HPSS; **DL 포화 방지를 위해 GBDT에만 투입** |
| **9. Fold-내부 `PCA(16)` 임베딩** | `yamnet_pca_0..15` (16D), `mnv3_pca_0..15` (16D) + `yamnet_pca_shift_contrast`, `mnv3_pca_shift_contrast` (`GBDT` 전용 2D) | 34D | - | **34D** | **32D** *(Audio 16D + Video 16D)* | - | `fold != k` 학습 임베딩에서만 `StandardScaler → PCA(16)` 적합 |
| **10. 인과 자기지도 `Surprise`** | `surprise_aud`, `surprise_vis`, `surprise_joint` (공통 3D) + 각 스트림의 `_past6_max`, `_fut3max_minus_past6` (`GBDT` 전용 6D) | 9D *(출력)* | *(출력 생성기)* | **9D** | **3D** *(Aud 1 + Vid 1 + Cross 1)* | - | 직전 `10.0s`(`20 steps`) 문맥 기반 다음 스텝 물리 벡터 L1 예측 오차 |
| **11. `Hybrid_Core` 메타 피처** | 보정 로짓 4D + 과거 60s/10s 롤링 확률 대조 4D + 교차곱 2D + Track 1/컨텍스트 4D | 14D | - | - | - | **14D** | `fold != k` `StandardScaler` 적합 후 단일 L2 로지스틱 회귀 투입 |
| **총 투입 차원 합계** | — | — | **30D 입력 → 3D 출력** | **104D** | **86D** *(43+33+10)* | **14D** | — |

### 3.2 Stage 3 신규 `50ms` 서브프레임 + `STFT-HPSS` 6D 오디오 피처의 수학적 정의 ([extract_audio_refined_50ms.py](file:///e:/Data_analyze_jump_scare/new_version/src/extract_audio_refined_50ms.py))
기존 `0.5초`(`500ms`) 평균 RMS 창에서 희석되던 수십 밀리초 단위의 날카로운 타격음(Stinger)과 비명(Harmonic Scream)을 분리하기 위해, 엄격히 과거 인과 청크 `[t - 0.5s, t]`(화성/타악 배경 대조용 버퍼 `[t - 1.0s, t]`, `16 kHz` 모노)에서 계산하는 6차원 물리 피처입니다:
1. `sub50_crest_factor`: 현재 `0.5s` 구간을 10개의 `50ms` 서브프레임(`800 samples`)으로 분할했을 때 최대 서브프레임 RMS 대비 전체 `0.5s` 평균 RMS 비율(`max(rms_50ms) / (rms_500ms + ε)`). 순간 타격의 첨예도를 측정합니다.
2. `sub50_attack_slope_max`: 연속된 `50ms` 서브프레임 간 양(+)의 로그 에너지 상승 기울기 최댓값(`max_i [log(E_{i} + ε) - log(E_{i-1} + ε)]`). 완만한 볼륨 페이드인과 즉각적인 쾅(Bang) 어택을 구분합니다.
3. `sub50_micro_silence_drop`: 피크 서브프레임 직전 서브프레임들의 최소 에너지 하락폭. 공포 영화 음향 편집 특유의 **"타격 직전 50~150ms 미세 정적(Micro-Silence Vacuum)"** 현상을 포착합니다.
4. `hpss_perc_surge`: `n_fft=256` STFT 진폭 스펙트로그램에서 주파수 축 중앙값 필터로 분리한 **타악(Percussive) 성분**의 직전 배경 대비 급등 배율(상한 `100.0` 클립). 문 쾅 닫힘·폭발·타격 스팅어에 반응합니다.
5. `hpss_harm_hf_surge`: 시간 축 중앙값 필터로 분리한 **화성(Harmonic) 성분 중 고주파(`2.0 ~ 6.5 kHz`) 대역**의 직전 배경 대비 급등 배율(상한 `100.0` 클립). 인간 비명·현악기 불협화음(Screech/Violin Stinger)을 타악 소음과 분리해 포착하며, LightGBM Event Gain **전체 5위(`4.164%`)**를 기록했습니다.
6. `hpss_harm_to_perc_ratio`: 현재 구간 내 고주파 화성 에너지 대 타악 에너지 로그 비율. 단순 사물 충격음(생활 소음 FP)과 비명 동반 점프스케어를 감별합니다.

---

## 4. 전체 모델 아키텍처 및 실시간 추론 파이프라인 (System Architecture & Inference Flow)

### 4.1 End-to-End 실시간 스트리밍 추론 아키텍처 다이어그램

```text
  [실시간 미디어 디코딩 헤드: t + 4.0s (Lookahead B = 8 steps @ 2 FPS)]       [시청자 재생 헤드: t]
  ─────────────────────────────────────────────────────────────────────────────────────────────
         │
         ▼  (1-Step 온라인 추출: 백본 14.20ms + 고속 STFT-HPSS 1.357ms + PCA/대조/Track1 0.144ms)
  ┌───────────────────────────────────────────────────────────────────────────────────────────┐
  │ 온라인 피처 버스 (2 FPS 그리드, 미래 분위수 누수 0건, 과거 60s shift(1) 인과 정규화)            │
  │  • 기본 물리 30D + 인과 대체 3D  • 온라인 시맨틱 22D  • PCA16 32D  • Track1 4D  • HPSS 6D   │
  └───────────────────┬───────────────────────────────────┬───────────────────────────────────┘
                      │ (순수 과거 [t-10.0s .. t], 20 steps) │
                      ▼                                   │
        ┌───────────────────────────┐                     │
        │   CausalSurpriseGRU       │ (30D → 64H 1-Layer 단방향 GRU → 30D L1 예측오차)
        │  20,382 params | 0.110 ms │ ──► [surprise_aud, surprise_vis, surprise_joint] (3D)
        └─────────────┬─────────────┘                     │
                      └─────────────────┬─────────────────┘
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼ (분할 라우팅 1: 트리 물리·HPSS 분기)                     ▼ (분할 라우팅 2: 시공간 신경망 분기 — HPSS 배제!)
  ┌───────────────────────────────────────┐               ┌───────────────────────────────────────────┐
  │  v2.2-B LightGBM (104D 입력)           │               │  A2 M4_Final Gated BiGRU (86D × 49 steps) │
  │  • 물리/롤링 31D + 시맨틱/컷 20D        │               │  • 수용장: [t-40 .. t] 순방향 + [t+8 .. t] │
  │  • Track1 4D + Stage3 50ms/HPSS 6D    │               │  • 투영: Aud(43→48), Vid(33→32), Crs(10→24)│
  │  • PCA16+shift 34D + Surprise 9D      │               │  • Sigmoid Cross-Modal Gating (A⇄V 상호제어)│
  │  • Focal(γ=2.0) + Mild HN(w=1.5)      │               │  • Fwd 2L-GRU(64)+Attn ∥ Bwd 2L-GRU(64)+Max│
  │  ├─ Event Head (평균 270.8 트리의 앙상블)│               │  • Fusion: 360D → 128D → 64D → Dual Heads │
  │  └─ Onset Head (평균 167.4 트리의 앙상블)│               │  • 182,782 infer params | 3.452 ms (CPU1) │
  │     합산 0.103 ms (CPU threads=1)      │               └───────────┬───────────────────┬───────────┘
  └─────────┬───────────────────┬─────────┘                           │                   │
            │ p_m4_full         │ p_lgbm_onset                        │ p_m4f_event       │ p_m4f_onset
            ▼                   ▼                                     ▼                   ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────────┐
  │  Fold-내부 Platt 확률 캘리브레이션 (σ(a · logit(p) + b), ECE 0.02946 → 0.00027)            │
  └─────────────────────────────────────────┬─────────────────────────────────────────────────┘
                                            ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────────┐
  │  Hybrid_Core 14D 단일 L2 로지스틱 스태커 (0.010 ms, 절편 -8.1166)                           │
  │  • 보정 로짓 4D + 과거 60s p25 / 10s med 대조 4D + 교차곱 2D + Suddenness 2D + 컨텍스트 2D  │
  └─────────────────────────────────────────┬─────────────────────────────────────────────────┘
                                            ▼
  ┌───────────────────────────────────────────────────────────────────────────────────────────┐
  │  인과 스트리밍 후처리: EMA(α = 0.5) ──► OnlinePeakDetector (미래 참조 0-step, 0.5s 확인)    │
  │  • 고정 운용점: height = 0.300 (전 Fold 편차 0.000), prominence = 0.08, distance = 14 (7s) │
  └─────────────────────────────────────────┬─────────────────────────────────────────────────┘
                                            ▼
             [4단계 다중 모달 HCI 점프스케어 완충 발동 (사전 배지 · 오디오 더킹 · 비네팅 디밍)]
```

### 4.2 핵심 서브모델별 정밀 아키텍처 및 실측 파라미터 명세

#### (1) 순수 인과 문맥 예측기: `CausalSurpriseGRU` ([surprise.py](file:///e:/Data_analyze_jump_scare/new_version/src/surprise.py))
- **역할**: 직전 `10.0초`(`20 steps`: `[t - 10.0s, ..., t - 0.5s]`)의 30차원 물리 오디오(19D)·비디오(11D) 궤적으로부터 현재 시점 `t`의 30차원 물리 상태를 자기지도 회귀 예측(`SmoothL1Loss`)하고, 실제 관측값과의 절대 예측 오차(`|x_t - x̂_t|`)를 계산합니다.
- **레이어 형상 및 파라미터 수 (`20,382`개)**:
  - `gru`: 단방향(`bidirectional=False`) 1-Layer GRU, `input_size=30, hidden_size=64` (`weight_ih_l0: [192, 30]`, `weight_hh_l0: [192, 64]`, 편향 포함 `18,432`개).
  - `head`: `Linear(64 → 30)` (`weight: [30, 64]`, `bias: [30]`, `1,950`개).
  - 출력: 오디오 19개 채널 평균 오차(`surprise_aud`), 비디오 11개 채널 평균 오차(`surprise_vis`), 전체 30개 채널 평균 오차(`surprise_joint`).

#### (2) 물리·HPSS 트리 분기: `v2.2-B` Dual-Head LightGBM ([run_v22_dirB_audio.py](file:///e:/Data_analyze_jump_scare/new_version/src/run_v22_dirB_audio.py))
- **입력 및 하이퍼파라미터**: `104D` 실수 행렬, `boosting_type="gbdt"`, `learning_rate=0.04`, `num_leaves=31`, `max_depth=6`, `min_child_samples=40`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=0.1`, `reg_lambda=2.0`.
- **커스텀 목적함수 및 초기화**: 극심한 클래스 불균형(온셋 양성률 `0.073%`)에서 트리가 0회 분기로 멈추는 현상을 방지하기 위해 반드시 `init_score = log(p_prior / (1 - p_prior))`를 주입하고, **Focal Loss(`α = 0.25, γ = 2.0, pos_weight = 3.0 / 6.0`) + HITL Mild Hard-Negative 가중치(`w_hn = 1.5`)** 커스텀 1·2차 미분 목적함수로 학습합니다.
- **실제 디스크 부스터 트리 구조 통계 (`outputs/v22_final/gbdt_v22b/lgbm_{ev,on}_fold0..4.txt`)**:

| 구분 | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | 5-Fold 평균 |
|---|---:|---:|---:|---:|---:|---:|
| **Event 헤드 트리 수 / 평균 리프 / 최대 깊이** | 150 / 30.87 / 6 | 150 / 29.94 / 6 | 158 / 28.39 / 6 | 603 / 30.68 / 6 | 293 / 30.60 / 6 | **270.8그루** / 30.10 / 6.0 |
| **Onset 헤드 트리 수 / 평균 리프 / 최대 깊이** | 237 / 28.19 / 6 | 150 / 26.41 / 6 | 150 / 26.75 / 6 | 150 / 25.75 / 6 | 150 / 26.08 / 6 | **167.4그루** / 26.64 / 6.0 |

#### (3) 시공간 크로스 게이팅 신경망 분기: `A2` `M4_Final` (`M4FinalNet`, [m4_final.py](file:///e:/Data_analyze_jump_scare/new_version/src/models/m4_final.py))
- **유계 윈도우 구조 (`ContiguousWindowIndex`)**: 추론 시 전체 영상을 양방향으로 훑지 않으며, 매 스텝 독립적인 **`(1, 49, 86)`** 슬라이딩 윈도우(`past_steps = 40 [20.0s]` + 현재 `1` + `future_steps = 8 [4.0s]`)만 입력받습니다.
- **단계별 텐서 연산 흐름**:
  1. **모달리티별 투영 (`dropout = 0.35`)**:
     - 오디오 `x_aud (43D) → Linear(43, 48) → LayerNorm → GELU → Dropout` = `h_aud (48D)`
     - 비디오 `x_vid (33D) → Linear(33, 32) → LayerNorm → GELU → Dropout` = `h_vid (32D)`
     - 크로스 `x_cross (10D) → Linear(10, 24) → LayerNorm → GELU → Dropout` = `h_cross (24D)`
  2. **시그모이드 크로스모달 상호 게이팅 (`use_cross_gating = True`, `modality_dropout_p = 0.0`)**:
     $$a_{\text{gated}} = h_{\text{aud}} \odot \sigma(W_{v \to a} h_{\text{vid}} + b_{v \to a}), \quad v_{\text{gated}} = h_{\text{vid}} \odot \sigma(W_{a \to v} h_{\text{aud}} + b_{a \to v})$$
     $$x_{\text{proj}} = \text{LayerNorm}\big([a_{\text{gated}} \,\|\, v_{\text{gated}} \,\|\, h_{\text{cross}}]\big) \in \mathbb{R}^{49 \times 104}$$
     비디오 문맥이 정적인 생활 대화일 때 오디오 피크 채널을 억제하고, 반대로 어두운 침묵 속에서 급격한 시각 침입이 발생할 때 비디오 채널을 증폭합니다.
  3. **비대칭 유계 양방향 인코딩**:
     - **순방향 인과 GRU (`fwd_gru`)**: `x_proj[:, 0:41, :]`(`[t-40 .. t]`)를 통과하는 2-Layer 단방향 GRU(`104 → 64`). 현재 은닉 상태 `h_fwd_t (64D)`와 과거 41스텝 전체에 대한 학습 어텐션 풀링(`CausalTemporalAttentionPool`: `64 → 32 → Tanh → 1 → Softmax`) 요약 벡터 `h_fwd_ctx (64D)`를 추출합니다.
     - **역방향 선행 버퍼 GRU (`bwd_gru`)**: 오직 `x_proj[:, 40:49, :]`를 시간 역순으로 뒤집은 `[t+8, t+7, ..., t]`(`9 steps = 4.0s`)만 통과하는 2-Layer 단방향 GRU(`104 → 64`). 현재 도달 상태 `h_bwd_t (64D)`와 버퍼 구간 최대 풀링 `h_bwd_max (64D)`를 추출하여 충격 직후의 여진(Aftermath) 유무를 대조합니다.
  4. **융합 MLP 및 듀얼 헤드**:
     - 결합 벡터 `fused = [h_fwd_t (64) ∥ h_fwd_ctx (64) ∥ h_bwd_t (64) ∥ h_bwd_max (64) ∥ x_curr (104)]` = **`360D`**.
     - `fusion`: `Linear(360 → 128) → LN → GELU → Dropout(0.35) → Linear(128 → 64) → LN → GELU → Dropout(0.175)` = `z_t (64D)`.
     - 출력 헤드: `event_head = Linear(64 → 1)` (초기 편향 `-2.5`), `onset_head = Linear(64 → 1)` (초기 편향 `-3.5`).
- **실측 파라미터 수 및 수렴 Epoch**:
  - **실시간 추론 파라미터 수**: 정확히 **`182,782`개** (학습 전용 보조 대조 헤드 `concept_proj_head: 64→64→10` 포함 시 `187,592`개이나 추론 시 실행되지 않아 오버헤드 `0 ms`).
  - Fold별 최적 검증 PR-AUC 수렴 Epoch: Fold 0 `Epoch 5`(`0.1043`), Fold 1 `Epoch 4`(`0.1905`), Fold 2 `Epoch 10`(`0.2987`), Fold 3 `Epoch 14`(`0.2270`), Fold 4 `Epoch 4`(`0.2101`).

#### (4) Fold-내부 Platt 보정기 · 14D 단일 L2 스태커 · 인과 `OnlinePeakDetector`
- **Platt Calibration**: 각 베이스 스트림 확률 $p$를 로짓 $\ell = \log\frac{p}{1-p}$로 변환한 뒤 학습 Fold OOF에서 적합된 $(a_k, b_k)$로 $p_{\text{cal}} = \sigma(a_k \ell + b_k)$를 산출하고, 다시 보정 로짓 $\text{logit}(p_{\text{cal}})$을 메타 피처로 투입합니다.
- **14D 단일 L2 로지스틱 스태커**: `StandardScaler` 정규화 후 단일 `LogisticRegression(penalty="l2")`으로 결합합니다. 내부 그룹 CV로 선택된 Fold별 정규화 계수는 `C = {Fold 0: 0.2, Fold 1: 0.05, Fold 2: 0.2, Fold 3: 0.01, Fold 4: 0.5}`이며 5-Fold 평균 절편은 **`-8.11662 ± 0.07301`**입니다.
- **인과 `OnlinePeakDetector` ([postprocess.py](file:///e:/Data_analyze_jump_scare/new_version/src/postprocess.py#L105-L145))**:
  - EMA 평활화($s_t = 0.5 p_t + 0.5 s_{t-1}$) 시계열에서 현재 시점 `t`가 들어왔을 때 오직 직전 스텝 `t-1`이 국소 극대($s_{t-1} \ge s_{t-2}$ 및 $s_{t-1} > s_t$, `height ≥ 0.300`, 좌우 기저 대비 인과 돌출도 `prominence ≥ 0.08`, 직전 발화 이후 `distance ≥ 14 steps [7.0s]`)인지를 판별합니다. 미래 프레임을 단 1스텝도 엿보지 않으면서(`0.5s` 확인 지연만 존재) 오프라인 `scipy.signal.find_peaks`와 **소수점 넷째 자리까지 `0.0000` 차이로 완벽히 일치**합니다.

### 4.3 단일 스레드(`CPU threads=1`) 1-Step 지연시간 정밀 분해표

| 추론 단계 / 모듈 | 기존 STFT-HPSS (`hop=160, k=9`) | 고속 STFT-HPSS (`hop=320, k=7`) | `500 ms` 스텝 예산 대비 비중 | 목표 게이트 판정 |
|---|---:|---:|---:|:---:|
| 1. 온라인 백본 추출 (`Silero VAD` + `YAMNet` + `MNv3` + 광류/Haar) | 14.200 ms | 14.200 ms | 2.84% | - |
| 2. Fold `PCA(16)` 투영 + 다중스케일 과거 롤링 대조 + Track 1 (`4D`) | 0.1435 ms | 0.1435 ms | 0.03% | - |
| 3. Stage 3 `50ms` 서브프레임 + `STFT-HPSS` 6D 오디오 추출 | 3.389 ms | **1.357 ms** (`-60.0%`) | 0.27% | **`≤ 1.9 ms` PASS** |
| 4. `CausalSurpriseGRU` (`30D`, `20 steps`, PyTorch CPU `t=1`) | 0.1102 ms | 0.1102 ms | 0.02% | - |
| 5. `v2.2-B` LightGBM (`104D`, Event + Onset 2헤드 합산, `t=1`) | 0.1032 ms | 0.1032 ms | 0.02% | - |
| 6. `A2` `M4_Final` Gated BiGRU (`(1, 49, 86)`, PyTorch Eager `t=1`) | 3.4520 ms | 3.4520 ms | 0.69% | - |
| 7. Platt 보정 + `Hybrid_Core` 14D L2 5-Fold 추론 + `OnlinePeakDetector` | 0.0100 ms | 0.0100 ms | <0.01% | - |
| **순수 모델 추론 합계 (4 + 5 + 6 + 7)** | **3.676 ms** | **3.676 ms** | **0.74%** | **`≤ 4.9 ms` PASS** |
| **전체 End-to-End 1-Step 총 지연시간 (1 ~ 7 합산)** | 21.408 ms | **19.376 ms** | **3.88%** | **`≤ 20.0 ms` PASS** |

---

## 5. 버전별 진화 궤적 및 다각도 정량 평가 (Quantitative Evolution & Multi-Protocol Evaluation)

### 5.1 전 버전 진화 마스터 비교표 (`v1.0` → `v2.0` → `v2.1` → `v2.2-A/Step0/B` → `v2.2-Hybrid`)

| 버전 및 핵심 아키텍처 변경점 | 누수 상태 | Cleaned GT Nested / Fixed F1 | Cleaned Worst-Fold F1 | Cleaned 5-Fold Std | Cleaned `FA/10min` | Fold 1 `FA/10min` | `zero_vid_fp` (Clean) | `height` 폭 | Original GT Nested / Fixed F1 | CPU Model / E2E (`ms`) |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`v1.0` 기준선** (`513D`, 6모델, `97D` 메타, 2단 스태커) | 누수 3건 | - *(미도입)* | *(0.2647 Orig)* | *(0.1463 Orig)* | *(0.4731 Orig)* | *(0.9624 Orig)* | *(32 Orig)* | 0.150 | 0.4978 / - | 11.60 / 35.09 |
| **`v2.0` 후보 A** (`core_60d` 85D + Platt + 15D L2 + Worst-Fold; Stage 0 평가) | 분위수 잔존 | 0.5060 / - | 0.4407 | 0.0673 | 0.4520 | 1.0061 | 33 | 0.000 | 0.4480 / - | 4.77*(ONNX)* / 19.09 |
| **`v2.1` Exp B** (HITL 재학습 + `init_score` 버그 수정, 15D) | 분위수 잔존 | 0.4604 / - | 0.3855 | 0.0688 | 0.4435 | 0.6999 | 30 | 0.050 | 0.4289 / - | 4.78 / 19.12 |
| **`v2.1` Exp C** (+ Track 1 `Suddenness` 6D + Mild HN) | 분위수 잔존 | 0.4737 / - | 0.3673 | 0.0717 | 0.4773 | 0.8749 | 29 | 0.150 | 0.4612 / - | 4.82 / 19.16 |
| **`v2.2-A` (`A0`)** (미래 분위수 3건 완전 제거 + Cross-Gate + ModDrop `0.15` + Ignore Zone, **Surprise 제거**) | **완전 무누수** | 0.4154 / 0.4304 | 0.2857 | 0.1009 | 0.4351 | 0.6781 | 28 | 0.060 | 0.3916 / 0.3981 | 3.741 / 18.084 |
| **`v2.2-Step0` (`A1`)** (과규제 해제: ModDrop `0`, Ignore Zone 해제, Surprise 미포함) | **완전 무누수** | 0.4184 / 0.4255 | 0.3077 | 0.0869 | 0.4393 | 0.9843 | 32 | 0.075 | 0.3650 / - | 5.173 / 19.517 |
| **`v2.2-Base` (`A2`)** (**순수 인과 `CausalSurpriseGRU` 3D 복원** + Cross-Gate 유지) | **완전 무누수** | 0.4752 / 0.4847 | 0.3810 | **0.0667** | 0.4309 | 0.4812 | 31 (Fixed 29) | 0.030 | 0.4348 / **0.4545** | 3.741 / 18.085 |
| **`v2.2-B` 통합** (`A2` + Stage 3 `50ms/HPSS` 6D를 GBDT·DL 양쪽 직투입 → **DL 포화 붕괴**) | **완전 무누수** | 0.4329 / 0.4490 | 0.3000 | 0.0857 | 0.5365 | 1.4873 | 37 (Fixed 26) | 0.075 | 0.4053 / 0.4145 | 3.688 / 21.469 |
| **`v2.2-B` GBDT 단독** (`104D` LightGBM + `50ms/HPSS` 6D, DL 미사용) | **완전 무누수** | 0.4663 / - | **0.4186** | **0.0409** | 0.3802 | - | - | - | - | 0.105 / - |
| `v2.2-Hybrid` (`Hybrid_Linear`, 4D 순수 로짓 선형 결합) | **완전 무누수** | 0.4808 / 0.4950 | 0.3607 | 0.0736 | 0.3844 | **0.3062** | 27 (Fixed 29) | 0.015 | 0.4444 / 0.4470 | 3.676 / 19.376 |
| **`v2.2-Hybrid` (`Hybrid_Core`, 14D — 최종 챔피언)** | **완전 무누수** | **0.4948 / 0.4961** | **0.3860** | **0.0744** | **0.3633** | **0.3062** | **23 / 23** | **0.000** | **0.4455 / 0.4488** | **3.676 / 19.376** |
| `v2.2-Hybrid` (`Hybrid_AudioMeta`, 16D: 메타에 HPSS 2D 추가) | **완전 무누수** | 0.4821 / 0.4864 | 0.3548 | 0.0817 | 0.4731 | 0.6343 | 33 (Fixed 27) | 0.045 | 0.4424 / 0.4390 | 3.676 / 19.376 |

> [!IMPORTANT]
> **진화 궤적이 증명하는 3가지 결정적 분기점**:
> 1. **`A0 (0.4154)` → `A1 (0.4184)` → `A2 (0.4752)`**: `v2.2-A`에서 성능이 일시 하락했던 진짜 원인은 미래 분위수 누수 제거 자체나 과규제(`ModDrop`)가 아니라, **순수 인과 모델이었던 `CausalSurpriseGRU`를 함께 껐기 때문**(`+0.0568 F1` 즉시 회복)임이 통제 실험으로 완벽히 규명되었습니다.
> 2. **`v2.2-B` DL 붕괴(`0.4329`) vs `v2.2-B` GBDT 단독 급등(`Worst 0.4186, Std 0.0409`)**: `50ms/HPSS` 오디오 피처는 물리적으로 강력한 변별력을 가졌으나, 비로그 왜도(`p99=100`)가 DL 게이트를 포화시켰습니다. 이를 비대칭 라우팅으로 분리 결합하자 모든 지표가 동시 최고치를 경신했습니다.
> 3. **`Hybrid_Linear (4D, Fixed F1 0.4950)` vs `Hybrid_AudioMeta (16D, 0.4864)`**: 메타 피처가 전혀 없는 4D 단순 결합만으로도 `0.4950`에 도달하며, 오히려 L2 메타 단에 원시 오디오 비율 2개를 중복 노출(`16D`)하면 Fold 1 오경보가 다시 증가(`0.3062 → 0.6343`)합니다. 즉, `Hybrid_Core (14D)`는 메타 과적합 없이 가장 순수하고 견고한 최적점입니다.

### 5.2 `Hybrid_Core` Fold 0–4 정밀 성적표 및 신뢰도 계층별(`high`-only) 분석

| Fold | Cleaned GT F1 | Cleaned Recall | Cleaned `FA/10min` | Cleaned 선택 파라미터 (`α / h / prom / dist`) | Original GT F1 | Original Recall | Original `FA/10min` |
|:---:|---:|---:|---:|:---:|---:|---:|---:|
| **Fold 0** | **0.3860** | 0.3667 | **0.3087** | `0.5 / 0.300 / 0.08 / 14` | 0.2388 | 0.2000 | 0.3666 |
| **Fold 1** | **0.4938** | 0.4255 | **0.3062** | `0.5 / 0.300 / 0.08 / 14` | 0.4578 | 0.3878 | 0.3281 |
| **Fold 2** | **0.5952** | 0.5319 | **0.2600** | `0.5 / 0.300 / 0.08 / 14` | 0.5747 | 0.5000 | 0.2600 |
| **Fold 3** | **0.4742** | 0.5000 | 0.5980 | `0.5 / 0.300 / 0.08 / 12` | 0.4554 | 0.4792 | 0.6407 |
| **Fold 4** | **0.4928** | 0.4722 | **0.3463** | `0.5 / 0.300 / 0.08 / 14` | 0.4533 | 0.4048 | 0.3463 |
| **전체 / 요약** | **0.4948** *(Fixed **0.4961**)* | **0.4660** | **0.3633** *(Fixed **0.3591**)* | **전역 고정 `0.5 / 0.300 / 0.08 / 14` (`h` 편차 `0.000`)** | **0.4455** *(Fixed **0.4488**)* | **0.4017** | **0.3886** *(Fixed **0.3759**)* |

- **Original GT 신뢰도 계층별 평가 (Fixed `OnlinePeakDetector`)**:
  - **`high + medium` 전체 (`229`건)**: Event F1 **`0.4488`**, Precision **`0.5083`**, Recall `0.4017`, `FA/10min 0.3759`, `zero_vid_fp 24`, 평균 선행 시간(Lead Time) `-0.9130s` (온셋 직후 `0.91s` 지점 확인, `4.0s` 버퍼 내 시청자 도달 약 **`3.09초` 전 사전 차단 완료**).
  - **`high` 단독 (`193`건, 모호한 `medium` 36건 제외)**: Event F1 **`0.4599`** (`+0.0111`), Precision `0.4751`, Recall **`0.4456`** (`+4.39%p`), `FA/10min 0.4013`.

### 5.3 Fold-내부 Platt 확률 캘리브레이션 전·후 정밀 검증

| 베이스 모델 스트림 | 보정 전 ECE | 보정 후 ECE | ECE 개선 배율 | 보정 전 Brier | 보정 후 Brier | 5-Fold 기울기 $a$ (`Mean ± Std`) | 5-Fold 절편 $b$ (`Mean ± Std`) |
|---|---:|---:|:---:|---:|---:|:---:|:---:|
| `p_m4_full` (`v2.2-B` GBDT Event) | 0.03122 | **0.00026** | 120.5× | 0.00519 | **0.00297** | `2.2218 ± 0.1618` | `-0.2689 ± 0.1419` |
| `p_lgbm_onset` (`v2.2-B` GBDT Onset) | 0.00987 | **0.00013** | 77.1× | 0.00355 | **0.00332** | `1.5430 ± 0.0330` | `+0.3013 ± 0.0828` |
| `p_m4f_event` (`A2` DL Event) | 0.04928 | **0.00035** | 141.6× | 0.00671 | **0.00310** | `2.0355 ± 0.1014` | `-0.9749 ± 0.1239` |
| `p_m4f_onset` (`A2` DL Onset) | 0.02746 | **0.00035** | 79.4× | 0.00398 | **0.00309** | `2.6136 ± 0.0840` | `+2.0540 ± 0.1472` |
| **4-스트림 통합 평균** | **0.02946** | **0.00027** | **109.1×** | **0.00486** | **0.00312** | — | — |

Focal Loss와 양성 가중치(`pos_weight = 3.0~6.0`)로 인해 원시 예측 확률은 실제 사후 확률(`0.363%`)보다 10배 이상 과대추정(`ECE ~0.03~0.05`)되어 있었으나, Fold 내부 Platt 보정만으로 4개 스트림 모두 `ECE ≤ 0.00035`의 완벽한 확률 정합성을 회복했습니다.

### 5.4 스트리밍 Lookahead Buffer `B ∈ {0.0s, 2.0s, 4.0s}` 정량 트레이드오프 분석

| 스트리밍 버퍼 `B` (`2 FPS` 스텝) | `Hybrid_Core` Nested F1 | `Hybrid_Core` Fixed Online F1 | Worst-Fold F1 | 5-Fold Std | `FA/10min` | Fold 1 `FA/10min` | `zero_vid_fp` | Window PR-AUC | `v2.2-B` GBDT 단독 F1 / Worst | 운용 판정 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B = 0.0s` (`0 steps`, 무지연 순수 인과)** | 0.4665 | 0.4780 | 0.3182 | 0.0780 | 0.4351 | 0.5031 | 31 | 0.2874 | *(1.0s: 0.4329 / 0.3556)* | 라이브 방송 등 버퍼 불가 환경용 차선책 (Worst `-0.0678` 하락) |
| **`B = 2.0s` (`4 steps`)** | 0.4840 | 0.4877 | 0.3571 | 0.0823 | 0.4266 | 0.4593 | 31 | **0.3010** | **0.4663 / 0.4186** | 저지연 모드 후보이나 DL 역방향 단절로 `zero_vid_fp 31` 잔존 |
| **`B = 4.0s` (`8 steps` — 기본 표준)** | **0.4948** | **0.4961** | **0.3860** | **0.0744** | **0.3633** | **0.3062** | **23** | 0.2997 | **0.4663 / 0.4186** | **최종 권고 표준 (`zero_vid_fp -25.8%` 감축, 전 목표 게이트 통과)** |

- **아키텍처적 메커니즘 규명**: `v2.2-B` GBDT의 미래 롤링 창은 `eff_h = min(future_horizon, 3)`(`1.5s`)으로 설계되어 `B = 2.0s`와 `B = 4.0s`에서 정확히 동일한 성능(`0.4663`)을 냅니다. 반면 `A2 M4_Final`의 역방향 2-Layer GRU는 `[t + 4.0s .. t]`(`8 steps`) 전체에 걸친 충격 직후의 반응(비명 지속·정적 전환·장면 컷아웃)을 통합하므로, `B`를 `2.0s`에서 `4.0s`로 넓힐 때 무점프스케어 영상의 단발성 생활 소음 오경보(`zero_vid_fp`)가 **`31`건에서 `23`건으로 8건(`-25.8%`) 제거**되고 Fold 1 `FA/10min`이 `0.4593 → 0.3062`로 급감합니다.

---

## 6. 모델 해석력 및 핵심 연구·엔지니어링 인사이트 (Model Interpretability & Deep Insights)

### 6.1 `v2.2-B` LightGBM 실제 학습 부스터 Gain 상위 20대 피처 (Event vs. Onset 헤드)
5개 Fold 실제 부스터 파일(`lgbm_{ev,on}_fold0..4.txt`)의 전체 트리 분기 이득(Gain) 합계를 전수 추출한 결과입니다 (`Event 총 Gain = 9,066.75`, `Onset 총 Gain = 1,381.79`).

| 순위 | Event 헤드 (`[-1.0s, +1.0s]` 구간 탐지) 피처명 | Event 평균 Gain (`비중 %` / 분기 수) | Onset 헤드 (`t_scare` 정밀 타격점) 피처명 | Onset 평균 Gain (`비중 %` / 분기 수) |
|:---:|---|---:|---|---:|
| **1** | **`surprise_aud_past6_max`** *(인과 오디오 예측오차 3s 최대)* | **1,557.12 (`17.174%` / 171.0회)** | **`contrast_rms`** *(직전 3s 대비 즉각 음량 점프)* | **66.74 (`4.830%` / 68.4회)** |
| **2** | **`time_since_last_shock_peak`** *(인과 60s 마지막 충격 후 경과시간)* | **788.35 (`8.695%` / 88.8회)** | **`rms_surge_fut3_max`** *(향후 1.5s 음량 서지 최대)* | **38.59 (`2.792%` / 7.0회)** |
| **3** | **`yamnet_explosion_fut3_max`** *(향후 1.5s 폭발/충격음 확률)* | **577.57 (`6.370%` / 127.0회)** | **`rms_surge`** *(현재 프레임 즉각 음량 서지)* | **35.20 (`2.547%` / 5.6회)** |
| **4** | **`rms_surge_fut3_max`** *(향후 1.5s 물리 RMS 서지 최대)* | **394.87 (`4.355%` / 41.2회)** | **`surprise_joint`** *(현재 시점 오디오·비디오 통합 예측오차)* | **32.80 (`2.374%` / 42.2회)** |
| **5** | **`hpss_harm_hf_surge`** *(Stage 3 신규: STFT-HPSS 고주파 화성 급등)* | **377.54 (`4.164%` / 130.6회)** | **`av_flash_scream_fut3max_minus_past6`** *(시청각 동시타격 순증가)* | **24.84 (`1.797%` / 45.2회)** |
| **6** | `yamnet_scream_fut3_max` *(향후 1.5s 비명 확률 최대)* | 270.61 (`2.985%` / 158.4회) | `yamnet_scream_fut3max_minus_past6` *(비명 급등 대비)* | 23.09 (`1.671%` / 68.2회) |
| **7** | `hf_scream_fut3_max` *(향후 1.5s 물리 고주파 비명 에너지)* | 225.38 (`2.486%` / 106.2회) | `yamnet_scream_fut3_max` *(향후 1.5s 비명 확률)* | 22.66 (`1.640%` / 47.2회) |
| **8** | `rms_surge_past6_max` *(과거 3s 물리 음량 서지 최대)* | 171.09 (`1.887%` / 38.4회) | `hf_scream_fut3_max` *(향후 1.5s 물리 고주파 비명)* | 22.00 (`1.592%` / 23.4회) |
| **9** | `hf_scream_fut3max_minus_past6` *(고주파 비명 순증가)* | 168.85 (`1.862%` / 117.4회) | `yamnet_explosion_fut3_max` *(향후 1.5s 폭발음 확률)* | 21.80 (`1.578%` / 42.2회) |
| **10** | `av_flash_scream_fut3max_minus_past6` *(플래시+비명 동시 순증가)* | 157.23 (`1.734%` / 73.4회) | `mnv3_pca_1` *(비전 시맨틱 임베딩 제2주성분)* | 21.79 (`1.577%` / 69.4회) |
| **11** | `yamnet_silence_fut3max_minus_past6` *(정적 변화량)* | 144.04 (`1.589%` / 138.6회) | `vad_speech_prob` *(인간 대화 음성 확률 — 억제 분기)* | 21.63 (`1.565%` / 73.0회) |
| **12** | `hf_scream_past6_max` *(과거 3s 고주파 비명 최대)* | 140.94 (`1.554%` / 123.6회) | `darkness` *(화면 암부 비율 — 어두운 씬 조건화)* | 21.60 (`1.563%` / 60.6회) |
| **13** | `yamnet_silence_fut3_max` *(충격 직후 급격한 정적 전환)* | 140.57 (`1.550%` / 148.8회) | `centroid_slope` *(스펙트럼 무게중심 상승 기울기)* | 21.24 (`1.537%` / 79.2회) |
| **14** | `yamnet_pca_1` *(오디오 임베딩 제2주성분)* | 128.33 (`1.415%` / 80.4회) | **`sub50_micro_silence_drop`** *(Stage 3 신규: 타격 직전 50ms 정적)* | **21.11 (`1.527%` / 79.6회)** |
| **15** | `vad_speech_prob` *(일상 대화 여부 감별)* | 128.10 (`1.413%` / 116.6회) | `time_since_last_shock_peak` *(인과 60s 충격 경과시간)* | 20.62 (`1.492%` / 16.2회) |
| **16** | `yamnet_scream_fut3max_minus_past6` | 122.37 (`1.350%` / 160.4회) | `yamnet_pca_4` *(오디오 임베딩 제5주성분)* | 20.37 (`1.474%` / 61.4회) |
| **17** | `yamnet_speech` *(대화 클래스 확률)* | 114.29 (`1.261%` / 71.2회) | `hf_scream` *(현재 프레임 고주파 비명)* | 19.85 (`1.436%` / 54.0회) |
| **18** | `surprise_joint_past6_max` *(통합 예측오차 3s 최대)* | 111.99 (`1.235%` / 114.8회) | `sub_bass_ratio` *(초저음 불길한 럼블 비중)* | 19.60 (`1.418%` / 60.2회) |
| **19** | `yamnet_pca_2` *(오디오 임베딩 제3주성분)* | 111.23 (`1.227%` / 70.4회) | `yamnet_pca_12` *(오디오 임베딩 제13주성분)* | 19.29 (`1.396%` / 56.8회) |
| **20** | `surprise_aud_fut3max_minus_past6` | 109.82 (`1.211%` / 89.4회) | `rms_surge_fut3max_minus_past6` | 19.11 (`1.383%` / 39.2회) |

- **주목할 만한 부스터 내부 발견**:
  - **Event 헤드 vs Onset 헤드의 역할 분담**: Event 헤드는 `surprise_aud_past6_max`(`17.17%`), `time_since_last_shock_peak`(`8.70%`), `hpss_harm_hf_surge`(`4.16%`)처럼 **문맥적 기습성과 화성 비명 에너지**에 집중하는 반면, Onset 헤드는 `contrast_rms`(`4.83%`), `surprise_joint`(`2.37%`), **`sub50_micro_silence_drop`(`1.53%`, 79.6회 분기)**, `darkness`(`1.56%`)를 사용해 **"어두운 화면에서 50ms 숨죽임 직후 터지는 정확한 타격 시각($t_{\text{scare}}$)"**을 핀포인트로 조준합니다.
  - **사문화(Zero-Gain) 피처 실측**: 104개 피처 중 이진 샷 컷 플래그인 `is_shot_cut`은 Event와 Onset 양쪽 모두에서 **`Gain = 0.00` (104위, 분기 0회)**으로 완전히 무시되었고, 정면 얼굴 면적 `max_face_area_ratio` 역시 `0.037%`(102위)에 그쳤습니다. 트리는 단순 컷 여부 대신 연속 시맨틱 변화량인 `mnv3_drift_5s`(28위/21위)와 `vis_novelty_burst_ratio`(35위/34위)를 압도적으로 선호했습니다.

### 6.2 `Hybrid_Core` 14D L2 스태커 전수 표준화 계수 분석표 ([v22_hybrid_stacker_5fold.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v22_hybrid/v22_hybrid_stacker_5fold.json))

| 절대값 순위 | 메타 피처명 (`14D`) | 5-Fold 평균 계수 (`Mean ± Std`) | 최소 ~ 최대 범위 (`Min .. Max`) | 부호 일관성 및 도메인·통계적 해석 |
|:---:|---|:---:|:---:|---|
| **1** | **`p_m4_full_cal_logit`** | **`+1.29878 ± 0.16949`** | `+1.00690 .. +1.43362` | **[전 Fold 양수]** `v2.2-B` 104D GBDT Event 로짓이 앙상블의 주축(1차 앵커) 역할 수행 |
| **2** | **`p_m4f_onset_cal_logit`** | **`+0.34183 ± 0.06878`** | `+0.29790 .. +0.45872` | **[전 Fold 양수]** `A2` BiGRU의 **Onset 헤드**가 Event 헤드보다 **1.64배 더 큰 가중치**를 받아 피크 첨예도 결정 |
| **3** | **`p_m4f_event_cal_logit`** | **`+0.20785 ± 0.09827`** | `+0.13371 .. +0.37780` | **[전 Fold 양수]** `A2` BiGRU의 49-스텝 시공간 문맥 확률 결합 |
| **4** | **`p_m4f_event_minus_med10`** | **`+0.14085 ± 0.03202`** | `+0.08603 .. +0.16300` | **[전 Fold 양수]** 직전 10초 중앙값 대비 DL 확률이 **갑자기 치솟을 때** 강력 가산 (국소 돌출 증폭) |
| **5** | **`p_m4f_event_minus_p60_25`** | **`-0.08635 ± 0.04142`** | `-0.15039 .. -0.03880` | **[전 Fold 음수]** 60초 장기 기저 대비 만성적으로 들떠 있는 지속 긴장/액션 구간의 과열 감산(댐핑) |
| **6** | **`ctx_yamnet_music`** | **`-0.07713 ± 0.05368`** | `-0.14894 .. -0.01247` | **[전 Fold 음수]** 배경음악(BGM/오케스트라 크레센도) 강세 구간에서 발생하는 사운드 페이크 오탐 억제 |
| **7** | **`face_exposure_5s`** | **`-0.05110 ± 0.03298`** | `-0.07966 .. -0.01382` | **[전 Fold 음수]** 직전 5초간 이미 얼굴이 노출되던 인물(일상 대화·리액션 컷)의 재등장 오탐 억제 |
| **8** | **`vis_novelty_burst_ratio`** | **`+0.04212 ± 0.03000`** | `-0.00098 .. +0.07306` | **[양(+) 우세]** 5초 배경 변화 대비 0.5초 시각 시맨틱 급변(괴물 급침입) 시 가산 |
| **9** | `p_m4_full_minus_med10` | `+0.03411 ± 0.02925` | `+0.00003 .. +0.08032` | **[전 Fold 양수]** 직전 10초 대비 GBDT 확률 급등 가산 |
| **10** | `event_x_onset` | `-0.03069 ± 0.01851` | `-0.04503 .. +0.00034` | 두 로짓 동시 극단치에서의 이중 계산(Double-counting) 과포화 미세 보정 |
| **11** | `gbdt_x_dl` | `-0.02066 ± 0.00829` | `-0.02831 .. -0.00916` | **[전 Fold 음수]** GBDT·DL 동시 고로짓 구간의 로그오즈 선형 중첩 완충 |
| **12** | `ctx_visual_shock` | `+0.01454 ± 0.02867` | `-0.03089 .. +0.04877` | 순수 물리 시각 충격 보조 보정 (대부분 베이스 모델에 이미 흡수됨) |
| **13** | `p_lgbm_onset_cal_logit` | `+0.01276 ± 0.03080` | `-0.03767 .. +0.03918` | GBDT Event 로짓(`+1.299`)과 높은 공선성으로 인해 L2 정규화가 가중치 자동 압축 |
| **14** | `p_m4_full_minus_p60_25` | `-0.00707 ± 0.04281` | `-0.06495 .. +0.05436` | 거의 `0`으로 수축 (L2 정규화가 불필요한 자유도를 스스로 억제함을 증명) |

### 6.3 GBDT vs. DL 정량적 상호보완성(Complementarity) 전수 검증 (`Cleaned GT 206`건)
동일한 오경보 제약(`FA/10min ≤ 0.50`) 하에서 각 단독 모델의 최적 고정 운용점(`v2.2-B` GBDT 단독 `h=0.240`, `A2` DL 단독 `h=0.240`)과 `Hybrid_Core`(`h=0.300`)가 포착한 실제 점프스케어 집합을 1:1 대조한 결과입니다:

| 구분 | `v2.2-B` GBDT 단독 (`104D`) | `A2` `M4_Final` DL 단독 (`86D`) | **`Hybrid_Core` 결합 (`14D`)** | 하이브리드 결합의 정량적 효과 |
|---|---:|---:|---:|---|
| **Event F1 / `FA/10min`** | 0.4657 / 0.4520 | 0.4100 / 0.4731 | **0.4961 / 0.3591** | 최고 단독 대비 **F1 `+0.0304`, 오경보율 `-20.6%` 동시 개선** |
| **탐지 성공 (`TP` / `206`건)** | 95건 (`46.1%`) | 82건 (`39.8%`) | **96건 (`46.6%`)** | 단독 최다 TP(`95`건) 추월 |
| **오경보 수 (`FP` 건수)** | 107건 | 112건 | **85건** | 단독 모델 비동기 오탐을 교차 검증으로 **22~27건(`-20.6% ~ -24.1%`) 제거** |

- **206개 실제 점프스케어의 벤 다이어그램 분해**:
  - **GBDT ∩ DL 공통 포착**: **`59`건 (`28.64%`)** → `Hybrid_Core`에서 **`59/59`건 (`100%`) 완벽 보존**.
  - **GBDT 단독 포착 (`50ms/HPSS` 초단기 음향 타격 우위)**: **`36`건 (`17.48%`)** → `Hybrid_Core`가 이 중 **`24`건 흡수**.
  - **DL 단독 포착 (49-스텝 시공간 문맥 및 시각 기습 우위)**: **`23`건 (`11.17%`)** → `Hybrid_Core`가 이 중 **`11`건 흡수** *(두 모델 합집합 상한은 `118/206`건 = **`57.28%`**)*.
  - **단독 미포착(`88`건) 중 창발적 시너지(Emergent Synergy)**: 단독으로는 GBDT와 DL 모두 임계값에 미달했으나 두 모델의 부분 증거와 10초 급등 대조(`minus_med10`)가 결합되어 새롭게 잡아낸 이벤트 **`2`건 추가 창출** (`59 + 24 + 11 + 2 = 96 TP`).

### 6.4 프로젝트를 관통하는 7대 핵심 연구·엔지니어링 인사이트
1. **소표본 희귀 이벤트(`206`건)에서는 "복잡한 2단 스태커"보다 "프루닝 + Platt 보정 + 단일 L2"가 압도적으로 일반화한다**: 초기 `v1.0`(`513D → 6모델 → 97D 메타 → LGBM+LogReg 2단 스태커`)은 특정 Fold에만 맞춘 과적합으로 Fold 간 격차가 `0.3875`, 임계값 폭이 `0.150`에 달했으나, 중복 스트림 제거 및 Platt 보정 후 14D 단일 L2로 압축하자 전 Fold 최적 임계값이 `0.300`(`편차 0.000`)으로 일치했습니다.
2. **라벨 품질이 모델 상한을 결정한다 (Data-Centric HITL의 위력)**: 모델이 가장 크게 틀린 것처럼 보였던 `FN_HIGH` 상위 45건 중 **55.6%(25건)가 AI 라벨러의 오기재**였고, 모델이 강하게 울린 `FP_STANDARD` 20건 중 **55.0%(11건)가 실제 점프스케어**였습니다. 단 100건의 표적 인간 검수만으로 평가 왜곡이 바로잡히고 Worst-Fold가 `0.2899` 대에서 `0.3860+` 영역으로 진입했습니다.
3. **전체 영상 분위수(`np.nanquantile`)는 가장 발견하기 힘든 미래 데이터 누수다**: 정규화 스케일러를 Fold 내부에서 적합하더라도, 피처 생성 스크립트 단계에서 영상 전체의 하위 25% 정적 기준이나 상위 10% 충격 피크를 계산하면 "남은 런타임에 더 큰 클라이맥스가 있는지"가 현재 프레임에 유출됩니다(`time_since_last_shock_peak` 상관계수 `0.359`). 스트리밍 시스템의 모든 상대 분위수는 반드시 과거 롤링 창(`rolling(120).quantile().shift(1)`)으로 정의되어야 합니다.
4. **점프스케어의 제1원리는 절대 음량이 아니라 "조건부 예측 오차(`Surprise`)"다**: 물리 음량 `rms` 자체는 LightGBM Gain 77위(`0.31%`)에 불과한 반면, 직전 10초 문맥으로부터의 자기지도 예측 오차인 `surprise_aud_past6_max`는 **압도적 전체 1위(`17.174%`)**를 차지했습니다. 시끄러운 액션 씬 속의 큰 소리는 예측 가능하므로 놀랍지 않고, 고요한 복도에서의 작은 파열음은 예측 오차가 극대화되기 때문입니다.
5. **트리와 신경망은 동일 피처에 정반대로 반응할 수 있다 (비대칭 피처 라우팅의 필연성)**: `hpss_perc_surge`(`skew +5.44, p99 = 100`)처럼 극단적 우측 꼬리를 갖는 비율 피처는 순위 기반 분기를 수행하는 LightGBM에게는 최고의 무기(Gain 5위)였으나, 선형 투영과 시그모이드 게이트를 거치는 BiGRU에게는 `RobustScaler` `+5.0` 클립 포화와 기울기 소실을 유발해 Epoch 2 조기 붕괴를 초래했습니다. 각 모델 패밀리에 최적화된 피처만 선택적으로 공급하는 하이브리드 구조가 정답이었습니다.
6. **공포 영화 연출 문법은 경량 인과 대조 피처로 정교하게 수식화된다**: "갑작스러운 괴물 출현(`vis_novelty_burst_ratio`, `+0.042`)" vs "이미 화면에 있던 인물의 대화 컷백(`face_exposure_5s`, `-0.051`)", "배경음악 고조 페이크(`ctx_yamnet_music`, `-0.077`)", 그리고 "타격 직전 숨죽임(`sub50_micro_silence_drop`, Onset 14위)"이 모두 일관된 물리적 부호로 학습되었습니다.
7. **`4.0초` 유계 선행 버퍼(`B = 4.0s`)는 실시간 UX 비용 대비 오경보 억제 ROI가 가장 높다**: 무지연(`B = 0.0s`) 대비 단 4초의 재생 버퍼만 허용하면 충격 직후 8스텝의 반응 문맥을 역방향 GRU가 확인하여 무점프스케어 영화의 오경보(`zero_vid_fp`)를 `31 → 23`건(`-25.8%`)으로 줄이고 Worst-Fold F1을 `+0.0678` 끌어올립니다.

---

## 7. 심층 오류 분석, 정직한 한계 진단 및 차세대(v3.0) 로드맵 (Critical Error Analysis, Honest Limitations & Roadmap)

### 7.1 잔존 오탐(`FP = 85`건) 전수 분석 및 집중도 진단
- **무점프스케어(Zero-JS) 영상 오탐 집중도 (`zero_vid_fp = 23`건)**:
  - Cleaned GT 기준 점프스케어가 단 한 건도 없는 **`123`편 중 `105`편(`85.37%`)에서는 오경보가 단 1건도 울리지 않았습니다(`0 FP`)**.
  - 잔존 `23`건의 오경보는 소수 `18`편(`14.63%`)에 집중되어 있습니다: **3회 오탐 `1`편**(`yt_ihUCXQIqeiA` *"Bad Moon Rising"*), **2회 오탐 `3`편**(`yt_H40znY8YShg`, `yt_LUWNB2DXBEE`, `yt_pppJaJGhJW8`), **1회 오탐 `14`편**.

#### 표 7-1A. 무점프스케어(`Zero-JS`) 영화 내 최상위 오탐 Top-10 (`oof_v22_hybrid.parquet` 실측)

| 순위 | `video_id` (Fold) | 작품명 | 시각 (`s`) | 최종 `prob` | GBDT / DL 보정 EMA | `rms_surge` | `hpss_harm` / `perc` | `vis_burst` / `face_5s` | 오탐 원인 진단 |
|:---:|---|---|---:|---:|:---:|---:|:---:|:---:|---|
| 1 | `yt_PwSWo_-UkiE` (F3) | *"Crimson Resurrection" \| Crypt TV* | 523.5 | **0.6046** | 0.554 / 0.696 | 0.415 | **100.0 / 100.0** | 5.57 / 0.141 | 클라이맥스 괴물 격투 타격음 + 급격한 화면 전환 동시 폭발 |
| 2 | `yt_ihUCXQIqeiA` (F3) | *"Bad Moon Rising" \| The Beast Within* | 181.5 | **0.5081** | 0.410 / 0.604 | 0.333 | **100.0** / 21.2 | 2.90 / 0.071 | 늑대인간 포효(화성 고주파 상한 포화) 비점프스케어 위협 씬 |
| 3 | `yt_F62KXQCiC-s` (F0) | *"Who's There?" \| ALTER* | 321.5 | **0.4865** | 0.227 / 0.433 | 0.214 | **100.0 / 100.0** | 2.44 / 0.000 | 노크/파열 효과음 스팅어 페이크아웃 (미검수 실제 후보 가능) |
| 4 | `yt_ihUCXQIqeiA` (F3) | *"Bad Moon Rising" \| The Beast Within* | 128.5 | **0.4865** | 0.301 / 0.444 | 0.144 | 85.1 / 74.9 | 1.64 / 0.045 | 동일 작품 내 반복적인 괴수 음향 스팅어 연출 |
| 5 | `yt_gd_Pz3xiTcM` (F4) | *"Spool" \| Short Film* | 664.0 | **0.4469** | 0.448 / 0.339 | **0.605** | 10.5 / 5.7 | 0.01 / 0.000 | **엔딩 크레딧 직전(`outro_20s=True`)** 타이틀 슬램 음향 타격 |
| 6 | `yt_KWfuETAjMqk` (F4) | *"Sewing Machine" \| ALTER* | 311.5 | **0.4367** | 0.443 / 0.211 | 0.185 | **100.0 / 100.0** | **10.00** / 0.006 | **아웃트로(`outro_20s=True`)** 마지막 컷 암전 스팅어 |
| 7 | `yt_x2c39v5NMj4` (F0) | *"INFERNO" \| ALTER Original* | 339.0 | **0.4278** | 0.220 / 0.372 | 0.131 | **100.0** / 45.5 | 1.80 / 0.022 | 화염/비명 사운드 디자인 급등 구간 |
| 8 | `yt_pppJaJGhJW8` (F2) | *"To The Marrow" \| Short Film* | 436.0 | **0.4269** | 0.434 / 0.344 | 0.261 | **100.0 / 100.0** | 0.56 / 0.018 | 시각 변화는 작으나 화성·타악 동시 `100.0` 상한 도달 |
| 9 | `yt_ihUCXQIqeiA` (F3) | *"Bad Moon Rising" \| The Beast Within* | 392.0 | **0.4213** | 0.420 / 0.064 | 0.252 | 7.3 / 52.4 | 2.97 / 0.000 | DL은 낮게 억제(`0.064`)했으나 GBDT 단독 고확률이 견인 |
| 10 | `yt_pppJaJGhJW8` (F2) | *"To The Marrow" \| Short Film* | 289.0 | **0.4046** | 0.163 / 0.663 | **0.608** | **100.0 / 100.0** | **8.20** / 0.000 | 강한 시청각 동시 충격(미검수 영상 내 실제 점프스케어 강력 의심) |

#### 표 7-1B. 전체 코퍼스 최고 확신도 오탐 Top-10 (`prob_final_ema` 내림차순)

| 순위 | `video_id` (Fold) | 작품명 | 시각 (`s`) | 최종 `prob` | GBDT / DL 보정 EMA | `hpss_harm` / `perc` | `vis_burst` | `yamnet_speech` / `music` | 핵심 패턴 요약 |
|:---:|---|---|---:|---:|:---:|:---:|---:|:---:|---|
| 1 | `yt_mzXfhSkbXTE` (F3) | *"SCAMP \| Arrival" \| Crypt TV* | 496.5 | **0.7477** | 0.581 / 0.451 | **100.0 / 100.0** | 2.85 | 0.096 / 0.007 | 크리처 연속 습격 액션 씬 (실제 타격감 존재하나 비기습 액션) |
| 2 | `yt_XyyUx2vMq80` (F3) | *"LANDON DIES" \| Crypt TV* | 276.0 | **0.7004** | 0.522 / 0.323 | **100.0** / 22.6 | 0.89 | 0.030 / 0.068 | 슬래셔 비명·공격 컷 (미검수 Fold 3 구간) |
| 3 | `yt_31a2EzUoWic` (F3) | *"KEEP OUT" \| Crypt TV* | 299.0 | **0.6860** | 0.577 / 0.698 | **100.0 / 100.0** | 5.25 | **0.855** / 0.010 | **`309.0s` GT 온셋 10초 전(`299.0s`) 선행 비명/고함(`speech=0.855`)에 조기 발화 → 309s 정타 미탐 유발!** |
| 4 | `yt_XyyUx2vMq80` (F3) | *"LANDON DIES" \| Crypt TV* | 131.0 | **0.6795** | 0.508 / 0.253 | **100.0 / 100.0** | 4.18 | 0.006 / 0.201 | 강렬한 오디오 스팅어 + 빠른 편집 |
| 5 | `yt_wJ3ImxWEFhI` (F3) | *"Viral" \| Short Film* | 645.0 | **0.6621** | 0.570 / 0.547 | **100.0** / 44.7 | 0.53 | 0.001 / 0.063 | 양 모델 동시 고확신 음향 급습 (미검수 누락 GT 후보) |
| 6 | `yt_PwSWo_-UkiE` (F3) | *"Crimson Resurrection" \| Crypt TV* | 523.5 | **0.6046** | 0.554 / 0.696 | **100.0 / 100.0** | 5.57 | 0.132 / 0.002 | 표 7-1A 1위와 동일 (Crypt TV 몬스터 액션 클라이맥스) |
| 7 | `yt_MfcPtYIXU8I` (F3) | *"MOMMY" \| Featured Creature* | 76.5 | **0.5969** | 0.488 / 0.187 | **100.0 / 100.0** | 2.53 | 0.004 / 0.014 | 초반 괴물 사운드 효과음 스팅어 |
| 8 | `yt_XyyUx2vMq80` (F3) | *"LANDON DIES" \| Crypt TV* | 552.5 | **0.5858** | 0.543 / 0.337 | **100.0 / 100.0** | 2.99 | 0.070 / 0.049 | 슬래셔 클라이맥스 연속 격투 컷 |
| 9 | `yt_bWWvVe3W0jc` (F3) | *"The Rougarou" \| ALTER* | 268.5 | **0.5802** | 0.522 / 0.235 | **100.0 / 100.0** | **9.77** | 0.061 / 0.002 | 급격한 시각 전환(`9.77`) + 사운드 스팅어 |
| 10 | `yt_Fd6iKKBVfV0` (F3) | *"They're in the Water"* | 85.0 | **0.5791** | 0.278 / 0.659 | 95.0 / **100.0** | 3.25 | 0.003 / 0.248 | 수중 충격음 + 급컷 전환 |

> [!WARNING]
> **오탐 Top-10에서 드러난 결정적 패턴 2가지**:
> 1. **상위 10건 중 9건에서 `hpss_harm_hf_surge = 100.0`(나머지 1건도 `95.04`) 상한 클립 포화 발생**: `Crypt TV` 유의 몬스터 액션 호러에서 격투·고함·효과음이 터질 때 `hpss` 배율이 `100.0` 상한에 걸리면서 기습 점프스케어와 구별되지 않고 있습니다.
> 2. **선행 위기 고함에 의한 조기 발화 + 쿨다운 그림자 효과 (`KEEP OUT 299.0s FP ↔ 309.0s FN`)**: 3위 오탐인 `yt_31a2EzUoWic` `299.0s`(`yamnet_speech = 0.855`)에서 등장인물의 비명 섞인 외침에 경보가 먼저 발화한 뒤, 정작 10초 뒤인 `309.0s`의 진짜 괴물 습격(`high` GT)에서는 이미 높아진 과거 10초 중앙값(`minus_med10`) 때문에 점수가 `0.0020`으로 눌려 미탐(표 7-2 2위)이 되는 연쇄 현상이 실측으로 포착되었습니다!

### 7.2 잔존 미탐(`FN = 110`건) 신뢰도 계층 분해 및 미탐 Top-10 진단
- **신뢰도 계층별 미탐률의 극명한 비대칭성 (`master_model_facts.json` 실측)**:
  - **`human_recovered` (인간 육안 확정 신규 7건)**: 미탐 단 **`1`건 (`14.3%`) → 재현율 `85.7%` (`6/7` 포착!)**
  - **`high` (고신뢰 GT `164`건)**: 미탐 **`79`건 (`48.2%`) → 재현율 `51.8%` (`85/164` 포착)**
  - **`medium` (경계·저신뢰 AI GT `35`건)**: 미탐 **`30`건 (`85.7%`) → 재현율 단 `14.3%` (`5/35` 포착)**
  - 즉, 모델이 놓친 110건 중 상당수는 인간 검수자가 확정했을 때 `85.7%`로 잡히는 전형적 점프스케어가 아니라, 미검수 영상에 남아 있는 `medium` 경계 마크(30건) 및 무음 시각 연출(Silent Creep) 구간입니다.

#### 표 7-2. 고신뢰(`high`) 실제 점프스케어 중 최저 확률 미탐 Top-10 (`top10_fn_high_confidence`)

| 순위 | `video_id` (Fold) | 작품명 | 시각 (`s`) | 윈도우 최대 `prob` | GBDT / DL 원시 `prob` | `rms_surge` | `hpss_harm` / `perc` | `visual_shock` / `vis_burst` | `yamnet_music` / `face_ratio` | 미탐 근본 원인 분류 |
|:---:|---|---|---:|---:|:---:|---:|:---:|:---:|:---:|---|
| 1 | `yt_VGQ2QHpsvbc` (F3) | *"SKINWALKER: Stranger in the Woods"* | 434.5 | **0.0016** | 0.069 / 0.056 | 0.175 | 5.05 / 4.87 | 0.096 / **10.00** | 0.001 / **0.000** | **무음 시각 기습(Silent Visual Reveal)**: 시각 급변은 최대치(`10.0`)이나 음향 타격이 없고 비인간 괴물이라 Haar 얼굴(`0.0`) 미탐지 |
| 2 | `yt_31a2EzUoWic` (F3) | *"KEEP OUT" \| Crypt TV* | 309.0 | **0.0020** | 0.063 / 0.108 | 0.077 | 6.28 / 1.64 | 0.101 / 4.21 | 0.047 / 0.000 | **직전 선행 소동(`299.0s` FP) 이후 상대 대조 마스킹**: 10초 전 이미 큰 고함이 터져 `contrast_rms` 및 `minus_med10` 무력화 |
| 3 | `yt_fRdk7RgTAH0` (F3) | *"Stop Dead" \| ALTER Horror* | 289.5 | **0.0030** | 0.047 / 0.139 | 0.075 | 0.29 / 0.53 | 0.033 / 3.19 | 0.006 / 0.049 | **정적 음향(Zero-Stinger) 공포 연출**: 음량·HPSS 급등이 거의 `0`인 순수 심리/시각 연출 |
| 4 | `yt_VGQ2QHpsvbc` (F3) | *"SKINWALKER: Stranger in the Woods"* | 355.5 | **0.0076** | 0.211 / 0.046 | **0.510** | 1.05 / 0.24 | 0.163 / **10.00** | **0.664** / 0.000 | **배경음악 마스킹(`yamnet_music = 0.664`)**: 강한 음악이 깔린 상태에서 스팅어가 묻히고 L2 음악 감산(`-0.077`) 작동 |
| 5 | `yt_bWWvVe3W0jc` (F3) | *"The Rougarou" \| ALTER* | 594.5 | **0.0089** | 0.161 / 0.110 | 0.235 | 27.24 / 17.48 | 0.038 / 3.35 | 0.166 / 0.000 | 지속 클라이맥스 구간 내 완만한 크리처 등장 |
| 6 | `yt__sOZcsC27ZE` (F1) | *"Tinglewood"* | 607.0 | **0.0101** | 0.188 / 0.052 | 0.315 | 1.03 / 0.93 | 0.078 / 2.79 | **0.857** / 0.000 | **강한 BGM 크레센도 마스킹(`yamnet_music = 0.857`)**으로 타격 대비율 희석 |
| 7 | `yt_mzXfhSkbXTE` (F3) | *"SCAMP \| Arrival" \| Crypt TV* | 1060.0 | **0.0121** | 0.191 / 0.130 | 0.407 | 11.81 / **77.15** | 0.132 / 3.51 | 0.325 / 0.000 | 종반부 연속 난투극 중 배경 충격 수준 상승으로 상대 돌출도 감소 |
| 8 | `yt_JKCjVyTSZ1I` (F3) | *"Prey" \| BLOODY CUTS* | 271.5 | **0.0137** | 0.111 / 0.247 | 0.288 | **0.00 / 0.22** | 0.018 / 2.62 | 0.010 / 0.042 | 고주파 화성 비명 없이 저주파 쿵 소리만 동반된 시각 암부 연출 |
| 9 | `yt_CoHcQaOaTYE` (F3) | *"Into The Devils Den: Wendigo"* | 144.0 | **0.0143** | 0.053 / **0.392** | 0.268 | 1.70 / 15.62 | 0.129 / 1.33 | 0.017 / 0.000 | DL은 원시 `0.392`로 감지했으나 화성 비명 부재로 GBDT(`0.053`)가 기각 |
| 10 | `yt_JKCjVyTSZ1I` (F3) | *"Prey" \| BLOODY CUTS* | 188.5 | **0.0182** | 0.095 / 0.042 | **0.000** | **0.03 / 0.03** | 0.129 / 1.60 | 0.018 / 0.000 | **완전 무음(`rms_surge = 0.000`) 배후 출현** *(참고: `medium` 포함 시 `1.0s`/`5.0s` 콜드스타트 미탐 추가 존재)* |

### 7.3 정직한 엔지니어링 한계 및 프로덕션 서빙 전 필수 점검 사항 (Honest Technical Gaps)
1. **무점프스케어 영상 오경보 목표 미달 (`zero_vid_fp = 23`건 vs 도전 목표 `≤ 18`건)**:
   - 기존 `32`건에서 `23`건(`105/123`편 무오탐)까지 줄였으나 여전히 목표 대비 5건이 초과됩니다. 특히 괴수 격투·슬래셔 액션 단편에서 `hpss_harm_hf_surge = 100.0` 상한 포화가 발생할 때 "기습 놀래킴(Startle)"과 "지속적 격투(Combat)"를 완벽히 분리하지 못합니다.
2. **`STFT-HPSS` 학습 추출(`hop=160, k=9`)과 고속 벤치마크 커널(`hop=320, k=7`) 간 정합성 검증 필수**:
   - 디스크의 [audio_refined_50ms.parquet](file:///e:/Data_analyze_jump_scare/new_version/data/audio_refined_50ms.parquet)(OOF F1 `0.4961` 산출 기준)는 `hop_length=160 (10ms), median_filter=(9,9)` 설정(`3.389 ms/step`, 총 E2E `21.408 ms`)으로 추출된 반면, `E2E ≤ 20.0 ms` 게이트 통과(`19.376 ms`)는 `hop_length=320 (20ms), median_filter=(7,7)` 고속화 커널(`1.357 ms/step`)로 측정되었습니다. 따라서 **실제 서빙 패키징 전 반드시 `hop=320, k=7`로 재추출한 피처에서도 동일한 OOF F1(`~0.496`)이 유지되는지 검증하거나 해당 설정으로 GBDT 부스터를 재적합해 Train-Serve 괴리 `0`을 확정**해야 합니다.
3. **`B = 2.0s` 결과는 `B = 4.0s` 학습 체크포인트의 Zero-Shot 우측 마스킹 수치**:
   - 표 5.4의 `B = 2.0s`(`0.4877`)는 `future_steps = 4`로 처음부터 재학습한 모델이 아니라 `future_steps = 8`로 학습된 `A2` 체크포인트의 후반 4스텝을 영벡터로 절단해 측정한 보수적 하한치입니다. 향후 `B = 2.0s` 저지연 모드를 정식 제품 옵션으로 제공할 경우 `future_steps = 4` 전용 체크포인트 학습이 권장됩니다.
4. **비인간 크리처 시맨틱 비전 부재 및 미검수 구간의 AI 라벨 잔여 노이즈**:
   - Haar Cascade는 괴물·유령·촉수·가면 형상을 전혀 인식하지 못하며(`max_face_area_ratio = 0.0`), ImageNet 분류용 `MobileNetV3-Small` 역시 어둠 속 크리처 실루엣의 공포 시맨틱을 이해하지 못해 **무음 시각 기습(`SKINWALKER 434.5s`, `Prey 188.5s`)**에 취약합니다. 또한 HITL 검수가 상위 100건에 국한되어 Fold 3 등의 미검수 구간에 미기재 실제 점프스케어(예: `Viral 645.0s`, `To The Marrow 289.0s`)와 모호한 `medium` 오기재 마크가 일부 잔존합니다.

### 7.4 차세대 SnapGuard v3.0 우선순위 로드맵
1. **[Priority 1 — 최고 ROI] 2차 표적 HITL 라벨 클렌징 (`~80`클립 추가 검수)**:
   - 미검수 `medium` 미탐 `30`건 + Fold 3 고확률 오탐 상위 `30`건 + Zero-JS 오탐 발생 `18`편의 `23`건을 웹 리뷰어로 30분 내 추가 검수하여 평가 노이즈 바닥(Noise Floor)을 완전히 제거합니다.
2. **[Priority 2 — 무음 시각 기습 및 `zero_vid_fp ≤ 15` 해결] 경량 제로샷 비전-언어 크리처 프로브 (`Track 2`)**:
   - `MobileCLIP-S0` 또는 양자화 `SigLIP-Base` 이미지 인코더에 사전 계산된 텍스트 프롬프트 축(*"terrifying monster face lunging out of darkness"* vs *"two people talking calmly"* vs *"action fight scene"*)의 코사인 유사도 및 `0.5s` 급등분을 단 4~6차원 스칼라로 추출하여 무음 시각 점프스케어와 몬스터 격투 오탐을 동시에 해결합니다.
3. **[Priority 3 — 서빙 무결성 완결] `50ms/HPSS` 로그 압축(`log1p`) 정규화 + `hop=320, k=7` 네이티브 정합 재학습**:
   - `hpss_harm_hf_surge` 및 `hpss_perc_surge`에 `np.log1p` 변환을 기본 내장하여 `100.0` 상한 클립 포화를 해소(DL 분기에도 안전 투입 가능)하고, `1.357 ms` 고속 커널과 학습 파이프라인을 100% 단일 코드로 통합합니다.

---

## 부록: 주요 검증 산출물 파일 인덱스
- **마스터 팩트 추출 스크립트**: [inspect_v22_master_facts.py](file:///e:/Data_analyze_jump_scare/new_version/src/inspect_v22_master_facts.py)
- **검증된 마스터 팩트 JSON**: [master_model_facts.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v22_hybrid/master_model_facts.json)
- **최종 하이브리드 파이프라인 스크립트**: [run_v22_hybrid_final.py](file:///e:/Data_analyze_jump_scare/new_version/src/run_v22_hybrid_final.py)
- **최종 5-Fold 스태커·보정·후처리 파라미터**: [v22_hybrid_stacker_5fold.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v22_hybrid/v22_hybrid_stacker_5fold.json)
- **최종 284,081행 OOF 예측 파케이**: [oof_v22_hybrid.parquet](file:///e:/Data_analyze_jump_scare/new_version/outputs/v22_hybrid/oof_v22_hybrid.parquet)
- **정제된 HITL 라벨 세트**: [labels_v2_hitl_cleaned.json](file:///e:/Data_analyze_jump_scare/new_version/data/labels_v2_hitl_cleaned.json)
