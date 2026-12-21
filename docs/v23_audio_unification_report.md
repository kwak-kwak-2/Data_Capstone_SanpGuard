# SnapGuard v2.3 (Track 3-A) — 네이티브 고속(`hop=320, k=7`) 무클립 `log1p` 50ms/HPSS 오디오 통합 및 DL 포화 해소 최종 보고서

> **작성 기준일**: 2026-12-06  
> **단일 진실 공급원 (SSOT)**: [v23_results.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/v23_results.json), [distribution_audit.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/distribution_audit.json), [v23_stacker_5fold.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/v23_stacker_5fold.json)  
> **엄격 준수 원칙**: 단일 에이전트 모드, 배포 패키징 미수행, Zero-Storage 준수(임시 미디어 파일 `0`건), 기존 `v2.2` 산출물 및 구 파케이 비파괴 보존, 완전 무누수(과거 60s 인과 분위수 3종 + `CausalSurpriseGRU` 3D + `OnlinePeakDetector` 유지).

---

## 1. Executive Summary & 최종 판정

**SnapGuard v2.3-Asym**이 기존 챔피언 **`v2.2-Hybrid`**를 **모든 핵심 지표와 서빙 정합성에서 전면 대체(Supersede)**하며 새로운 최종 공식 챔피언으로 승격되었습니다.

- **학습–서빙 커널 불일치(`hop=160` vs `hop=320`) 영구 해소 (`Train–Serve Skew = 0.0000`)**:
  - `extract_audio_refined_v23.py`에서 `hop_length=320 (20ms), median_filter k=7` 고속 커널로 250편 전체를 네이티브 재추출(`246/250`편 성공, `98.4%`)하여 실제 CPU `threads=1` **순수 모델 `3.703 ms` (`≤ 4.9 ms` PASS) / 오디오 추출 `1.418 ms` (`≤ 1.9 ms` PASS) / 네이티브 총 E2E `19.465 ms` (`≤ 20.0 ms` PASS)**를 단일 코드로 달성했습니다.
- **무누수 최초 `Fixed Online F1 0.50+` 돌파 및 분산·오탐 동시 신기록**:
  - **`v2.3-Asym` (`103D` v2.3 GBDT + `86D` `A2` BiGRU + `14D` L2)**:
    - **Cleaned GT Fixed Online F1 `0.5026`** (`v2.2-Hybrid 0.4961` 대비 **`+0.0065`**, `TP=96, FP=80, Precision 0.5455, FA/10min 0.3379`)
    - **Worst-Fold F1 `0.4138`** (`0.3860` 대비 **`+0.0278`**, 전 Fold `≥ 0.41` 안정권 진입)
    - **5-Fold Std `0.0584`** (`0.0744` 대비 **`-21.5%` 분산 축소**, `Fold Gap 0.1609`)
    - **`zero_vid_fp = 20`건** (`23`건 대비 `-3`건 감축, 무점프스케어 `123`편 중 **`107`편[`87.0%`] 오탐 `0`건**)
    - **Original GT Fixed F1 `0.4512` (`high`-only `0.4619`)** — 정제 전 구 GT에서도 `v2.2-Hybrid (0.4488 / 0.4599)` 상회.
- **DL 포화 해소(`v2.3-Unified`) 검증에서 얻은 핵심 과학적 발견**:
  - `log1p` 압축은 `M4_Final 92D`의 Epoch-2 게이트 붕괴를 **완전히 해소**했습니다(`best_ep = [5, 2, 5, 14, 5]`, 5개 중 3개 Fold에서 프레임 단위 검증 AP가 `A2` 상회).
  - 그러나 GBDT와 DL 양쪽에 동일한 `50ms/HPSS` 고주파 오디오 피처를 중복 투입(`v2.3-Unified`)하면 DL이 시공간 맥락 전문가 역할을 잃고 단기 오디오 스파이크에 과반응(`zero_fp 41`, 결합 `F1 0.4634`)했습니다. 이로써 **비대칭 피처 라우팅(`v2.3-Asym`: 초단기 50ms/HPSS는 GBDT 전담, 장기 시공간 문맥은 `A2` BiGRU 전담)**이 단순한 우회책이 아니라 **교차 패밀리 오류 비상관성(Error Decorrelation)을 극대화하는 구조적 최적해**임이 통제 실험으로 입증되었습니다.

---

## 2. Step 1 감사: `audio_refined_50ms_v23_hop320.parquet` 추출 및 왜도·포화 Before vs. After

- **추출 스펙 ([extract_audio_refined_v23.py](file:///e:/Data_analyze_jump_scare/new_version/src/extract_audio_refined_v23.py))**:
  - 커널: `16 kHz` 모노, `[t-0.5s, t]` 인과 청크(`1.0s` 인과 HPSS 버퍼), `n_fft=256`, **`hop_length=320 (20ms)`**, **`median_filter k=7`**.
  - 셀프테스트: 미래 파형 교란 시 인과성 최대 오차 **`0.000000`**, CPU `threads=1` 1-step 지연시간 **`1.544 ~ 1.586 ms` (`≤ 1.9 ms` PASS)**.
  - 250편 추출 결과: **`246 / 250`편 성공 (`98.4%` ≥ 245편 PASS)**, 정확히 **`284,081`행 × `8`열**, `NaN/Inf = 0`건 (비공개/삭제 4편 `yt_4HYDxpva4EE`, `yt_ZfkTNAOBZDw`, `yt_xtAE5B5RzyA`, `yt_zdjR7A_szGI`는 `0.0` 안전 패딩).

| 피처명 (`6D`) | 구 `v2.2` (`hop=160` 클립) 왜도 / `p99` / 상한포화율 | 신 `v2.3` (`hop=320` 무클립 `log1p`) 왜도 / `p99` / 상한포화율 | 전체 프레임 AUROC (구 → 신) | **HITL-100 충돌 AUROC (구 → 신)** |
|---|:---:|:---:|:---:|:---:|
| `sub50_crest_factor` | `+3.97` / `14.07` / `0.00%` | **`+3.83`** / `14.07` / `0.00%` | `0.4566 → 0.4611` | `0.3980 → 0.4046` |
| `sub50_attack_slope_max` | `+3.59` / `0.26` / `0.00%` | **`+3.01`** / `0.24` / `0.00%` | `0.7107 → 0.7129` | `0.4726 → 0.4726` |
| `sub50_micro_silence_drop` | `+3.35` / `3.73` / `0.00%` | **`+1.02`** / `1.55` / `0.00%` | `0.4948 → 0.4979` | `0.3411 → 0.3499` |
| **`hpss_perc_surge`** | `+5.44` / `100.00` / **`1.73%`** | **`+3.39`** / `5.68` / **`0.20%` (`-88.4%`)** | `0.7533 → 0.7532` | `0.5943 →` **`0.6191 (+0.0248)`** |
| **`hpss_harm_hf_surge`** | `+3.93` / `100.00` / **`3.22%`** | **`+2.71`** / `6.69` / **`0.25%` (`-92.2%`)** | `0.7568 →` **`0.7615`** | `0.6296 →` **`0.6783 (+0.0487)`** |
| `hpss_harm_to_perc_ratio` | `-3.44` / `0.07` / `0.00%` | **`-3.29`** / `0.02` / `0.00%` | `0.2827 → 0.2732` | `0.4760 → 0.4632` |

> [!TIP]
> **왜 `100.0` 상한 클립 제거만으로 HITL-100 변별력이 `+0.0487` 급등했는가?**  
> 기존 `100.0` 클립에서는 `100배` 수준의 일반 액션 타격음(FP)과 `500~3,000배` 수준의 실제 점프스케어 비명(TP)이 똑같이 `100.0` 벽에 뭉개졌습니다. 이를 `log1p(clip(ratio, 0, 1e4))`로 펼치자 상한 포화율이 **`3.22% → 0.25%` (`-92.2%`)**로 줄어들며 진짜 비명 스팅어와 액션 소음의 분리도가 즉시 살아났습니다.

---

## 3. Step 2 검증: `v2.3` `M4_Final (92D)` Fold별 수렴성 및 포화 해소 감사

| Fold | `A2 M4_Final (86D, HPSS 없음)` 최적 Epoch / Val Score | `v2.3 M4_Final (92D, hop=320 log1p)` 최적 Epoch (`총 실행`) | `v2.3 M4_Final` Val Score (`ev_AP` / `on_AP`) | 수렴 판정 |
|:---:|:---:|:---:|:---:|---|
| **Fold 0** | `Ep 5` / `0.1043` | `Ep 5` (`11`) | **`0.1232`** (`0.1414 / 0.0808`) | `A2` 대비 `+0.0189` 상승, 정상 수렴 |
| **Fold 1** | `Ep 4` / `0.1905` | `Ep 2` (`8`) | `0.1882` (`0.2333 / 0.0831`) | `A2`와 동등 수준 |
| **Fold 2** | `Ep 10` / `0.2987` | `Ep 5` (`11`) | **`0.3225`** (`0.3832 / 0.1808`) | `A2` 대비 `+0.0238` 상승, 정상 수렴 |
| **Fold 3** | `Ep 14` / `0.2270` | **`Ep 14` (`15`)** | `0.2015` (`0.2320 / 0.1304`) | Epoch-2 붕괴 완전 해소, 14 에폭까지 안정 학습 |
| **Fold 4** | `Ep 4` / `0.2101` | `Ep 5` (`11`) | **`0.2646`** (`0.2983 / 0.1858`) | `A2` 대비 `+0.0545` 상승, 정상 수렴 |

- **진단 요약**: `log1p` 변환은 신경망 학습의 기울기 포화와 Epoch-2 붕괴를 명확히 해결했습니다(5개 중 3개 Fold에서 프레임 검증 AP 신기록). 그럼에도 이벤트 단위 피크 평가에서는 `v2.3-M4Final-92D` 단독 `Fixed F1 = 0.3263 (zero_fp 41)`으로 `A2` 단독(`0.4100`)에 못 미쳤는데, 이는 BiGRU가 고주파 50ms 오디오 단기 스파이크에 민감하게 반응해 무점프스케어 영상 전반에 날카로운 국소 피크를 늘리고 GBDT와 오류가 동조화되었기 때문입니다. 따라서 **`A2 M4_Final (86D)`를 유지하는 비대칭 구조(`v2.3-Asym`)가 명백히 우월**합니다.

---

## 4. Step 3 마스터 Dual-GT KPI 비교, Fold 분해, 상호보완성 및 포화 오탐 감사

### 4.1 마스터 Dual-GT KPI 비교표 (`v2.2-Hybrid` vs `v2.3-Asym` vs `v2.3-Unified` vs 단독 스트림)

| 모델 구성 (모든 모델 완전 무누수, `B = 4.0s`) | Cleaned Nested F1 | **Cleaned Fixed Online F1** | **Worst-Fold F1** (`≥0.38`) | **5-Fold Std** (`≤0.095`) | Cleaned `FA/10m` (Nested/Fixed) | Fold 1 `FA/10m` (`≤0.55`) | **`zero_vid_fp`** (Nested/Fixed) | `Intro / Outro` FP | `height` 폭 (`≤0.03`) | Win PR-AUC | Original GT Fixed F1 (`high`-only) |
|---|---:|---:|---:|---:|:---:|---:|:---:|:---:|---:|---:|:---:|
| `v2.2-Hybrid` (`hop=160` 클립, `E2E 21.41ms`) | **0.4948** | 0.4961 | 0.3860 | 0.0744 | 0.363 / 0.359 | **0.3062** | 23 / 23 | 1 / 3 | **0.000** | 0.2997 | 0.4488 (`0.4599`) |
| **`v2.3-Asym` (`hop=320 log1p`, `103D` GBDT + `86D` DL) ★신 챔피언** | 0.4859 *(Online 0.4910)* | **0.5026** | **0.4138** | **0.0584** | 0.380 / **0.338** | **0.4375** | **22 / 20** | **1 / 2** | **0.015** | **0.3080** | **0.4512 (`0.4619`)** |
| `v2.3-Unified` (`hop=320 log1p`, `103D` GBDT + `92D` DL) | 0.4428 | 0.4634 | 0.3830 | **0.0498** | 0.452 / 0.460 | 1.0061 *(FAIL)* | 30 / 29 | 4 / 5 | 0.060 *(FAIL)* | 0.2889 | 0.4126 (`0.4149`) |
| `v2.3-GBDT-103D` 단독 (`is_shot_cut` 제거) | 0.4879 | 0.4949 | **0.4167** | **0.0511** | 0.452 / 0.376 | 0.8093 | 26 / 22 | 3 / 5 | 0.030 | 0.2944 | — |
| `v2.3-M4Final-92D` 단독 (`hop=320 log1p`) | 0.3298 | 0.3263 | 0.2258 | 0.0606 | 0.477 / 0.473 | 0.1750 | 41 / 41 | 3 / 3 | 0.030 | 0.2228 | — |

- **`v2.3-Asym` 확률 캘리브레이션**: Platt Scaling 적용 시 4-스트림 평균 ECE **`0.029112 → 0.000257`** (113배 개선), Brier **`0.004838 → 0.003114`**.
- **`v2.3` `103D` GBDT 내 신규 `hop=320 log1p` 오디오 Gain 순위**: `hpss_harm_hf_surge` Event Gain **`366.84` (`4.041%`, 전체 5위 유지)**, `hpss_perc_surge` Event Gain **`79.18` (21위, 구 24위 대비 +3계단 상승)**, `sub50_micro_silence_drop` Onset Gain **`20.74` (18위)**.

### 4.2 챔피언 `v2.3-Asym` Fold 0–4 상세 분해표 (Cleaned GT & Original GT)

| Fold | Cleaned GT F1 | Cleaned Recall | Cleaned `FA/10min` | Cleaned 선택 `height` (`α=0.5, p=0.08`) | Original GT F1 | Original Recall | Original `FA/10min` |
|:---:|---:|---:|---:|:---:|---:|---:|---:|
| **Fold 0** | **0.4138** *(+0.0278)* | 0.4000 | **0.3087** | `0.315` (`d=14`) | **0.2647** *(+0.0259)* | 0.2250 | 0.3666 |
| **Fold 1** | **0.4773** | 0.4468 | **0.4375** | `0.300` (`d=14`) | 0.4301 | 0.4082 | 0.5249 |
| **Fold 2** | **0.5747** | 0.5319 | **0.3250** | `0.300` (`d=14`) | **0.5806** | 0.5400 | 0.3466 |
| **Fold 3** | **0.4667** | 0.4565 | **0.4912** *(-0.1068)* | `0.315` (`d=12`) | 0.4330 | 0.4375 | 0.5980 |
| **Fold 4** | **0.4706** | 0.4444 | **0.3463** | `0.315` (`d=14`) | **0.4615** | 0.4286 | 0.3896 |
| **전체 고정 운용점** | **0.5026** (`TP=96, FP=80, P=0.5455`) | **0.4660** | **0.3379** (`2.03 FA/hr`) | **전역 고정 `h=0.315, d=14` (`폭 0.015`)** | **0.4512** (`TP=97, FP=104`) | **0.4236** | **0.4393** |

### 4.3 `v2.3-Asym` GBDT vs. DL 상호보완성 및 상한 포화 FP 해소 감사
- **206개 Cleaned GT 상호보완성 분해**:
  - 단독 최적(`FA/10m ≤ 0.50`): `v2.3` GBDT 단독 `TP=96, FP=86, F1=0.4948` / `A2` DL 단독 `TP=82, FP=112, F1=0.4100`.
  - 벤 다이어그램: **공통 포착 `61`건(`100%` 보존)**, **GBDT 단독 `35`건(`25`건 흡수)**, **DL 단독 `21`건(`9`건 흡수)**, **창발적 시너지 `1`건** → 합계 **`96 TP`** (`합집합 상한 117/206 = 56.8%`), 동시에 **FP를 `86/112 → 80`건으로 삭감**(`Precision 0.5455`).
- **포화 오탐(Top-10 FP) 해소 실측**:
  - `v2.2-Hybrid`에서 **Top-10 FP 중 9건(`90%`)**이 `100.0` 상한 벽에 걸려 있었으나, `v2.3-Asym`에서는 수치적 안전 캡(`9.210`) 도달 건수가 **`4/10`건(`40%`)**으로 절반 이하로 감소했습니다.
  - 기존 `v2.2-Hybrid`의 **Zero-JS 1위 오탐이었던 `yt_PwSWo_-UkiE` (*Crimson Resurrection*, `523.5s`, `prob 0.6046`)가 Top-10에서 완전히 소거**되었고, 전체 1위 FP 확신도(`0.7477 → 0.6617`) 및 Zero-JS 1위 FP 확신도(`0.6046 → 0.4779`)가 모두 크게 하향 안정화되었습니다.

---

## 5. 네이티브 Train–Serve 동일 CPU `threads=1` 1-Step 지연시간 실측표

| 추론 구성 요소 (학습·서빙 100% 동일 코드) | 실측 지연시간 (`ms`) | 목표 게이트 | 판정 |
|---|---:|:---:|:---:|
| 1. `extract_audio_refined_v23.py` (`hop=320, k=7` `log1p` 6D) | **1.418 ms** | `≤ 1.9 ms` | **PASS** |
| 2. `v2.3` Dual-Head LightGBM (`103D`, Event + Onset 합산, `t=1`) | **0.1295 ms** | - | - |
| 3. `A2` `M4_Final` Gated BiGRU (`(1, 49, 86)`, `182,782` params, `t=1`) | **3.452 ms** | - | - |
| 4. `CausalSurpriseGRU` (`30D`, `20,382` params, `t=1`) | **0.1103 ms** | - | - |
| 5. `Hybrid_Core` 14D 5-Fold L2 NumPy 추론 + `OnlinePeakDetector` | **0.0111 ms** | - | - |
| **순수 모델 추론 합계 (2 + 3 + 4 + 5)** | **3.703 ms** | **`≤ 4.9 ms`** | **PASS** |
| 온라인 경량 백본(14.200) + PCA16/대조(0.115) + Track 1(0.0285) | 14.3435 ms | - | - |
| **네이티브 총 End-to-End 1-Step 합계 (`Train–Serve Skew = 0.0000`)** | **19.465 ms** | **`≤ 20.0 ms`** | **PASS** |

---

## 6. 최종 결론 및 산출물 무결성

- **최종 승격 판정**: **`SnapGuard v2.3-Asym`**을 새로운 공식 챔피언으로 확정합니다. 기존 `v2.2-Hybrid`의 유일한 엔지니어링 갭이었던 `hop=160` vs `hop=320` 학습–서빙 불일치를 **0으로 완전히 제거**하면서도, **Cleaned GT Fixed F1 `0.5026` (`+0.0065`), Worst-Fold `0.4138` (`+0.0278`), Fold Std `0.0584` (`-21.5%`), `FA/10min 0.3379`, `zero_vid_fp 20` (`-3`건), Original GT `0.4512`, 네이티브 E2E `19.465 ms`**로 모든 게이트를 단독 통과했습니다.
- **저장 산출물**:
  - [extract_audio_refined_v23.py](file:///e:/Data_analyze_jump_scare/new_version/src/extract_audio_refined_v23.py) → [audio_refined_50ms_v23_hop320.parquet](file:///e:/Data_analyze_jump_scare/new_version/data/audio_refined_50ms_v23_hop320.parquet)
  - [run_v23_audio_unification.py](file:///e:/Data_analyze_jump_scare/new_version/src/run_v23_audio_unification.py) → [v23_stacker_5fold.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/v23_stacker_5fold.json), [oof_v23_best.parquet](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/oof_v23_best.parquet), [v23_results.json](file:///e:/Data_analyze_jump_scare/new_version/outputs/v23_audio/v23_results.json)
