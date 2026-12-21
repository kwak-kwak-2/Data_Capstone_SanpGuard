# SnapGuard - 선행 버퍼 기반 점프스케어 사전 차단 시스템
----------
## 프로젝트 배경 및 소개

공포 단편에서 점프스케어 직전의 정적은 긴장감을 만들고, 그 뒤 갑자기 튀어나오는 얼굴과 큰 효과음은 시청자에게 강한 충격을 줍니다. <br/>
이야기와 분위기를 즐기고 싶어도 갑작스러운 놀람 자극 때문에 시청을 포기하는 시청자가 많지만, 기존 동영상 플랫폼에는 점프스케어만 골라 막아 주는 기능이 없습니다. <br/>
사람이 수동으로 시점을 정리해 둔 외부 목록은 매일 새로 올라오는 유튜브 단편 영상에 대응할 수 없고, 볼륨을 미리 줄이거나 화면을 가리는 방법은 공포물 특유의 몰입감을 해칩니다. <br/><br/>

SnapGuard는 이 문제를 **스트리밍 플레이어의 선행 버퍼**로 해결합니다. <br/>
YouTube 플레이어가 재생 위치보다 미리 수신해 두는 선행 버퍼를 가로채어 분석하므로, 모델은 이미 버퍼에 도착한 구간의 소리와 화면을 확실히 보고 판정하면서도 시청자 재생 시점보다 먼저 음소거와 블러를 예약할 수 있습니다. <br/>
또한 저작권과 개인정보를 보호하기 위해 원본 영상과 소리를 파일로 저장하지 않는 Zero-Storage 원칙 위에서 메모리 내 처리만 수행합니다.

<br/>

-----------
## 과제 내용

본 프로젝트는 **데이터 구축·라벨링 파이프라인**, **다층 피처 및 비대칭 앙상블 탐지 모델**, **크롬 확장 기반 실시간 재생 제어**로 나누어 과제를 수행했습니다. <br/>
문화권과 장르에 따른 점프스케어 연출 차이를 통제하기 위해 서양 크리처 공포 단편 250편, 총 39.46시간 분량의 284,081개 구간을 0.5초 단위로 구축했으며, 49편 다중 평가자·AI 일치도 검증과 상위 충돌 100건 재검수를 거쳐 최종 206건의 정답을 확정했습니다. <br/><br/>

피처 설계에서는 0.5초 기본 음향·영상 18개 신호와 직전 3초 배경 대비, 섬광·암전 상쇄를 막는 절댓값 피처를 구성하고, 짧은 타격음과 비명을 구별하는 50밀리초 오디오 피처 6종 및 급침입을 포착하는 갑작스러움 피처 6종, `YAMNet`·`Silero VAD` 의미 피처, 놀람 오차를 결합했습니다. <br/>
모델은 짧은 오디오 급변을 전담하는 `103차원 LightGBM` 트리 분기와 20초 과거~4초 선행 버퍼의 긴 흐름을 전담하는 `86차원 양방향 GRU` 신경망을 비대칭으로 구성한 뒤, `14차원 단일 로지스틱 회귀` 스태커와 직전 시점 정점 후처리로 최종 경보를 확정합니다. <br/>
크롬 확장은 `MSE` 훅과 `WebCodecs`로 선행 버퍼를 메모리 디코딩해 로컬 판정 서버(`127.0.0.1`)에 전달하고, 점프스케어 직전 `[t-1.0s, t+1.5s]` 구간에 음소거와 블러를 자동 적용합니다.

-----------
## 개발 언어

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=Python&logoColor=white"/> <img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white"/> <img src="https://img.shields.io/badge/HTML5-E34F26?style=flat-square&logo=html5&logoColor=white"/> <img src="https://img.shields.io/badge/CSS3-1572B6?style=flat-square&logo=css3&logoColor=white"/>
<br/>

## 개발 도구 / 프레임워크
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white"/> <img src="https://img.shields.io/badge/LightGBM-02569B?style=flat-square&logo=leaflet&logoColor=white"/> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white"/> <img src="https://img.shields.io/badge/Chrome Extension-4285F4?style=flat-square&logo=googlechrome&logoColor=white"/> <img src="https://img.shields.io/badge/Visual Studio Code-007ACC?style=flat-square&logo=Visual Studio Code&logoColor=white"/>

## 외부 라이브러리 및 백본
- [LightGBM](https://github.com/microsoft/LightGBM) - 순간 음향·물리 급변 탐지 트리 모델
- [PyTorch](https://pytorch.org/) - 양방향 GRU 시공간 신경망 및 자기지도 놀람 오차 학습
- [YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) - 비명·숨소리·심장박동 등 12종 음향 이벤트 추출
- [Silero VAD](https://github.com/snakers4/silero-vad) - 대사 구간 및 침묵 지속 시간 추적
- [MobileNetV3](https://pytorch.org/vision/main/models/mobilenetv3.html) - 프레임 시각 임베딩 및 급침입 변화량 계산
- [W3C Media Source Extensions](https://www.w3.org/TR/media-source-2/) & [WebCodecs](https://www.w3.org/TR/webcodecs/) - 브라우저 선행 버퍼 캡처 및 무저장 메모리 디코딩

------
## 아키텍쳐

![architecture](docs/images/architecture.png)

<br/>

![model_pipeline](docs/images/model_pipeline.png)

<br/>

------
## 데모 영상

김정곽팀의 1분 시연 영상입니다. **00:12**, **00:25**, **00:50** 부근에서 화면과 소리가 사전 차단되고 다시 복원되는 모습을 확인할 수 있습니다.

https://github.com/user-attachments/assets/ab8020cd-b709-42ea-a808-50b9d5d8b314

<details>
<summary>크롬 확장 프로그램 설치 및 사용 방법 (<code>extension/</code>)</summary>

기본 모드는 **확장 내장 모델**로, 별도 서버 없이 음량과 화면의 급격한 변화를 규칙에 따라 감지합니다.

```sh
cd extension
npm ci
npm run build
```

1. Chrome 주소창에 `chrome://extensions`를 입력하고 **개발자 모드**를 켭니다.
2. **압축해제된 확장 프로그램을 로드합니다**를 눌러 빌드로 생성된 `extension/dist/` 폴더를 선택합니다.
3. YouTube 영상 페이지를 열거나 새로고침합니다. 플레이어 설정에 **안정적인 볼륨**이 있다면 꺼 주세요.
4. SnapGuard 팝업의 **차단 방식**에서 음소거와 화면 가리기를 선택할 수 있습니다.

</details>

<details>
<summary>로컬 판정 서버 실행 방법 (M4 / v2.3-Asym)</summary>

- **M4 로컬 서버 (`extension/server/`)**: 별도 모델 번들을 `extension/server/bundle/`에 배치한 뒤 `python -m snapguard_server --engine snapguard_m4:create`로 실행합니다.
- **v2.3-Asym 독립 추론 패키지 (`deploy/v23_asym_package/`)**: 5-Fold LightGBM(`103D`) + BiGRU(`86D`) + 전처리기·PCA(`16D`)·초기 로짓·14D 스태커가 모두 패키징되어 있으며, `python deploy/v23_asym_package/infer_v23_asym.py --self-test`로 즉시 동작을 검증할 수 있습니다.

</details>

------
## 결과 및 향후 개발 계획

### 결과
250편 전체 영상 단위 5겹 교차검증 결과, 정제 정답 206건 기준 무작위 기준선(`0.006~0.012`) 대비 40배 이상 높은 **Event F1 `0.5026`**(정밀도 `0.5455`, 재현율 `0.4660`)과 **10분당 오탐 `0.3379`회**를 달성했습니다. <br/>
다섯 개 검증 묶음 모두 Event F1 `0.4138 ~ 0.5747`의 안정적인 성능을 유지했고, 점프스케어가 없는 123편 중 **87.0%인 107편에서 오탐 0건**을 기록했습니다. <br/>
단일 스레드 CPU 환경에서 0.5초 1틱 전체 처리 시간은 **`19.465ms`**(순수 모델 추론 `3.703ms`)로 실시간 예산 `500ms`의 3.89%만 사용합니다. <br/>

![fold_f1](docs/images/fold_f1.png)

### 라벨링 신뢰도 및 장르 일반화 확장
- 더욱 높은 카파 지수의 라벨링 신뢰도를 확보하기 위해 다수 평가자 기준 정교화 및 AI 단독 표시 구간 재검수를 진행할 예정입니다.
- 현재 서양 크리처 호러에 한정된 데이터를 다양한 장르와 문화권으로 넓혀 공통 점프스케어 문법을 피처와 앙상블에 반영할 계획입니다.

### 제어 시점 정밀화 및 브라우저 단독 경량 실행
- 실제 점프스케어 시작 시각과 브라우저 음소거·블러 시작 시각의 오차를 정밀 측정해 선행 여유를 보정하고, 점수 강도별 단계적 완화 제어 및 사용자 평가를 진행할 예정입니다.
- 로컬 서버 없이 크롬 확장 단독으로 동작하도록 모델을 경량화할 계획입니다.

------
## 저장소 구조

```text
Data_Capstone_SanpGuard/
├── 26-2 캡스톤디자인-최종보고서_곽민재.docx                  # 최종 보고서 (학교 양식 1~5장 + 부록 A)
├── 26-2 캡스톤디자인-최종보고서_곽민재_한글버전.hwp          # 최종 보고서 HWP 버전
├── 캡스톤디자인_결과보고서_과제요약보고서_작성본.docx         # [양식 3·4] 과제 요약보고서 (DOCX)
├── 캡스톤디자인_결과보고서_과제요약보고서_작성본.hwp          # [양식 3·4] 과제 요약보고서 (HWP)
├── extension/                                                # 크롬 확장 프로그램 (TypeScript, MSE/WebCodecs, 로컬 서버)
│   ├── packages/media-pipeline/                              # 선행 버퍼 수집 및 WebCodecs 메모리 디코딩
│   ├── src/                                                  # 확장 본체 (main, detector, protect, popup)
│   ├── static/                                               # Chrome Manifest V3 및 팝업 UI
│   ├── server/                                               # 로컬 판정 서버 및 M4 연동 코드
│   └── tests/                                                # 확장·피처·차단 로직 테스트
├── deploy/v23_asym_package/                                  # v2.3-Asym 5-Fold 모델·전처리기·PCA·실시간 추론 패키지
├── docs/
│   ├── 캡스톤디자인_결과보고서_과제요약보고서_작성본.md      # 과제 요약보고서 마크다운본
│   ├── images/                                               # README 아키텍처·성능 그래프
│   └── ...                                                   # ETL, EDA, Kappa, LGBM 분석 보고서
├── src/                                                      # Zero-Storage ETL, 18D/42D 피처, 베이스라인, 검증
├── contracts/                                                # 5-Fold 분할 및 42D 피처 화이트리스트 계약
├── data/                                                     # 250편 물리 피처(2 FPS), 메타데이터, 라벨
├── modeling_info/modeling_share/                             # 최종 v2.3-Asym 모델, 50ms/HPSS, 급침입 피처, 학습/평가 코드
├── models/                                                   # Phase 0 LightGBM 베이스라인 모델
└── tests/                                                    # 파이프라인·모델 무결성 단위 테스트 (9건)
```
