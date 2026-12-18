# SnapGuard v2.3-Asym — Real-Time Jump-Scare Detection & Pre-Impact Cushioning

**SnapGuard v2.3-Asym**은 `2 FPS`(`0.5s` step) 스트리밍 환경에서 `Lookahead B = 4.0s` 유계 버퍼로 공포 영화 점프스케어를 사전 탐지하는 완전 무누수(Zero-Leakage) 멀티모달 모델입니다.

## 최종 모델 성능 (`v2.3-Asym`, Cleaned GT `206` Events)
- **Fixed Online F1 (`OnlinePeakDetector`, `h=0.315`)**: **`0.5026`** (`Precision 0.5455`, `Recall 0.4660`)
- **Worst-Fold F1**: **`0.4138`** | **5-Fold Std**: **`0.0584`**
- **오경보율 (`FA/10min`)**: **`0.3379`** (`zero_vid_fp = 20`, `107/123` 무점프스케어 영상 오탐 `0`건)
- **CPU `threads=1` 1-Step 지연시간 (`Train–Serve Skew = 0.0000`)**: 순수 모델 **`3.703 ms`** / 네이티브 E2E **`19.465 ms`**

## 디렉토리 구조

```text
new_version/
├── contracts/                  # 5-Fold 분할, 화이트리스트, 인과 Surprise 3D, Concept 타깃
├── data/                       # 250편 물리/시맨틱 CSV, hop=320 log1p 오디오, 정제 라벨, 임베딩(.npz)
├── docs/                       # v2.3 최종 보고서 & v2.2 마스터 기술 보고서
├── outputs/
│   ├── v22_step0/A2/           # A2 M4_Final Gated BiGRU (86D) 5-Fold 체크포인트 & OOF
│   └── v23_audio/              # v2.3 Dual-Head LightGBM (103D), 14D L2 스태커 JSON, 최종 OOF
├── reports/                    # HITL Top-100 검수 라벨 테이블
└── src/                        # 리팩토링된 학습·추출·평가·후처리 핵심 모듈 (21개)
    ├── models/m4_final.py      # M4FinalNet (Sigmoid Cross-Modal Gated Bounded BiGRU)
    ├── extract_audio_refined_v23.py
    ├── run_v23_audio_unification.py
    └── ...
```

## 주요 실행 명령어

```bash
# 1. v2.3 오디오 추출기 인과성 및 CPU threads=1 지연시간 셀프테스트
python src/extract_audio_refined_v23.py --self-test

# 2. v2.3 hop=320 log1p 분포 및 HITL-100 단변량 AUROC 감사
python src/extract_audio_refined_v23.py --audit-only

# 3. v2.3-Asym 전체 학습 · Dual-GT 평가 · CPU 벤치마크 재현
python src/run_v23_audio_unification.py
```
