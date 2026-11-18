아래 명세와 고정 수식을 **단 하나의 변형·근사·생략 없이 100% 동일하게** 구현하여 `collect_urls.py`, `extract_features.py`, `merge_and_validate.py` 3개 파이썬 스크립트를 작성하고, 내 이름(`{이름}` — 영문/숫자/`_`만 사용, 공백·한글 금지)으로 데이터 수집 및 검증까지 실행해 줘.

## 1. 수집 도메인 및 필터링 규칙 (Crypt TV 스타일 서양 크리처 단편 전용)
- **수집 대상**: 영어권 **서양 크리처/괴물/악령 호러 단편 영화(`domain_type=short_film`)**만 수집한다.
  - **게임플레이(`gameplay`, `walkthrough`, `let's play`)는 전면 제외**한다.
  - 타겟 채널: `Crypt TV` (`@CryptTV`), `Bloody Cuts` (`@BloodyCutsFilms`), `Screamfest` (`@ScreamfestLA`, 크리처 키워드 필수), `David F. Sandberg` (`@ponysmasher`), `ALTER` (`@WatchALTER`, 크리처 키워드 필수).
  - 길이 제한: **`180초 ~ 1200초` (3분 ~ 20분 이내)** 단일 서사 단편만 허용.
  - 라이선스: YouTube Data API v3(`$YOUTUBE_API_KEY`) 조회 시 `videoLicense='creativeCommon'`을 우선 조회한 뒤 부족분을 `'any'`로 보충.
  - 비서양권 오디오 언어(`ja`, `ko`, `zh`, `th`, `vi`, `id`, `hi`) 제외, `liveBroadcastContent != "none"` 및 비공개 영상 제외.
- **절대 제외 키워드 (제목 또는 설명란 대소문자 무시 매칭 시 즉시 제외)**:
  `slow burn`, `psychological`, `liminal space`, `analog horror`, `ambience`, `asmr`, `trailer`, `teaser`, `compilation`, `supercut`, `full season`, `all episodes`, `top 10`, `all jumpscares`, `horror drama`, `behind the scenes`, `explained`, `reaction`, `gameplay`, `walkthrough`, `let's play`, `comedy`, `parody`, `fright hype`, `crypt tv culture`, `coming soon`
- **Zero-Storage 원칙**:
  - 다운로드한 임시 영상/오디오 파일은 피처 추출 완료 또는 오류 직후 `finally:` 블록에서 `os.remove()`로 즉시 영구 삭제한다.
  - `data/` 및 저장소 어디에도 `.mp4`, `.wav`, `.webm`, `.mkv`, `.m4a` 등 원본 미디어 파일을 남기지 않는다.

## 2. 표준 디렉토리 및 CSV 스키마 (팀원 간 100% 고정)
```text
data/
├── videos_meta.csv                  # meta_*.csv 병합 마스터
├── labels_master.csv                # labels_*.csv 병합 마스터
├── meta_{이름}.csv                  # 내가 수집한 영상 메타데이터
├── labels_{이름}.csv                # 내가 검수한 라벨
└── features/
    └── yt_{11자리_youtube_id}.csv   # 2 FPS 18D 피처 시계열
```

1. **`data/features/yt_{video_id}.csv` (20개 컬럼 순서 절대 고정)**:
   `video_id, timestamp_sec, rms, rms_drop, rms_deriv, attack_accel, sub_bass_ratio, bass_punch, hf_scream, hf_ratio, spectral_flux, spectral_crest, centroid_slope, ewma_diff_rms, flow_mag, flow_deriv, visual_shock, darkness, darkness_deriv, ewma_diff_flow`
   - `timestamp_sec`: `0.0, 0.5, 1.0, ...` (0.5초 간격 오름차순)
   - `NaN` 및 `inf` 절대 금지 (첫 프레임 미분/차분 값은 `0.0`).

2. **`data/meta_{이름}.csv` 및 `data/videos_meta.csv` (8개 컬럼 순서 절대 고정)**:
   `video_id, genre, domain_type, license_type, title, duration_sec, source_url, collected_by`
   - `video_id`: `yt_{11자리_ID}`
   - `genre`: `western_horror` 고정
   - `domain_type`: `short_film` 고정
   - `license_type`: `cc` 또는 `standard`
   - `source_url`: `https://www.youtube.com/watch?v={11자리_ID}`

3. **`data/labels_{이름}.csv` 및 `data/labels_master.csv` (9개 컬럼 순서 절대 고정)**:
   `video_id, source_url, deeplink_url, timestamp_sec, label_type, annotator_1, annotator_2, annotator_3, final_label`
   - `timestamp_sec`: 0.5초 단위 반올림
   - `deeplink_url`: `https://youtu.be/{11자리_ID}?t={max(0, int(timestamp_sec - 3))}`
   - `label_type`: `1` (실제 점프스케어) / `0` (Hard Negative)
   - `final_label`: 3인 중 2인 이상 합의 시 `1`, 아니면 `0`

## 3. 브라우저 JS/WASM 호환 고정 신호처리 수식 (절대 변경 금지)
`librosa` 및 OpenCV 고수준 광학흐름(`Farneback`, `PyrLK` 등) 사용을 **절대 금지**하고 아래 수식만 사용한다.

### 오디오 (ffmpeg로 Mono 22050Hz `f32le` PCM 디코딩, 영상 프레임 수×11,025 샘플에 맞춰 부족 시 0.0 패딩/초과 시 절단)
- `SR = 22050`, `SAMPLES_PER_FRAME = 11025` (0.5초), `N_FFT = 2048`, `HOP_LENGTH = 512`
- **주기적 Hann 윈도우 (Symmetric 아님!)**: `HANN[i] = 0.5 * (1.0 - cos(2.0 * pi * i / 2048))` (`i = 0..2047`)
- 각 0.5초 청크(`11,025` 샘플) 내부 STFT 시작 인덱스: `0, 512, 1024, ..., 8704` (패딩 없이 총 **18개 프레임**)
- 각 STFT 프레임에 `HANN` 적용 후 `rfft(n=2048)` 계산 → 파워 스펙트럼 `power = |X|^2 / 2048` → 18프레임 평균 `power_mean` (`1025` bins), 크기 스펙트럼 `mag_spec = sqrt(power_mean)`
- 주파수 대역(`FREQS = rfftfreq(2048, 1/22050)`):
  - `rms`: `sqrt(mean(chunk^2))`
  - `sub_bass_ratio`: `sum(power_mean[20 <= f <= 50]) / (sum(power_mean) + 1e-12)` (`total_energy == 0`이면 `0.0`)
  - `bass_punch`: `mean(power_mean[80 <= f <= 120])`
  - `hf_scream`: `mean(power_mean[2000 <= f <= 5000])`
  - `hf_ratio`: `sum(power_mean[2000 <= f <= 5000]) / (sum(power_mean) + 1e-12)` (`total_energy == 0`이면 `0.0`)
  - `spectral_flux`: `spec_norm = mag_spec / (||mag_spec||_2 + 1e-12)` 계산 후 직전 0.5초 프레임과의 L2 거리 `||spec_norm_t - spec_norm_{t-1}||_2` (`t=0`은 `0.0`)
  - `spectral_crest`: `max(power_mean) / (mean(power_mean) + 1e-8)`
  - `centroid`: `sum(FREQS * mag_spec) / (sum(mag_spec) + 1e-12)` (`sum(mag_spec) == 0`이면 `0.0`)
  - `centroid_slope`: `df['centroid'].diff().fillna(0.0)`
  - `rms_drop`: `(df['rms'].rolling(window=10, min_periods=1).max() - df['rms']).clip(lower=0.0)`
  - `rms_deriv`: `df['rms'].diff().fillna(0.0)`
  - `attack_accel`: `df['rms_deriv'].diff().fillna(0.0)`
  - `ewma_diff_rms`: `df['rms'].ewm(alpha=0.60, adjust=False).mean() - df['rms'].ewm(alpha=0.15, adjust=False).mean()`

### 비디오 (`ffmpeg -vf fps=2,scale=160:90:flags=bilinear -pix_fmt rgb24`)
- BT.601 Grayscale 정규화(`0.0 ~ 1.0`): `gray = (0.299 * R + 0.587 * G + 0.114 * B) / 255.0`
- `darkness`: `1.0 - mean(curr_gray)`
- `visual_shock`: `t=0`은 `0.0`, `t>=1`은 `mean(|curr_gray - prev_gray|)`
- `flow_mag`: `t=0`은 `0.0`, `t>=1`은 `160x90` 기준 `BLOCK_SIZE = 8`, `SEARCH_RANGE = 4`로 경계 여백 4px 제외 내부 `10x19 = 190`개 블록(`y0 in [4,12,...,76]`, `x0 in [4,12,...,148]`)에 대해 단일 스케일 블록 매칭 SAD(`sum(|curr_block - prev_shifted_block|)`) 계산.
  - 탐색 오프셋 `(dy, dx) in [-4..4] x [-4..4]`는 `(sqrt(dy^2+dx^2), dy, dx)` 오름차순으로 정렬하여 `(0, 0)`을 먼저 검사하고, `sad < best_sad - 1e-9`일 때만 갱신해 정적/암전 구간이 정확히 `0.0`이 되도록 고정. 190개 블록의 최적 `sqrt(dy^2 + dx^2)` 평균값을 `flow_mag`로 사용.
- `flow_deriv`: `df['flow_mag'].diff().fillna(0.0)`
- `darkness_deriv`: `df['darkness'].diff().fillna(0.0)`
- `ewma_diff_flow`: `df['flow_mag'].ewm(alpha=0.60, adjust=False).mean() - df['flow_mag'].ewm(alpha=0.15, adjust=False).mean()`

## 4. 구현 및 검증 지시
1. `collect_urls.py`: `--api-key` 또는 `$YOUTUBE_API_KEY`, `--max-shorts`, `--min-duration 180`, `--max-short-sec 1200`, `--cc-only`, `--append` 지원. `url,domain_type,license_type` 형식으로 `urls.txt` 저장.
2. `extract_features.py`: `--urls`, `--collected-by`, `--strict-filter`, `--skip-existing` 지원. `data/features/yt_{id}.csv`와 `data/meta_{collected_by}.csv` 저장 및 임시 파일 즉시 `os.remove()`.
3. `merge_and_validate.py`: `meta_*.csv` → `videos_meta.csv`, `labels_*.csv` → `labels_master.csv` 병합, 2인 이상 합의 `final_label` 재계산, 3인 평가 Fleiss' Kappa($\kappa$) 출력, 모든 피처 CSV의 20개 컬럼/`NaN`·`inf`/0.5초 간격/Zero-Storage(`.mp4`·`.wav` 잔존 여부) 검증.
