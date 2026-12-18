# Western Creature Horror ETL 팀원 공유용 가이드 & AI 마스터 프롬프트

> **팀원 협업 최우선 원칙:**  
> 1. **가장 확실한 방법**: 저장소(`Snap_Guard_V5`)에 올라간 `collect_urls.py`, `extract_features.py`, `merge_and_validate.py`와 `urls.txt`를 그대로 `git pull` 받아 실행하면 수치 오차가 **0.0**입니다.  
> 2. **다른 AI 모델(GPT / Claude / Gemini / Cursor)로 각자 코드를 생성·실행해야 할 경우**: 아래 **[복붙용 AI 마스터 프롬프트]** 전체를 그대로 복사해 입력하면, 동일한 디코딩·신호처리·스키마·필터 기준으로 **오차 $10^{-10}$ 이내**의 동일한 `data/` 산출물이 생성됩니다.

---

## 사전 준비 (팀원 공통 환경)

```powershell
pip install numpy pandas requests yt-dlp imageio-ffmpeg
$env:YOUTUBE_API_KEY="본인의_YouTube_Data_API_v3_키"
```

- `{이름}`은 반드시 **영문 소문자/숫자/`_`**만 사용합니다 (공백·한글 금지, 예: `minjae`, `jimin`).
- 기존 팀원이 수집한 `urls.txt`가 있다면 같은 폴더에 둔 상태에서 `collect_urls.py --append`를 실행해 중복을 방지합니다.

---

## 복붙용 AI 마스터 프롬프트

````markdown
아래 명세와 고정 수식을 **단 하나의 변형·근사·생략·라이브러리 대체 없이 100% 동일하게** 구현하여 `collect_urls.py`, `extract_features.py`, `merge_and_validate.py` 3개 파이썬 스크립트를 작성하고, 10초 합성 영상 Sanity Check와 내 이름(`{이름}` — 영문/숫자/`_`만 사용) 기준 실제 수집·추출·검증까지 한 번에 실행해 줘.

## 1. 수집 도메인 및 필터링 규칙 (Crypt TV 스타일 서양 크리처 단편 전용)
- **수집 대상**: 영어권 **서양 크리처/괴물/악령 호러 단편 영화(`domain_type=short_film`)**만 수집한다.
  - **게임플레이(`gameplay`, `walkthrough`, `let's play`)는 전면 제외**한다.
  - **타겟 채널 및 크리처 키워드 필수 여부**:
    - `Crypt TV` (`@CryptTV`, 채널 내 직접 조회이므로 크리처 키워드 필수 아님, 최대 60% 비중): 쿼리 `"Crypt TV Monster Universe" "Short Film"`, `"Short Monster Film" "Crypt TV"`, `"Featured Creature" "Short Film"`, `"Short Film" "Crypt TV"`, `Look-See OR Birch OR Mordeo OR Sunny`
    - `Bloody Cuts` (`@BloodyCutsFilms`, 필수 아님): 쿼리 `"Short Horror Film"`, `creature OR monster OR demon`
    - `Screamfest` (`@ScreamfestLA`, 크리처 키워드 필수): 쿼리 `"Short Horror Film" (creature OR monster OR demon)`
    - `David F. Sandberg` (`@ponysmasher`, 필수 아님): 쿼리 `"Horror Short"`
    - `ALTER` (`@WatchALTER`, 크리처 키워드 필수): 쿼리 `"Horror Short Film" (creature OR monster OR demon OR entity)`
    - 부족 시 일반 쿼리 Fallback (크리처 키워드 필수): `"short horror film" (creature OR monster OR demon OR "crypt tv")`
  - **크리처 필수 키워드**: `creature`, `monster`, `entity`, `demon`, `mimic`, `wendigo`, `skinwalker`, `beast`, `cryptid`
  - **길이 제한**: **`180초 ~ 1200초` (3분 ~ 20분 이내)** 단일 서사 단편만 허용.
  - **라이선스**: YouTube Data API v3(`$YOUTUBE_API_KEY`) 조회 시 `videoLicense='creativeCommon'`을 먼저 조회한 뒤 부족분을 `'any'`로 보충 (`relevanceLanguage='en'`, `regionCode='US'`).
  - **언어/상태 제외**: `defaultAudioLanguage` 또는 `defaultLanguage`가 `ja`, `ko`, `zh`, `th`, `vi`, `id`, `hi`로 시작하면 제외, `liveBroadcastContent != "none"` 및 비공개(`privacyStatus != "public"`) 영상 제외.
- **절대 제외 키워드 (제목 또는 설명란 대소문자 무시 매칭 시 즉시 제외)**:
  `slow burn`, `psychological`, `liminal space`, `analog horror`, `ambience`, `asmr`, `trailer`, `teaser`, `compilation`, `supercut`, `full season`, `all episodes`, `top 10`, `all jumpscares`, `horror drama`, `behind the scenes`, `explained`, `reaction`, `gameplay`, `walkthrough`, `let's play`, `comedy`, `parody`, `fright hype`, `crypt tv culture`, `coming soon`, `funny`, `sci-fi action`, `sci fi action`, `filmmaking`
- **Zero-Storage 원칙**:
  - 다운로드한 임시 영상/오디오 파일은 피처 추출 완료 또는 오류 직후 `finally:` 블록에서 `os.remove()`로 즉시 영구 삭제한다.
  - `data/` 및 저장소 어디에도 `.mp4`, `.wav`, `.webm`, `.mkv`, `.m4a` 등 원본 미디어 파일을 남기지 않는다 (`.gitignore`에도 차단 규칙 포함).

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
   `video_id, timestamp_sec, rms, rms_surge, rms_deriv, attack_accel, sub_bass_ratio, bass_punch, hf_scream, hf_ratio, spectral_flux, spectral_flatness, centroid_slope, ewma_diff_rms, flow_mag, flow_deriv, visual_shock, darkness, darkness_deriv, ewma_diff_flow`
   - `timestamp_sec`: `round(idx * 0.5, 1)` (`0.0, 0.5, 1.0, ...` 오름차순)
   - `NaN` 및 `inf` 절대 금지 (첫 프레임 미분/차분 값은 `0.0`).

2. **`data/meta_{이름}.csv` 및 `data/videos_meta.csv` (8개 컬럼 순서 절대 고정)**:
   `video_id, genre, domain_type, license_type, title, duration_sec, source_url, collected_by`
   - `video_id`: `yt_{11자리_ID}`
   - `genre`: `western_horror` 고정
   - `domain_type`: `short_film` 고정
   - `license_type`: `cc` 또는 `standard` (`urls.txt` 3번째 컬럼이 있으면 우선 사용)
   - `source_url`: `https://www.youtube.com/watch?v={11자리_ID}`

3. **`data/labels_{이름}.csv` 및 `data/labels_master.csv` (9개 컬럼 순서 절대 고정)**:
   `video_id, source_url, deeplink_url, timestamp_sec, label_type, annotator_1, annotator_2, annotator_3, final_label`
   - `timestamp_sec`: 0.5초 단위 반올림
   - `deeplink_url`: `https://youtu.be/{11자리_ID}?t={max(0, int(timestamp_sec - 3))}`
   - `label_type`: `1` (실제 점프스케어) / `0` (Hard Negative)
   - `final_label`: 3인 중 2인 이상 합의 시 `1`, 아니면 `0`

## 3. 디코딩 · 브라우저 JS/WASM 호환 고정 신호처리 수식 (절대 변경 금지)
- **금지 사항**: `librosa`, OpenCV 고수준 광학흐름(`Farneback`, `PyrLK`), `cv2.VideoCapture` 시킹 디코딩 사용을 **절대 금지**한다.
- **임시 스트림 다운로드**: `yt-dlp` (`format: "bestvideo[height<=480]+bestaudio/best[height<=480]/best"`, `merge_output_format: "mp4"`, `ffmpeg_location: shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()`)
- **오디오/비디오 디코딩 (`ffmpeg` 파이프 고정, `float64` 정밀도 연산)**:
  - 비디오: `ffmpeg -nostdin -hide_banner -loglevel error -i <media> -an -vf fps=2,scale=160:90:flags=bilinear -pix_fmt rgb24 -f rawvideo pipe:1`
  - 오디오: `ffmpeg -nostdin -hide_banner -loglevel error -i <media> -vn -ac 1 -ar 22050 -f f32le pipe:1` → `float64` 변환 후 즉시 `np.clip(audio, -1.0, 1.0)` 클리핑. 총 길이를 `n_frames * 11025`에 맞춰 부족하면 `0.0` 패딩, 초과하면 절단.

### 오디오 피처 (모든 연산은 `np.float64` 기준)
- `SR = 22050`, `SAMPLES_PER_FRAME = 11025`, `N_FFT = 2048`, `HOP_LENGTH = 512`, `NOISE_GATE_RMS = 0.005`
- **주기적 Hann 윈도우 (Symmetric `np.hanning` 금지!)**: `HANN[i] = 0.5 * (1.0 - np.cos(2.0 * np.pi * i / 2048))` (`i = 0..2047`)
- 각 0.5초 청크(`11,025` 샘플) 내부 원시 서브프레임 시작 인덱스: `0, 512, 1024, ..., 8704` (패딩 없이 총 **18개 프레임**, shape `(18, 2048)`)
- 각 STFT 프레임에 `HANN` 곱한 뒤 `np.fft.rfft(frames, n=2048, axis=1)` → `power = (|X| ** 2) / 2048` (shape `(18, 1025)`) → 18프레임 평균 `power_mean` (`1025` bins), `mag_spec = np.sqrt(power_mean)`
- 주파수 배열: `FREQS = np.fft.rfftfreq(2048, d=1.0 / 22050)`
  - `rms`: Hann 윈도우 적용 전 **원시 서브프레임** `raw_frames` 기준 `max_t(sqrt(mean(raw_frame_t ** 2)))` (18개 서브프레임 중 최댓값, 클리핑 덕분에 최대 `1.0`)
  - `sub_bass_ratio`: 각 서브프레임 `t`별 `(subframe_rms_t >= 0.005) & (total_t > 0.0)`이면 `sum(power[t, 20 <= f <= 50]) / (sum(power[t, :]) + 1e-12)`, 아니면 `0.0`으로 게이팅한 뒤 18프레임 평균
  - `bass_punch`: `sqrt(max_t(mean(power[t, (FREQS >= 80.0) & (FREQS <= 120.0)])))` (서브프레임별 대역 평균 파워 최댓값의 제곱근 — RMS 진폭 스케일)
  - `hf_scream`: `sqrt(max_t(mean(power[t, (FREQS >= 2000.0) & (FREQS <= 5000.0)])))` (서브프레임별 대역 평균 파워 최댓값의 제곱근 — RMS 진폭 스케일)
  - `hf_ratio`: 각 서브프레임 `t`별 `(subframe_rms_t >= 0.005) & (total_t > 0.0)`이면 `sum(power[t, 2000 <= f <= 5000]) / (sum(power[t, :]) + 1e-12)`, 아니면 `0.0`으로 게이팅한 뒤 18프레임 평균
  - `spectral_flux`: 무음 노이즈 게이트 적용 — `rms < 0.005`이거나 `||mag_spec||_2 <= 0`이면 `spec_norm = 0`(영벡터), 아니면 `spec_norm = mag_spec / (||mag_spec||_2 + 1e-12)`. 이후 `t=0`은 `0.0`, `t>=1`은 양의 변화량(Half-wave L2 Norm) `||np.maximum(0.0, spec_norm_t - spec_norm_{t-1})||_2`
  - `spectral_flatness`: `exp(mean(log(power_mean + 1e-12))) / (mean(power_mean) + 1e-8)`
  - `centroid`: `rms < 0.005`이거나 `sum(mag_spec) <= 0`이면 `0.0`, 아니면 `(sum(FREQS * mag_spec) / (sum(mag_spec) + 1e-12)) / 11025.0` (나이퀴스트 주파수 `SR / 2 = 11025.0 Hz`로 나누어 `[0, 1]` 정규화)
  - `centroid_slope`: `t=0`은 `0.0`, `t>=1`은 **현재 프레임과 직전 프레임이 모두 `rms >= 0.005`일 때만** `centroid[t] - centroid[t-1]` (`[-1.0, 1.0]` 범위), 그 외(무음 진입·탈출·지속 구간)는 `0.0`
  - `rms_surge`: `(df['rms'] - df['rms'].shift(1).rolling(window=10, min_periods=1).mean()).fillna(0.0).clip(lower=0.0)` (직전 5초 평균 대비 상승폭)
  - `rms_deriv`: `df['rms'].diff().fillna(0.0)`
  - `attack_accel`: `df['rms_deriv'].diff().fillna(0.0)`
  - `ewma_diff_rms`: `df['rms'].ewm(alpha=0.60, adjust=False).mean() - df['rms'].ewm(alpha=0.15, adjust=False).mean()`

### 비디오 피처 (`160x90`, `2 FPS`, `float64` 기준)
- BT.601 Grayscale 정규화(`0.0 ~ 1.0`): `gray = (0.299 * R + 0.587 * G + 0.114 * B) / 255.0`
- `darkness`: `1.0 - mean(curr_gray)`
- `visual_shock`: `t=0`은 `0.0`, `t>=1`은 `mean(|curr_gray - prev_gray|)`
- `flow_mag`: `t=0`은 `0.0`, `t>=1`은 `BLOCK_SIZE = 8`, `SEARCH_RANGE = 4`, `BLOCK_SAD_THRESHOLD = 0.32`로 경계 여백 4px 제외 내부 `10x19 = 190`개 블록(`y0 in [4,12,...,76]`, `x0 in [4,12,...,148]`)에 대해 단일 스케일 블록 매칭 SAD(`sum(|curr_block - prev_shifted_block|)`) 계산.
  - 각 블록에서 정지 위치 `(dy=0, dx=0)`의 `sad_zero`를 먼저 계산해 `best_sad = sad_zero - 0.32`, `best_mag = 0.0`으로 초기화한다. 이후 `(sqrt(dy^2+dx^2), dy, dx)` 오름차순으로 나머지 오프셋 `[-4..4] x [-4..4]`을 검사하며 `sad < best_sad - 1e-9`일 때만 갱신한다(즉, 정지 대비 SAD가 최소 `0.32` 이상 감소할 때만 실제 이동으로 인정해 암전·정지 압축 노이즈와 디코더 1 LSB 오차 차단). 190개 블록의 최적 `sqrt(dy^2 + dx^2)` 평균값을 `flow_mag`로 사용.
- `flow_deriv`: `df['flow_mag'].diff().fillna(0.0)`
- `darkness_deriv`: `df['darkness'].diff().fillna(0.0)`
- `ewma_diff_flow`: `df['flow_mag'].ewm(alpha=0.60, adjust=False).mean() - df['flow_mag'].ewm(alpha=0.15, adjust=False).mean()`

## 4. 스크립트 인터페이스 및 실행 검증 지시
1. `collect_urls.py`: `--api-key`, `--output`, `--max-shorts`, `--min-duration 180`, `--max-short-sec 1200`, `--cc-only`, `--append` 지원. `url,domain_type,license_type` 형식으로 `urls.txt` 저장.
2. `extract_features.py`: `--urls`, `--collected-by`, `--strict-filter`, `--skip-existing` 지원. 개별 URL 오류 시 임시 폴더를 삭제하고 다음 URL로 계속 진행하며 `data/meta_{collected_by}.csv`를 영상마다 즉시 갱신.
3. `merge_and_validate.py`: `meta_*.csv` → `videos_meta.csv`, `labels_*.csv` → `labels_master.csv` 병합, 2인 이상 합의 `final_label` 재계산, 3인 평가 Fleiss' Kappa($\kappa$) 출력, 모든 피처 CSV의 20개 컬럼/`NaN`·`inf`/0.5초 간격/Zero-Storage(`.mp4`·`.wav` 잔존 여부) 검증.
4. 구현 후 다음 순서로 실행하고 `STATUS: PASSED`를 확인해 줘:
   - `python collect_urls.py --output urls.txt --max-shorts 30 --append`
   - `python extract_features.py --urls urls.txt --collected-by {이름} --strict-filter --skip-existing`
   - `python merge_and_validate.py --data-dir data`
````
