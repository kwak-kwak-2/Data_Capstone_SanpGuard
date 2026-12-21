# 검증 기록

## 추가 (2026-11-30): VP9·H.264·AAC 지원

- 자동 테스트 27개 통과 (`tests/codecs.test.mjs`: avcC/vpcC/esds 설정, WebM VP9 키프레임·프레임 길이, VP9 키프레임 프로필 / `timeline.test.mjs`: H.264 B-프레임 참조 포함).
- Google Chrome 158 headless, `NO_EXPORT=1 FORCE_CODEC=… node scripts/youtube-check.mjs` (파일 저장 없음, 숫자만). `FORCE_CODEC` 는 `MediaSource.isTypeSupported` 에서 다른 코덱을 숨겨 YouTube 가 그 형식을 주게 한다.
  - `-712lIK9DE8` (AV1 없음): h264 → `avc1.4D401E` + `mp4a.40.2` 44.1kHz, vp9 → `vp09.00.51.08…` + Opus. 각각 1초 구간 3개 전달
  - `Y-rmzh0PI3c`: av1 → `av01.0.04M.08` + Opus, h264 → `avc1.4D4015` + `mp4a.40.2`. 각각 구간 3개
- 확장 e2e (Playwright Chromium, H.264 없는 빌드라 YouTube 가 VP9 를 줌): `-712lIK9DE8` 30초, 틱 87개·차단 구간 7개·구간 안 106샘플 모두 보호·누수 0 (E2E PASSED). 이전에는 `waiting-single-audio-video-pair` 로 보호 불가였음.


검증일: 2026-11-07. 이 문서는 신규 모듈 실행 결과다. 2026-11-02 첨부 PoC의 약 21초 수치는 [별도 문서](poc-provenance.md)에만 기록한다.

## 자동 검사

- 자동 테스트 23개 통과. Node.js 24.11.0에서 `npm run typecheck`, `npm run build`, `npm test`, `npm run check` 실행.
- src뿐 아니라 MV3 TypeScript 예제도 타입 검사한다.
- 파서의 바이트 단위 분할, 초기화 누락, 잘못된 박스 길이, WebM lacing 거부, CodecDelay·DiscardPadding을 확인했다.
- 공통 연속 범위·keyframe·최소 선행 시간·cursor, 중복 샘플·다른 데이터 덮어쓰기 거부, PCM trim/gap/출력 예산을 확인했다.
- 원본 append 인자·ArrayBuffer 소유권·native 예외 보존, 중복 훅 거부·복원, 트랙 제거를 확인했다.
- 단일 작업 역압력, 콜백 AbortSignal, 중지·탐색·영상 ID 변경, encoded byte limit, 디코더 timeout·출력 예산, 초기 timestampOffset, DRM 거부·새 영상 복구, WAV 헤더를 확인했다.

자동 테스트의 WebCodecs·MSE 일부는 mock이다. 자동 테스트 통과 자체는 Chrome/YouTube 재생 성공의 증거가 아니다.

## 실제 브라우저 실행

### 1. 로컬 합성 AV1/fMP4 + Opus/WebM

- Google Chrome headless 157, 독립 프로필, localhost 보안 컨텍스트.
- FFmpeg로 만든 16초 테스트 패턴과 사인파를 실제 MSE에 append하고 WebCodecs로 디코딩했다.
- 1초 길이 구간 3개를 반복 출력했다. 최근 구간의 PNG 8장, WAV 1개, JSON 1개를 저장했다.
- `stop` 후 상태는 stopped, 추적 retainedBytes는 0이었다.
- 파일: `artifacts/new-local/`. 실제 PNG·WAV는 Git 제외.
- 초기 합성 fixture는 사용한 FFmpeg/libaom 조합이 empty_moov에 불완전한 av1C를 기록해 native MSE 재생이 실패했다. 인코딩 후 fMP4로 remux하도록 생성 스크립트를 고쳤고, 완전한 av1C 검사를 추가한 뒤 재검증에 성공했다.

### 2. 새 YouTube document_start MAIN 주입

- 공개 비DRM 테스트 영상: `Y-rmzh0PI3c` (Blender Foundation, Cosmos Laundromat).
- Google Chrome headless 157, 비로그인 임시 프로필.
- Playwright `addInitScript`로 MAIN realm 초기 주입. **이 실행 자체는 MV3 설치 검증이 아니다.**
- 1초 구간 3개: 20.333–21.333초, 21.333–22.333초, 22.333–23.333초.
- 마지막 구간: 완료 기준 lead 19.419885초, PNG 8프레임, 48kHz stereo PCM 48,000 frames/channel.
- AV1 codec `av01.0.04M.08`, Opus. PNG 8장·WAV·JSON 저장.
- 파일: `artifacts/new-youtube/`.

### 3. 실제 로드한 MV3 예제

- Chrome for Testing headless 153, 새 임시 프로필에 `examples/mv3`를 로드했다. 개인 Chrome 프로필·쿠키를 사용하지 않았다.
- manifest의 MAIN document_start + ISOLATED 브리지 + service worker가 실행됐다. DevTools 수동 스크립트 실행이 아니다.
- 같은 공개 비DRM 영상에서 구간 12개가 반복 전달됐다.
- 검증용 export 구간: 26.291667–27.291667초. PNG 8장, 48kHz stereo WAV 1초, 측정 JSON.
- export 구간의 완료 기준 lead 16.192026초, 파이프라인 처리 29.8ms. 모델 추론·파일 저장 시간은 포함하지 않는다.
- export 중에도 반복 전달이 계속되어 중지 직전 마지막 구간은 35.291667–36.291667초, lead 24.153974초였다. **이 값과 실제 export 구간의 측정값을 혼동하지 않는다.**
- 저장소 설정 브리지로 중지 후 구간 수 12개 유지, retainedBytes 0. 재생 위치는 11.156892초 → 11.916371초로 진행했다.
- 재활성화 + 새로고침 후 새 세션에서 구간 2개가 전달됐다.
- 툴바 클릭 자체는 자동화하지 않았다. 툴바와 같은 저장소 변경 경로 및 재활성화 후 reload 경로를 검증했다.
- 파일: `artifacts/new-mv3/`. 설정: window 1초, interval 1초, minLead 2초, 최대 320×180, 8fps, 원본 샘플레이트 유지.

위 숫자는 단일 영상·실행의 관측값이다. 일반 성능, 모든 YouTube 영상, 모델 실행 시간, 무손실 QoE를 보장하지 않는다. 새로운 실행은 과거 PoC와 분리했고 정적 요약은 [new-validation.json](new-validation.json)에 있다.

## 독립 확인

- 실제 export PNG를 열어 영상 프레임을 확인했다.
- FFprobe로 YouTube export WAV의 48kHz, stereo, 1.000000초를 확인했다.
- 파이프라인이 계산한 타임스탬프와 실제 플레이어의 오디오·비디오 출력을 독립적인 기준 장치로 비교한 sample-accurate 검증은 하지 않았다.
- 자동 테스트는 탐색/손실/시간 매핑 reset을 다루지만, 실제 YouTube의 모든 seek·품질 변경·광고·SPA 전환 조합을 검증한 것은 아니다.

## 제외 범위

모델 추론·점프스케어 분류·사건 시점 추정·음량 조절·블러·경고·제품용 팝업, DRM 및 접근 제한 우회, UMP 자체 파싱, Worker MSE, 장시간 RSS 벤치마크, 다수 기기/영상 성능 평가는 수행하지 않았다.

## 최종 코드 재검증

커밋 `70d23fb` 내용으로 MV3를 새 임시 프로필에 다시 로드했다. `artifacts/new-mv3-final-verified/`에 초기 실행과 별도로 저장했다.

- 반복 구간 7개, 중지 후 7개 유지, 재활성화+reload 후 2개.
- export 구간 25.291667–26.291667초, 완료 기준 lead 15.940212초, 처리 35.00ms.
- PNG 8장 + WAV + JSON = 10개. PCM 48000Hz, 2채널, 48000 frames/channel.
- 이 재검증 역시 단일 공개 비DRM 영상이며 툴바 직접 클릭이나 sample-accurate 렌더링 대조를 추가 검증한 것은 아니다.
