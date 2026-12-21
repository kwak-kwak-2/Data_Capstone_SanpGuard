# 브라우저 미디어 파이프라인

YouTube 재생 중 **아직 재생되지 않은 MSE 데이터**를 복사하여 영상 프레임(AV1·VP9·H.264·HEVC)과 PCM 오디오(Opus·AAC)를 반복 전달하는 브라우저용 TypeScript 모듈이다. UMP 네트워크 응답을 직접 파싱하거나 미디어 다운로드 URL을 수집하지 않는다.

점프스케어 모델, 구간 분류, 정확한 사건 시점 추정, 경고·블러·음량 조절과 제품용 확장은 포함하지 않는다. `examples/mv3`는 초기 주입과 시작·중지 검증용이다.

## 설치와 검사

Node.js 24에서 검증했다. 런타임 외부 의존성은 없으며 TypeScript·esbuild·WebCodecs 타입·Playwright는 개발 도구다.

```sh
npm ci
npm run typecheck
npm run build
npm test
# 위 검사 전체
npm run check
```

`dist/index.js`(ESM)와 선언 파일이 생성된다. 다른 레포에서는 이 레포를 빌드한 뒤 `npm install ../media-pipeline` 등으로 가져올 수 있다. npm registry에 배포한 패키지는 아니다.

## 모듈 구조

| 모듈 | 역할 |
|---|---|
| `src/capture.ts` | MAIN realm의 MSE 메서드 훅, private byte copy, 원래 메서드 보존, 정리 |
| `src/parsers/mp4.ts` | 증분 fMP4 init·fragment 파싱, AV1·H.264(avcC)·VP9(vpcC)·HEVC(hvcC)·AAC(esds) 샘플·DTS·PTS·keyframe |
| `src/parsers/webm.ts` | 증분 EBML·Cluster 파싱, VP9·VP8 프레임(키프레임에서 프로필·비트 깊이), Opus 패킷·CodecDelay·종료 패딩 |
| `src/timeline.ts` | 연속 범위 교집합, keyframe/preroll을 포함하는 선행 구간 선택 |
| `src/decode.ts` | WebCodecs 디코딩, RGBA/PCM 추출, 선택적 축소·FPS 제한·리샘플 |
| `src/pipeline.ts` | 반복 스케줄러, epoch 폐기, 단일 작업 역압력, 상태 전달 |
| `src/export.ts` | 명시적 검증 요청 시 PNG·16-bit PCM WAV·측정 JSON 저장 |

## 사용 예제

반드시 페이지 **MAIN realm의 document_start**에 번들로 주입한다. ISOLATED content script에서 원형을 바꿔도 페이지의 MSE 호출을 잡는다고 가정하면 안 된다. 초기화 세그먼트를 놓쳤다면 새로고침이 필요하다.

```ts
import { createMediaPipeline } from '@kjg-capstone/media-pipeline';

const pipeline = createMediaPipeline({
  getPlayback() {
    const video = document.querySelector('video');
    const videoId = new URL(location.href).searchParams.get('v');
    if (!video || !videoId) return null;
    return {
      videoId, // 서명 URL이 아닌 불투명 ID: 영문/숫자/_/- 1~128자
      time: video.currentTime,
      seeking: video.seeking,
      drm: !!video.mediaKeys,
    };
  },
  windowSeconds: 1,
  intervalSeconds: 1,
  minLeadSeconds: 2,
  maxWidth: 320,
  maxHeight: 180,
  fps: 8,
  // sampleRate: 16000, // 생략하면 디코더 원래 샘플레이트
  onWindow(segment, signal) {
    if (signal.aborted) return;
    // 여기서 다른 레포의 모델에 메모리상의 배열을 전달한다.
    // 파일 저장 불필요. 이 예제에는 모델 구현이 없다.
    window.dispatchEvent(new CustomEvent('analysis-input', { detail: segment }));
  },
  onStatus(status) {
    // 상태 코드·시간·메모리 수치만 사용한다. 원시 native 오류나 URL은 기록하지 않는다.
  },
});

pipeline.start(); // 같은 인스턴스에서 중복 호출해도 훅을 다시 설치하지 않음
// pipeline.stop();
// pipeline.dispose();
```

다른 파이프라인이 같은 realm에 훅을 설치하면 `capture-already-installed`로 거부한다. `stop`은 타이머·대기 byte copy·인코딩 샘플을 비우고 소유한 훅만 복원한다. 중지 후 이미 재생 중인 영상에서 재시작하면 과거 init을 복원할 수 없으므로 새로고침해야 한다.

자체 MAIN 어댑터가 있으면 `start({capture:false})` 후 `ingest(CaptureEvent)`로 연결할 수 있다. 원본 BufferSource 자체나 인증 정보를 넘기지 않는다.

## 입력과 출력

입력은 SourceBuffer에 실제 전달되는 bytes와 MIME, SourceBuffer/MediaSource ID, append 순번, `timestampOffset`·append window·mode다. ID와 코덱은 런타임에서 얻는다. `timestampOffset`을 적용하고 지원하지 않는 sequence mode/부분 append-window는 명확히 거부한다.

`AnalysisWindow`는 다음 정보를 담는다. 시간 단위는 모두 영상 PTS 기준 **초**다.

| 항목 | 내용 |
|---|---|
| `videoId`, `windowId`, `epoch` | 영상·구간·세션 식별자 |
| `start`, `end` | 분석 구간의 시작·끝 |
| `frames[]` | 프레임별 `timestamp`, `duration`, `width`, `height`, packed `rgba` |
| `audio` | `start`, `sampleRate`, `channels`, 채널별 `Float32Array[] planes` |
| `playbackTime` | 디코딩·정렬 완료 시 재생 위치 |
| `leadSeconds` | 구간 시작 − 처리 완료 시 재생 위치 (모델 추론·콜백 시간 제외) |
| `processingMs`, `codecs` | 처리 시간과 실제 코덱 |

프레임의 실제 PTS를 유지하며 FPS 제한으로 선택되지 않은 프레임을 복제하지 않는다. 해상도 제한은 종횡비를 보존한다. PCM은 원래 채널 수를 보존하고, 샘플레이트 지정 시 windowed-sinc 필터로 변환한다. 볼륨 정규화·누락 구간 무음 채우기는 하지 않는다. 샘플 타임스탬프 반올림에서 최대 1샘플 허용 오차가 있고, 부족하면 짧게 자르거나 실패한다.

구간 라벨과 사건의 정확한 발생 시점은 다른 문제다. 이 모듈은 `start/end` 구간과 데이터만 제공하며 사건 시점을 생성하지 않는다.

## 반복 처리와 상태

- `windowSeconds`: 분석 구간 길이 (기본 2초).
- `intervalSeconds`: 다음 구간 시작 간격 (기본 2초). 길이보다 작게 설정한 겹침은 의도된 중첩이다.
- `minLeadSeconds`: 처리 완료 시에도 확보해야 할 최소 선행 시간 (기본 3초).
- `pollMs`: 새 공통 구간 재확인 간격 (기본 250ms). 새 append 때도 재확인한다.
- `maxDecodeSeconds`: keyframe에서 구간 끝까지 디코딩할 최대 길이 (기본 15초).
- `maxWidth`, `maxHeight`, `fps`, `sampleRate`: 출력 설정. 생략 시 원본을 보존하므로 고해상도에서는 출력 메모리 한도를 늘리거나 축소 설정을 지정해야 한다.

`waiting`, `insufficient`, `decoding`, `delivering`, `gap`, `unsupported`, `error`, `stopped` 상태를 제공한다. 예: `waiting-common-coverage`, `waiting-common-window-or-keyframe`, `capture-byte-limit`, `decoder-config-unsupported`, `drm-not-supported`.

상태의 `leadSeconds`는 대기·선택 시에는 캡처된 공통 범위 끝까지의 여유, 전달 시에는 출력 구간 시작까지의 여유다. 실제 모델 처리 예산은 **출력의 `leadSeconds`**를 기준으로 계산한다. 끊어진 범위를 길이 하나로 오해하지 않도록 상태 코드와 함께 해석한다.

디코딩/소비자 콜백은 한 번에 하나만 실행한다. 느린 콜백 중 들어온 타이머는 추가 작업을 쌓지 않는다. 성공·지연·콜백 오류 후에는 cursor를 전진시켜 같은 구간을 무한 반복하지 않는다. 데이터 부족은 오류 없이 대기하고 다음 append/poll에서 재개한다.

화질 자동 전환(같은 종류 트랙의 새 초기화 세그먼트)·`SourceBuffer.remove`·`abort` 는 epoch를 바꾸지 않는다.
샘플마다 자기 초기화 설정을 들고 있고, 다시 붙인 구간은 MSE 처럼 겹친 샘플을 바꿔 끼우며, 구간 안에서 설정이 바뀌면 키프레임에서 디코더를 다시 설정한다.
탐색·영상/MediaSource·MIME·시간 매핑 변경·캡처 누락 시 epoch를 바꾸고 작업의 AbortSignal을 중단한다. 외부 모델은 signal을 확인해 이전 결과를 폐기해야 한다. 소비자 Promise 자체를 강제 종료할 수 없으므로 소비자는 작업을 끝내야 하며, 끝내지 않으면 새 작업도 시작하지 않는다.

## 메모리 한도

- 인코딩 샘플·파서 잔여 bytes 통합 예산 기본 64MiB.
- 미처리 캡처 복사와 각 증분 파서 입력 상한 기본 8MiB, 캡처 이벤트 큐 최대 256개.
- 트랙 최대 4개, 트랙별 저장 샘플 20,000개, 한 파싱 작업 샘플 최대 10,000개.
- 디코딩 출력/PCM 임시 배열 예산 기본 32MiB, 디코더 flush 제한 기본 5초.
- 오래된 샘플은 제거하되 필요한 keyframe/Opus preroll은 보존한다. 한도 초과는 gap으로 보고하며 데이터가 누락된 것으로 취급한다.

이는 라이브러리의 payload·작업 개수 예산이며 브라우저의 JS 객체/네이티브 디코더 전체 RSS 상한은 아니다. 파싱·배열 복사 중 임시 버퍼가 추가로 필요하다. 소비자가 콜백 데이터를 무제한 저장하는 경우까지 제한하지 않는다. 캡처는 플레이어의 init·미디어 bytes를 private copy로 만들며 원본을 변경하거나 transfer하지 않는다.

## 로컬 실행과 파일 내보내기

FFmpeg(libaom-av1/libopus 인코더 포함)와 Chrome이 필요하다. 다음 명령은 테스트 패턴·사인파로 합성 미디어를 만들며 실제 영상 다운로드가 아니다.

```sh
npm run build
npm run fixtures
npm run example
# http://127.0.0.1:4188 에서 '미디어 재생'
npm run test:browser
```

`CHROME_PATH`로 실행 파일을 지정할 수 있다. 기본은 macOS Google Chrome 경로다. 자동화는 독립 headless 프로필을 사용한다.

`exportWindow(segment, save)`를 명시적으로 호출하면 각 프레임 PNG, 같은 구간의 interleaved 16-bit PCM WAV, 타임스탬프·코덱·완료 시 lead 등을 담은 JSON을 저장한다. `onWindow`는 planar float PCM을 그대로 받으며 WAV 양자화와 무관하다. WAV·PNG는 검증 부가 기능이다.

## MV3 테스트 확장

1. `npm ci && npm run build`.
2. Chrome 확장 관리에서 개발자 모드를 켜고 `examples/mv3`를 '압축해제된 확장 프로그램'으로 로드한다.
3. 공개 비DRM YouTube 영상을 **새로 열거나 새로고침**한다. 처음에는 활성화 상태다.
4. 툴바 아이콘으로 시작·중지한다. 재활성화할 때 초기 init을 확보하도록 새로고침한다.
5. 페이지 우클릭 메뉴의 '최근 디코딩 구간 PNG·WAV·JSON 저장'으로 검증 파일을 저장한다. 여러 다운로드 허용이 필요할 수 있다.

이 예제는 최근 구간 하나와 상태 40개만 보관한다. MAIN realm의 `kjg-media-window` 이벤트에도 실제 프레임·PCM을 전달한다. 실제 모델 레포에서는 DOM 메시지보다 모듈의 `onWindow`를 직접 사용하는 편이 소유권과 수명 관리가 명확하다.

```sh
# 수동 DevTools 없이 Playwright document_start 주입 확인 (설치 검증과 구분)
npm run test:youtube
# 실제 MV3 로드 확인: 확장 로드를 지원하는 Chrome for Testing/Chromium 사용
CHROMIUM_PATH="/path/to/chrome-for-testing" npm run test:mv3
```

기본 공개 테스트 영상은 Blender Foundation의 `Y-rmzh0PI3c`다. `test:youtube`는 `YOUTUBE_VIDEO_ID`로 변경 가능하다. 로그인·접근 제한·DRM 우회는 하지 않으며 접근 불가 시 실패로 기록한다. 자동화·확장 설치는 실행 환경에 따라 제한될 수 있다.

## 검증 결과

신규 실측 요약과 한계는 [docs/validation.md](docs/validation.md), 기계 판독 요약은 [docs/new-validation.json](docs/new-validation.json)에 있다. 과거 첨부 PoC는 [docs/poc-provenance.md](docs/poc-provenance.md)로 분리했다.

자동 테스트는 파싱·시간축·구간 선택·캡처 누락·역압력·중지/epoch·PCM·WAV를 검증한다. 이 결과를 YouTube 브라우저 성공으로 간주하지 않는다. 합성 미디어 테스트, 새 YouTube 주입 테스트, 실제 설치형 MV3 테스트도 각각 구분해 기록한다.

`artifacts/` 안의 새 PNG·WAV·측정 원본 JSON, 실제 영상과 대용량 캡처 파일은 Git에서 제외한다. 디버깅 편의를 위해 쿠키·헤더·토큰·서명 URL을 추가 기록하지 않는다.

## 미지원 범위와 알려진 한계

- 단일 video track: AV1·H.264(avc1/avc3)·VP9·HEVC (fMP4), VP9·VP8 (WebM). 단일 audio track: AAC (fMP4), Opus mono/stereo (WebM). 혼합 트랙 MP4·암호화(encv/enca)·WebM lacing·음수 DiscardPadding 등은 거부한다.
- H.264 B-프레임은 구간 끝 뒤에 표시되지만 먼저 디코딩해야 하는 참조 프레임까지 함께 넘긴다. WebM 영상 SimpleBlock 은 길이가 없어 BlockDuration/DefaultDuration 이 없으면 다음 프레임이 올 때까지 마지막 프레임을 보류한다.
- MAIN window MSE만 관찰한다. Worker MSE, ManagedMediaSource, DRM/EME는 지원하지 않는다. Worker 경로는 훅에 나타나지 않아 데이터 대기 상태가 지속될 수 있다.
- 초기화 세그먼트는 과거 SourceBuffer에서 역으로 꺼낼 수 없다. late hook·중지 후 재시작·누락 후 완전한 경계가 오지 않는 경우 새로고침이 필요하다.
- 손실 후 임의 바이트 탐색으로 경계를 추측하지 않는다. MP4는 다음 append의 명확한 박스 경계, WebM은 유효한 Cluster+Timestamp가 필요하다. absolute base-data-offset을 쓰는 MP4는 손실 후 안전한 복원이 안 되면 실패한다.
- 부분 append-window/sequence mode, 복잡한 편집 리스트·비정상/재정렬 타임스탬프, 임의의 세그먼트 덮어쓰기를 일반적으로 지원한다고 보장하지 않는다.
- sample-accurate A/V 정렬을 실제 플레이어의 출력과 독립적으로 검증하지 않았다. Opus preroll·CodecDelay·header pre-skip 처리는 포함하지만 모든 스트림의 정렬을 보장하지 않는다.
- 단일 공개 영상과 제한된 Chrome 버전 검증이다. YouTube가 다른 코덱/Worker 경로를 선택하거나 초기화 형식을 바꾸면 미지원/부족 상태가 날 수 있다.
- 모델 추론 지연, 사용자 QoE·성능 벤치마크·장시간 메모리 RSS·모든 탐색/품질 변경 조합은 검증하지 않았다. 모델 레포가 합류하면 전달 시점 lead에서 추론·대응 시간을 추가 차감해야 한다.
