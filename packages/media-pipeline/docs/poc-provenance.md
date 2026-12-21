# 전달받은 PoC의 범위 (과거 기록)

입력: `youtube-buffer-poc.zip` (2026-11-02 실행 기록). 이 파일은 저장소에 복사하지 않는다.

- README, hook.js, demux.js, parse-tail.js, decode-test.js와 JSON 실행 기록을 확인했다.
- 공개 비DRM YouTube 단일 영상에서 `application/vnd.yt-ump` 응답을 관찰했다. UMP 자체는 파싱하지 않았다.
- MAIN realm의 `SourceBuffer.appendBuffer` 입력 복사 → AV1/fMP4, Opus/WebM demux → WebCodecs 디코딩 경로였다.
- 과거 기록: 영상 PTS 225.583333–226.583333초, 영상 24프레임, 오디오 55출력, 48kHz stereo. 처리 완료 시 paired lead 약 21.17초.
- 당시 48MiB 한도로 44회 복사 누락이 있었다. 이후 96MiB로 늘리고 완전한 컨테이너 경계부터 재개했다.
- 초기 훅이 늦어 init을 놓쳤고 SPA 영상 전환으로 새 init을 확보했다.
- 오디오 CodecDelay와 Opus pre-skip을 다뤘으나 렌더링된 플레이어와 sample-accurate 정렬을 독립 검증하지 않았다.
- 첨부 manifest는 **설치·검증되지 않은 예시**였다. 모델 추론, 알림, 완성형 확장 동작은 검증하지 않았다.

이 수치들은 새 모듈의 실행 결과나 성능 보장이 아니다. 신규 검증은 별도 문서와 `artifacts/`로 구분한다. 쿠키·인증·서명 URL 및 대용량 원시 로그는 추적하지 않는다.
