# SnapGuard 로컬 판정 서버

확장이 YouTube 선행 버퍼에서 꺼낸 0.5초 틱(소리 + 프레임 1장)을 받아, 파이썬 모델로 점수를 매겨 돌려준다.
모델 경량화·JS 이식 없이 학습 때 쓴 파이썬 코드를 그대로 쓰기 위한 데모·실험용 구조다 (배포용은 브라우저 단독으로 옮길 예정).

```
[크롬 확장]  선행 버퍼 캡처 → 0.5초 격자 틱 (학습 ETL ffmpeg fps=2와 같은 프레임 선택)
     │  MAIN → bridge → background → POST http://127.0.0.1:8765/v1/ticks
     ▼
[이 서버]   Engine.new_session() → Session.push(tick) → 점수
     │
[크롬 확장]  점수 ≥ 기준(또는 alert=True)인 틱마다 차단 구간 예약 → 재생이 오면 차단
```

## 실행

```sh
cd server
pip install -r requirements.txt          # numpy (모델 쪽 의존성은 모델이 추가)
python -m snapguard_server               # 연결 확인용 가짜 모델(dummy)
python -m snapguard_server --engine m4_engine:create   # 실제 모델: 모듈:함수 (함수가 Engine을 돌려줌)
```

확장 팝업에서 **판정 → 로컬 서버**를 고르면 탭이 새로고침되고 서버로 판정한다.
상태 줄에 `로컬 서버 <engine 이름> · <처리 ms>`가 보이면 연결된 것이다. 서버가 꺼져 있으면 `server-unreachable`.

## 민재 M4_Ensemble 엔진 (`snapguard_m4/`)

팀원은 드라이브의 `크롬확장프로그램M4.zip` 을 `server/` 에 풀면 아래 1)·2) 를 건너뛸 수 있다 (루트 README '팀원 로컬 실행').

```sh
cd server
sh setup_m4.sh                      # .venv 생성 + 패키지 + lightgbm/torch OpenMP 충돌 해결 (macOS, brew 의 libomp 불필요)
# 1) 민재 번들(git에 안 올림)을 server/bundle/ 에: checkpoints/ models/ scalers_and_params/ contracts/ src/ samples/ reference_video_scores.csv
# 2) 민재 전체 압축본(Data_analyze_jump_scare.zip)을 풀고, 번들에 없는 M4_Final 전처리 값·Onset 사전 로짓을 뽑는다 → bundle/derived/
.venv/bin/python -m snapguard_m4.refit <압축 푼 곳>/Data_analyze_jump_scare/new_version
.venv/bin/python -m snapguard_server --engine snapguard_m4:create          # 5개 fold 평균
SNAPGUARD_M4_FOLDS=0 .venv/bin/python -m snapguard_m4.parity              # 민재 기준 점수와 대조 (기준 영상은 fold0 검증 영상)
```

- 학습 코드 함수(`bundle/src`)를 그대로 불러 피처를 만든다. 피처 이름·순서는 시작할 때 LightGBM 모델 5종과 대조한다.
- 파생 피처 24개(`derived.py`)는 민재 `build_causal_features.py`(15개)·`build_meta_desync_features.py`(9개)를 옮긴 것이다.
  (`build_trainGPU_v2.py` 는 학습 CSV 를 만든 코드가 아님.) 학습 CSV 250편 전체와 대조해 오차 0 (`av_corr_5s` 만 2e-4)
- `refit` 은 민재 `train_m4_final.prepare_fold_features` 와 같은 호출로 학습 fold 에서 RobustScaler·PCA 를 다시 맞춘다 (학습 안 함).
  그 값으로 각 fold 검증 영상을 다시 예측하면 민재 OOF 예측과 최대 차이 5e-5.
- 점수는 **17틱(8.5초) 늦게** 나온다: 기본 모델이 미래 8틱 + 파생 피처 1틱 선행, 스태커가 다시 미래 8틱.
- 2026-11-30 결과 (fold0, 기준 영상 `-712lIK9DE8` 541초)
  - 민재 학습 피처를 그대로 넣었을 때: 기준 점수와 상관 0.9992, 0.275 넘는 11틱 전부 일치 → 모델·스태커 부분은 같다
  - 실제 YouTube 디코딩부터 (`parity.py`): 상관 0.998, 평균 절대 차이 0.0012. 기준 11틱 / 우리 12틱 (두 점프스케어 구간 235초·439초 일치, 425.5초 1틱 추가). 틱당 40ms
  - 남은 차이는 실시간 전조 피처: 컷 검출·얼굴 수·jcut 이 학습 때 내려받은 파일과 지금 디코딩한 프레임이 조금 달라 상관 0.6~0.9
  - 확장 e2e (`ENGINE=server THRESHOLD=model`, VP9 영상 `-712lIK9DE8` 앞 30초): 점수 53개, 요청당 약 400ms(4틱), 선행 36초, 잘못 막음 0
- CC 데이터셋(민재 학습에 안 쓴 영상) 7편 점프스케어 근처 최고 점수: 0.367(넘음) / 0.258 / 0.175 / 0.098 / 0.034 / 0.025 / 0.010.
  기준 0.275 로는 1편만 잡힌다. 통합 문제가 아니라 모델 일반화 문제로 보임 (위 대조 결과)
- 자동화 브라우저 한계: Playwright 브라우저에서는 YouTube 가 앞부분 약 60초까지만 재생한다 (확장 없이도 같음). 실제 확인은 Chrome 에서 직접

## 모델 붙이기 (민재 작업 범위)

[`snapguard_server/engine.py`](snapguard_server/engine.py)의 `Engine`, `Session`만 구현하면 된다. 서버·확장 쪽은 건드릴 필요 없다.
예시는 [`dummy.py`](snapguard_server/dummy.py).

```python
from snapguard_server.engine import Engine, Session, SessionInfo, Score, Tick

class M4Session(Session):
    def __init__(self, models, info: SessionInfo): ...      # 영상 하나 동안 유지되는 상태 (링버퍼, GRU hidden, EMA 등)
    def push(self, tick: Tick) -> list[Score]:
        # tick.t            격자 시각 (0.0, 0.5, ...)
        # tick.audio        [t, t+0.5) 모노 float32, 22050Hz → 11025샘플
        # tick.frame        uint8 (H, W, 3) RGB, 최대 320x180 (가로세로비 유지)
        # 미래 8틱을 보는 모델이면 t+4.0 틱이 들어왔을 때 t의 점수를 돌려준다
        return [Score(t=..., score=..., alert=None)]

class M4Engine(Engine):
    name = "m4-ensemble-v1"
    lookahead_ticks = 8
    default_threshold = 0.275
    def __init__(self): ...                                  # 체크포인트·onnx 로딩 (한 번)
    def new_session(self, info: SessionInfo) -> Session:   # info.duration: 영상 전체 길이(초) 또는 None
        return M4Session(self.models, info)

def create() -> Engine:
    return M4Engine()
```

- 틱은 시간 순서대로, 빠짐없이 온다. 탐색·영상 전환·끊김이 생기면 서버가 새 Session을 만든다.
- `Score.alert`: 모델이 EMA + 피크 검출까지 해서 "여기가 점프스케어"를 직접 정하면 True/False로 준다. None이면 확장이 `score >= 기준`으로 판단한다.
- 점수가 늦게 나올수록 보호 여유가 줄어든다. 확장은 재생 위치보다 보통 15초 이상(최소 약 4초) 앞서 틱을 보내므로 미래 8틱(4초)까지는 괜찮다.
- 16kHz가 필요하면 Session 안에서 리샘플한다. 프레임 크기를 바꿔야 하면 `src/shared/constants.ts`의 `CAPTURE_MAX_WIDTH/HEIGHT`를 바꾼다.

## API

`GET /v1/health` → `{"ok": true, "api": 1, "engine": "...", "lookahead_ticks": 2, "default_threshold": 0.5}`

`POST /v1/ticks`

```json
{
  "session": "videoId:epoch:리셋번호:난수",
  "video_id": "Y-rmzh0PI3c",
  "duration": 634.5,
  "ticks": [
    { "t": 12.5, "sample_rate": 22050, "audio": "<base64 float32 little-endian 모노 11025개>",
      "frame": { "width": 320, "height": 134, "format": "rgba", "time": 12.708, "data": "<base64 RGBA>" } }
  ]
}
```

응답: `{"scores": [{"t": 11.5, "score": 0.03, "alert": null}], "restarted": false, "ms": 0.1, "engine": "...", "lookahead_ticks": 2, "default_threshold": 0.5}`

## 보안

- `127.0.0.1`에만 열린다.
- `Origin`이 `chrome-extension://`가 아니면 거절한다. 다른 웹사이트가 브라우저에서 이 서버를 부르는 것을 막는다.
- `Host`가 `127.0.0.1:포트`나 `localhost:포트`가 아니면 거절한다 (DNS 리바인딩 방지).
- `Origin`이 없는 요청(curl, 테스트)은 기본 허용이다. `--require-origin`으로 막을 수 있다.
- 요청 로그를 남기지 않는다. 받은 소리·프레임은 점수 계산에만 쓰고 저장하지 않는다.
  진단할 때만 `SNAPGUARD_LOG_SCORES=1` 로 켜면 세션 키·틱 시각·점수 숫자와 틱마다 입력 요약(소리 RMS·프레임 평균 밝기·크기)을
  표준 출력에 찍는다 (소리·프레임 자체는 여전히 안 남김). 오프라인 디코딩과 대조할 때 쓴다 (DRC 오디오를 이걸로 찾음).
- 남은 한계: 같은 컴퓨터의 다른 프로그램은 요청을 흉내낼 수 있다. 다만 점수를 받는 것 말고 할 수 있는 일은 없다.

## 테스트

```sh
python -m unittest discover -s tests -v            # 서버 단위 테스트 (가짜 모델)
python -m snapguard_server &                       # 서버를 켠 채로
cd .. && ENGINE=server UNMUTED=1 node scripts/e2e-youtube.mjs   # 실제 YouTube에서 서버 판정 → 차단 확인
```
