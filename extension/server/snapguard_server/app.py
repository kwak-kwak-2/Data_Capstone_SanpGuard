"""로컬 판정 서버. 확장(background)이 0.5초 틱을 보내면 Engine으로 점수를 매겨 돌려준다.

- 127.0.0.1에만 열린다 (같은 컴퓨터 밖에서는 접속 불가).
- 다른 웹사이트가 이 서버를 부르지 못하게, 브라우저가 붙이는 Origin이 크롬 확장(chrome-extension://)일 때만 받는다.
  Host 헤더도 127.0.0.1/localhost만 받는다 (DNS 리바인딩 방지).
- 받은 소리·프레임은 메모리에서 점수 계산에만 쓰고 저장하지 않는다.
"""
from __future__ import annotations

import base64
import json
import threading
import traceback
import os
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .engine import Engine, Session, SessionInfo, Tick

API_VERSION = 1
MAX_BODY = 16 * 1024 * 1024
MAX_SESSIONS = 16
SESSION_IDLE_SEC = 600
ORDER_WAIT_SEC = 25.0  # 앞 틱 요청을 기다리는 최대 시간


class BadRequest(Exception):
    pass


def _b64(s: Any, what: str) -> bytes:
    if not isinstance(s, str):
        raise BadRequest(f"{what}: base64 문자열이 아님")
    try:
        return base64.b64decode(s, validate=True)
    except Exception as e:  # noqa: BLE001
        raise BadRequest(f"{what}: base64 해석 실패") from e


def parse_tick(d: Dict[str, Any]) -> Tick:
    try:
        t = float(d["t"])
        sr = int(d["sample_rate"])
        audio = np.frombuffer(_b64(d["audio"], "audio"), dtype="<f4").astype(np.float32)
        f = d["frame"]
        w, h, fmt = int(f["width"]), int(f["height"]), str(f["format"])
        raw = np.frombuffer(_b64(f["data"], "frame"), dtype=np.uint8)
        frame_time = float(f.get("time", t))
    except (KeyError, TypeError, ValueError) as e:
        raise BadRequest(f"tick 형식 오류: {e}") from e
    ch = {"rgba": 4, "rgb": 3}.get(fmt)
    if ch is None:
        raise BadRequest(f"지원하지 않는 프레임 형식: {fmt}")
    if raw.size != w * h * ch:
        raise BadRequest("프레임 크기가 width*height와 맞지 않음")
    if audio.size != round(sr * 0.5):
        raise BadRequest("오디오 길이가 0.5초가 아님")
    frame = raw.reshape(h, w, ch)[:, :, :3]
    return Tick(t=t, audio=audio, sample_rate=sr, frame=np.ascontiguousarray(frame), frame_time=frame_time)


class Sessions:
    """확장이 정한 session 키마다 Engine 세션 하나. 틱 순서가 어긋나면 새로 만든다."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.lock = threading.Lock()
        self.items: "OrderedDict[str, Tuple[Session, threading.Lock, List[float]]]" = OrderedDict()
        # 값: (세션, 세션 잠금, [마지막 틱 시각, 마지막 사용 시각])
        # 같은 세션 요청이 동시에 오면 (처음 선행 버퍼를 한꺼번에 보낼 때) 첫 틱 시각 순서대로 처리한다.
        # threading.Lock 은 도착 순서를 보장하지 않아, 순서가 바뀌면 "중간 틱 빠짐"으로 세션이 재시작됐다.
        self.order = threading.Condition()
        self.pending: Dict[str, List[float]] = {}

    def get(self, key: str, info: SessionInfo) -> Tuple[Session, threading.Lock, List[float]]:
        now = time.monotonic()
        with self.lock:
            for k in [k for k, v in self.items.items() if now - v[2][1] > SESSION_IDLE_SEC]:
                del self.items[k]
            item = self.items.get(key)
            if item is None:
                item = (self.engine.new_session(info), threading.Lock(), [float("-inf"), now])
                self.items[key] = item
                while len(self.items) > MAX_SESSIONS:
                    self.items.popitem(last=False)
            self.items.move_to_end(key)
            item[2][1] = now
            return item

    def drop(self, key: str) -> None:
        with self.lock:
            self.items.pop(key, None)


def handle_ticks(sessions: Sessions, body: Dict[str, Any]) -> Dict[str, Any]:
    key = body.get("session")
    if not isinstance(key, str) or not key or len(key) > 200:
        raise BadRequest("session 키가 없음")
    video_id = str(body.get("video_id", ""))[:100]
    duration = body.get("duration")
    duration = float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
    raw_ticks = body.get("ticks")
    if not isinstance(raw_ticks, list):
        raise BadRequest("ticks 배열이 없음")
    ticks = [parse_tick(d) for d in raw_ticks]
    info = SessionInfo(video_id=video_id, duration=duration)

    first = min((t.t for t in ticks), default=None)
    if first is not None:
        with sessions.order:
            sessions.pending.setdefault(key, []).append(first)
            sessions.order.wait_for(lambda: min(sessions.pending[key]) >= first, timeout=ORDER_WAIT_SEC)
    try:
        return _process(sessions, key, info, ticks)
    finally:
        if first is not None:
            with sessions.order:
                pend = sessions.pending.get(key, [])
                if first in pend:
                    pend.remove(first)
                if not pend:
                    sessions.pending.pop(key, None)
                sessions.order.notify_all()


LOG_SCORES = os.environ.get("SNAPGUARD_LOG_SCORES") == "1"


def _process(sessions: Sessions, key: str, info: SessionInfo, ticks: List[Tick]) -> Dict[str, Any]:
    session, lock, state = sessions.get(key, info)
    out = []
    restarted = False
    t0 = time.perf_counter()
    with lock:
        for tick in ticks:
            if tick.t <= state[0] + 1e-6:
                continue  # 이미 받은 틱 (재전송)
            if state[0] != float("-inf") and tick.t > state[0] + 0.5 + 1e-6:
                # 중간 틱이 빠짐 → 이 세션은 더 못 씀. 새로 시작
                sessions.drop(key)
                session, lock2, state = sessions.get(key, info)
                restarted = True
            out.extend(session.push(tick))
            state[0] = tick.t
    ms = (time.perf_counter() - t0) * 1000
    if LOG_SCORES:
        # 진단용 (SNAPGUARD_LOG_SCORES=1): 세션 키·틱 시각·점수 숫자만. 소리·프레임은 남기지 않는다
        tt = f"{ticks[0].t:.1f}~{ticks[-1].t:.1f}" if ticks else "-"
        sc = " ".join(f"{x.t:.1f}:{x.score:.3f}" for x in out)
        print(f"[ticks] {key} {tt}{' RESTART' if restarted else ''} {ms:.0f}ms | {sc}", flush=True)
        # 입력 요약 (오프라인 디코딩과 대조용): 틱 시각 / 소리 RMS / 프레임 평균 밝기 / 크기 / 프레임 시각 차이
        ins = " ".join(
            f"{k.t:.1f}:{float(np.sqrt(np.mean(np.square(k.audio, dtype=np.float64)))):.4f}/{float(k.frame.mean()):.1f}"
            f"/{k.frame.shape[1]}x{k.frame.shape[0]}/{k.frame_time - k.t:+.2f}"
            for k in ticks
        )
        print(f"[input] {key} {ins}", flush=True)
    return {
        "scores": [{"t": s.t, "score": float(s.score), "alert": s.alert} for s in out],
        "restarted": restarted,
        "ms": round(ms, 2),
    }


def make_handler(engine: Engine, sessions: Sessions, port: int, allow_no_origin: bool):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "SnapGuardLocal/1"

        def log_message(self, fmt: str, *args: Any) -> None:  # 요청 로그는 남기지 않음 (영상 ID 노출 방지)
            pass

        def _send(self, code: int, obj: Dict[str, Any]) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _allowed(self) -> Optional[str]:
            if self.headers.get("Host") not in hosts:
                return "host"
            origin = self.headers.get("Origin")
            if origin is None:
                return None if allow_no_origin else "origin"
            if not origin.startswith("chrome-extension://"):
                return "origin"
            return None

        def do_OPTIONS(self) -> None:  # 확장 background는 CORS 예비 요청이 필요 없다. 웹페이지 요청은 거절
            self._send(403, {"error": "forbidden"})

        def do_GET(self) -> None:
            bad = self._allowed()
            if bad:
                return self._send(403, {"error": f"forbidden-{bad}"})
            if self.path == "/v1/health":
                return self._send(200, {
                    "ok": True,
                    "api": API_VERSION,
                    "engine": engine.name,
                    "lookahead_ticks": engine.lookahead_ticks,
                    "default_threshold": engine.default_threshold,
                })
            self._send(404, {"error": "not-found"})

        def do_POST(self) -> None:
            bad = self._allowed()
            if bad:
                return self._send(403, {"error": f"forbidden-{bad}"})
            if self.path != "/v1/ticks":
                return self._send(404, {"error": "not-found"})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = -1
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": "body-size"})
            try:
                body = json.loads(self.rfile.read(n))
                if not isinstance(body, dict):
                    raise BadRequest("JSON 객체가 아님")
                res = handle_ticks(sessions, body)
            except BadRequest as e:
                return self._send(400, {"error": "bad-request", "detail": str(e)})
            except json.JSONDecodeError:
                return self._send(400, {"error": "bad-json"})
            except Exception as e:  # noqa: BLE001 — 모델 오류는 확장에 코드만 알린다
                traceback.print_exc()  # 서버 콘솔에만 (코드 위치, 영상 데이터 없음)
                return self._send(500, {"error": "engine-error", "detail": type(e).__name__})
            res.update(engine=engine.name, lookahead_ticks=engine.lookahead_ticks, default_threshold=engine.default_threshold)
            self._send(200, res)

    return Handler


def serve(engine: Engine, port: int = 8765, allow_no_origin: bool = True) -> ThreadingHTTPServer:
    sessions = Sessions(engine)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(engine, sessions, port, allow_no_origin))
    httpd.daemon_threads = True
    return httpd
