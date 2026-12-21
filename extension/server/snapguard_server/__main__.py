"""python -m snapguard_server [--engine dummy | 모듈:함수] [--port 8765]

--engine 모듈:함수  →  그 함수를 인자 없이 불러 Engine을 만든다. 예) --engine m4_engine:create
"""
from __future__ import annotations

import argparse
import importlib

from .app import serve
from .engine import Engine


def load_engine(spec: str) -> Engine:
    if spec == "dummy":
        from .dummy import DummyEngine

        return DummyEngine()
    mod, _, fn = spec.partition(":")
    if not fn:
        raise SystemExit("--engine 은 'dummy' 또는 '모듈:함수' 형식이어야 합니다")
    engine = getattr(importlib.import_module(mod), fn)()
    if not isinstance(engine, Engine):
        raise SystemExit(f"{spec} 가 Engine을 돌려주지 않았습니다")
    return engine


def main() -> None:
    p = argparse.ArgumentParser(description="SnapGuard 로컬 판정 서버 (127.0.0.1 전용)")
    p.add_argument("--engine", default="dummy")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--require-origin", action="store_true", help="Origin 헤더 없는 요청(curl 등)도 거절")
    a = p.parse_args()
    engine = load_engine(a.engine)
    httpd = serve(engine, a.port, allow_no_origin=not a.require_origin)
    print(f"SnapGuard 로컬 서버: http://127.0.0.1:{a.port}  engine={engine.name}  lookahead={engine.lookahead_ticks}틱", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
