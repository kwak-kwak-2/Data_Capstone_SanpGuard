"""민재 M4_Ensemble 로컬 서버 엔진.  python -m snapguard_server --engine snapguard_m4:create

macOS 에서 torch 를 lightgbm 보다 먼저 불러오면 두 OpenMP 가 충돌해 세그폴트가 난다. 그래서 lightgbm 을 맨 먼저 불러온다.
"""
import lightgbm  # noqa: F401  반드시 torch 보다 먼저


def create():
    from .engine import create as _create

    return _create()
