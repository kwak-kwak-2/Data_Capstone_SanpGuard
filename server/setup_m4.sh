#!/bin/sh
# M4 엔진용 파이썬 환경 만들기 (macOS, Apple Silicon 기준). server/ 에서 실행: sh setup_m4.sh
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3.13}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q -r requirements.txt -r requirements-m4.txt

# lightgbm 과 torch 가 서로 다른 libomp 를 불러오면 세그폴트가 난다.
# lightgbm 이 torch 안의 libomp 를 쓰도록 가상환경 안 라이브러리 경로만 바꾼다 (가상환경 밖은 안 건드림).
LIB=$(ls .venv/lib/python3*/site-packages/lightgbm/lib/lib_lightgbm.dylib)
if otool -L "$LIB" | grep -q "@rpath/libomp.dylib"; then
  install_name_tool -change @rpath/libomp.dylib @loader_path/../../torch/lib/libomp.dylib "$LIB"
  codesign -f -s - "$LIB"
fi
.venv/bin/python -c "import lightgbm, torch; w = torch.empty(8, 8); torch.nn.init.orthogonal_(w); print('M4 환경 OK')"
[ -f bundle/src/train_m4_ensemble.py ] || echo "다음 단계: 민재 번들을 server/bundle/ 에 넣기 (README 참고)"
