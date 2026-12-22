#!/bin/sh
# macOS 및 Linux에서 서버 전용 가상환경을 준비한다.
set -eu
cd "$(dirname "$0")"
PY=${PYTHON:-python3.13}
if [ ! -x .venv/bin/python ]; then
  command -v "$PY" >/dev/null || { echo "Python 3.13을 설치한 뒤 다시 실행하세요." >&2; exit 1; }
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt -r requirements-m4.txt

# macOS에서 LightGBM과 PyTorch가 서로 다른 libomp를 로드하면 충돌한다.
# 가상환경 안에서만 LightGBM이 PyTorch의 libomp를 공유하도록 설정한다.
if [ "$(uname -s)" = Darwin ]; then
  LIB=$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/lightgbm/lib/lib_lightgbm.dylib")')
  if otool -L "$LIB" | grep -q "@rpath/libomp.dylib"; then
    install_name_tool -change @rpath/libomp.dylib @loader_path/../../torch/lib/libomp.dylib "$LIB"
    codesign -f -s - "$LIB"
  fi
fi
.venv/bin/python -c "import lightgbm, torch; w = torch.empty(8, 8); torch.nn.init.orthogonal_(w); print('M4 환경 OK')"
