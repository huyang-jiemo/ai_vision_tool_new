#!/bin/bash
# macOS 开发模式一键：建 venv -> 装依赖 -> 跑 app.py
set -e
cd "$(dirname "$0")"

# 运行时依赖固定 numpy<2.0：优先 3.11，其次 3.12/3.10；避免默认 python3
# 是 3.13+ 时在 pip 安装阶段失败。
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3.11 python3.12 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PY="$candidate"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "未找到 Python，请先安装 Python 3.11" >&2
  exit 1
fi
echo "使用 $PY ($($PY --version 2>&1))"

"$PY" -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt -r requirements-build.txt
python models/download_models.py || true
python app.py
