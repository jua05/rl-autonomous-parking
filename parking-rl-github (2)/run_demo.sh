#!/usr/bin/env bash
# 처음이면 venv를 만들고 설치한 뒤 데모를 띄워요.  사용: ./run_demo.sh [perp|parallel] [--boxes]
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3 -m venv .venv
  .venv/bin/pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
  .venv/bin/pip install -r requirements.txt
fi
SCENE=${1:-perp}; shift || true
.venv/bin/python run_final.py --scene "$SCENE" --render "$@"
