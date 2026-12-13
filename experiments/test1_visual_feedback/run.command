#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1
py=.venv/bin/python
if [ ! -f .venv/.ready ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.12 .venv
    uv pip install --python "$py" -r requirements.txt
  else
    python3.12 -m venv .venv
    "$py" -m pip install -r requirements.txt
  fi
  touch .venv/.ready
fi
exec "$py" fusion49.py "$@"
