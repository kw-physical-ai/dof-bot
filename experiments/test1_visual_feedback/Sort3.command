#!/bin/bash
set -eu
export PATH="/opt/homebrew/bin:$PATH"
[[ $# -le 1 ]] || exit 2
cd "$(dirname "$0")"
: "${FIELD:=$HOME/Downloads/dofbot_test1_codex}"
: "${DATA:=$FIELD/pi-archive-20261213}"
: "${BUNDLE:=$DATA/research/build/DOFBOT-73}"
export FIELD DATA BUNDLE
if [[ "${1:-}" = align || "${1:-}" = live ]]; then
  page=""
  [[ "$1" != live ]] || page=live
  if curl -fsS --max-time 2 http://127.0.0.1:8765/ 2>/dev/null | grep -q 'DOFBOT Alignment'; then
    exec open "http://127.0.0.1:8765/$page"
  fi
  exec python3 -u alignment_web.py "--$1"
fi
exec python3 -u sort3.py "${1:-run}"
