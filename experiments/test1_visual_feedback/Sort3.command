#!/bin/bash
set -eu
export PATH="/opt/homebrew/bin:$PATH"
[[ $# -le 1 ]] || exit 2
cd "$(dirname "$0")"
: "${FIELD:=$HOME/Downloads/dofbot_test1_codex}"
: "${DATA:=$FIELD/pi-archive-20261213}"
: "${BUNDLE:=$DATA/research/build/DOFBOT-57}"
export FIELD DATA BUNDLE
exec python3 -u sort3.py "${1:-run}"
