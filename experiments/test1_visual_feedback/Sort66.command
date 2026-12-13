#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${FIELD:=$HOME/Downloads/dofbot_test1_codex}"
: "${DATA:=$FIELD/pi-archive-20261213}"
export BUNDLE="$DATA/research/build/DOFBOT-66"
export FIELD DATA
if [[ "${1:-}" = replay ]]; then
  "$BUNDLE/run.command" --scene "$DATA/batch66/first.jpg" "$DATA/batch66/latest.jpg"
  "$BUNDLE/run.command" --trial "$DATA/rule-sort.H1F50w/results"
  for attempt in 1 2; do
    "$BUNDLE/run.command" --trial "$DATA/rule-sort.SQkKnh/results" --attempt "$attempt"
  done
  exit
fi
exec ./Sort3.command "${1:-check}"
