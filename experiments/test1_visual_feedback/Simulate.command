#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:$PATH"
out=$(mktemp -d "${TMPDIR:-/tmp}/dofbot-sim.XXXXXXXX")
printf 'Pi 연결 없이 무작위 가상 배치로 학습합니다. 결과 폴더 %s\n' "$out"
python3 -m sim.robust_eval "$out" "$@"
python3 -m sim.replay "$out"
echo "$out/replay.html"
if [ "$(uname)" = Darwin ] && [ "${OPEN_REPLAY:-1}" = 1 ]; then open "$out/replay.html"; fi
