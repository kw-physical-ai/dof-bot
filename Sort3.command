#!/bin/bash
set -eu
root="$(cd "$(dirname "$0")" && pwd)"
exec "$root/experiments/test1_visual_feedback/Sort3.command" "$@"
