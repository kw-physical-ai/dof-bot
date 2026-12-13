#!/usr/bin/env bash
# Observe and check a staged plan. This entry point never enables motion.
set -euo pipefail
cd "$(dirname "$0")"
: "${PI:?set PI}" "${RELEASE:?set RELEASE}" "${DATA:?set DATA to an absolute path}"
[[ "$DATA" = /* && "$RELEASE" =~ ^[0-9a-f]{16}$ ]] || exit 2
key=()
if [[ -n "${KEY_ALIAS:-}" ]]; then key=(--host-key-alias "$KEY_ALIAS"); fi
export PYTHONPATH="$DATA/$RELEASE:$DATA/$RELEASE/school_pdf"
cal="$DATA/night-scene.reviewed"
if [[ -z "${MODEL:-}" && -s "$DATA/models/sorter-46.npz" ]]; then
  export MODEL="$DATA/models/sorter-46.npz"
fi
case "${1:-observe}" in
  model)
    export MODEL="${MODEL:-$DATA/models/sorter-v1.npz}"
    [[ -s "$MODEL" ]] || exit 2
    bash "$0" observe
    python3 field_model.py "$MODEL" --scene "$DATA/live-host/latest.json"
    ;;
  observe|wrist|neck|plastic|vinyl|paper|batch)
    python3 watch_scene.py --pi-host "$PI" --pi-bundle "$RELEASE" ${key[@]+"${key[@]}"} \
      --camera "$cal/camera_fit.json" --canvas-map "$cal/canvas_map_probe2.json" \
      --reference "$cal/renewed-three-materials/reference.jpg" \
      --annotations "$cal/renewed-three-materials/annotations.json" \
      --pickup-bank "${MODEL:-$DATA/plastic-resumed/bank.npz}" --rim-height-mm "${RIM_MM:-80}" \
      --learn-pickups --relocation-root "$DATA" --out "$DATA/live-host"
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("tracks",{})); sys.exit(0 if d.get("camera_pair") and d["status"]=="requires_visual_review" else 1)' "$DATA/live-host/latest.json"
    [[ "${1:-observe}" != observe ]] || exit 0
    : "${FIELD:?set FIELD to the absolute Test1 package path}"
    [[ "$FIELD" = /* && -f "$FIELD/test1.py" ]] || exit 2
    stage="$FIELD/trials/host-$(date +%Y%m%d-%H%M%S)-$$"
    material=()
    if [[ "$1" != batch ]]; then material=(--material "$1"); fi
    if [[ "$1" == wrist ]]; then material=(--material plastic --wrist-only); fi
    if [[ "$1" == neck ]]; then material=(--material plastic --neck-fit); fi
    python3 stage_host_plan.py "$DATA/live-host" "$stage" ${material[@]+"${material[@]}"}
    python3 host_preflight.py "$PI" "$RELEASE" "$stage" "$cal" ${key[@]+"${key[@]}"}
    echo "PLAN=$stage/plan.json"
    ;;
  train)
    python3 learning/material_worker.py --offline-once --bundle "$DATA/$RELEASE" \
      --dataset "$DATA/${DATASET:?set DATASET}" --output "$DATA/models/host"
    ;;
  archive|retire)
    flags=()
    if [[ "$1" == retire ]]; then flags=(--retire); fi
    python3 archive_trials.py "$PI" "$DATA" ${key[@]+"${key[@]}"} ${flags[@]+"${flags[@]}"}
    ;;
  *) echo "Choose model, observe, wrist, neck, plastic, vinyl, paper, batch, train, archive or retire" >&2; exit 2;;
esac
