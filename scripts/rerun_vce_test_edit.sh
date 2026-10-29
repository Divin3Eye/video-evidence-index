#!/usr/bin/env bash
# Regenerate the /workspace/vce-test montage plan with the VEI edit planner.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"

cd "$REPO_ROOT"

"$PYTHON" -m video_evidence_index.cli edit \
  --index /workspace/vei-test/clip01/indexes/clip01.json \
  --video /workspace/vei-test/clip01/clip01.mp4 \
  --music /workspace/vce-test/music/hxi_lock_n_load.mp3 \
  --brief /workspace/vce-test/montage_research.md \
  --schema /workspace/video-composer-engine/schemas/edit_plan.schema.json \
  --out /workspace/vce-test/valorant_montage.plan.json \
  --duration 8 \
  --beats /workspace/vce-test/music/beats.json \
  --understanding /workspace/vei-test/clip01/understanding.md \
  --keyframes-sheet /workspace/vei-test/clip01/keyframes.jpg \
  --validate-vce /workspace/video-composer-engine/target/release/vce \
  "$@"
