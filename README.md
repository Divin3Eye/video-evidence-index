# Video Evidence Index

Pipeline that indexes video evidence into a timestamp-grounded, queryable store.

## Overview

The pipeline ingests raw video evidence, extracts multimodal signals (vision, ASR,
diarization), fuses them into candidate facts, validates grounding/confidence, and
persists the results for agent-driven querying.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
pytest
```

## Pipeline stages

`ingest -> features -> fusion -> validate -> store`

## CLI

```bash
python -m video_evidence_index.cli process <video_path> --out <dir>
```

Runs the end-to-end pipeline over a source video and writes the validated index to
`<dir>/indexes/<video_id>.json`.

## Edit plans

Generate a VCE edit plan from a VEI index, a style brief, and a music track:

```bash
python -m video_evidence_index.cli edit \
  --index indexes/clip01.json \
  --video media/clip01.mp4 \
  --music media/song.mp3 \
  --brief montage_research.md \
  --schema schemas/edit_plan.schema.json \
  --out plans/clip01.plan.json \
  --duration 8 \
  [--beats plans/clip01.beats.json] \
  [--understanding indexes/understanding.md] \
  [--keyframes-sheet media/keyframes.jpg] \
  [--validate-vce /path/to/vce] \
  [--model opencode/deepseek-v4.1-flash-free]
```

The planner condenses deterministic VEI measurements, selects a high-energy beat-aligned
music window, asks the text model for a strict JSON plan, and rewrites asset paths to the
absolute `--video` / `--music` files and maps layer `asset_id` values back to the ids
declared in `assets[]`. A `<out-stem>.beats.json` sidecar records the beats and selected
window. The default planner model is `opencode/deepseek-v4.1-flash-free`; pass
`--validate-vce` to validate with `vce render <plan> --validate-only` (one repair pass
follows a failure).

To regenerate the `/workspace/vce-test` plan, run
`scripts/rerun_vce_test_edit.sh` (or the equivalent `edit` command inside it).

## Providers

- Vision: default `opencode/nemotron-3.5-super-vl-free`, fallback `Qwen2.5-VL`; local/offline runs use the low-confidence stub provider.
- ASR: `faster-whisper`
- Diarization: `pyannote` or free alternative
- Gemini is not used; an optional adapter may be added later.

## Storage

Vector (Qdrant / Weaviate / pgvector) plus metadata store design; local filesystem
JSON writer for validated indexes in this increment.

## Current status

See `docs/ROADMAP.md` for what works versus stubbed in the current increment.
