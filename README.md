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
