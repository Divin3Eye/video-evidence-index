# AGENTS.md — Video Evidence Index

## Project goals

- Turn raw video evidence into a searchable, timestamp-grounded index of facts.
- Every emitted fact must be traceable to source media and auditable.

## Critical constraints

- **Never invent data.** The pipeline must not fabricate evidence, captions, or
  facts. It must abstain or mark results low confidence when evidence is missing.
- **Every fact is timestamp-grounded.** Persist source start/end timestamps (frame
  or audio) alongside each fact and confidence. Un-grounded facts are rejected.
- **Measurement layer is the foundational truth.** Deterministic, non-AI
  measurements (shots/cuts, motion, appearance, saliency, audio, metadata, keyframes)
  are computed with exact algorithms and carry confidence exactly 1.0
  (`deterministic/exact`). AI interpretations are secondary and must reference
  measurement IDs; they must never override or contradict measurements.
- **AI is not foundational.** Interpretations (transcript, visual descriptions,
  summaries, entities, narrative, style) sit above the measurement layer and cannot
  become facts on their own.
- **Gemini is NOT available.** The multimodal provider must be swappable; never
  hard-code Gemini into pipeline or provider code.
- **Default vision model:** `opencode/nemotron-3.5-super-vl-free` (free, accepts images).
- **Fallback vision model:** `Qwen2.5-VL` (local or hosted).
- **ASR:** `faster-whisper`.
- **Diarization:** `pyannote` or a free alternative.
- **Gemini adapter:** optional only, may be added later behind the provider interface.

## Technology constraints

- Python >= 3.11
- FFmpeg for media handling
- PySceneDetect for frame/scene analysis
- Queue orchestration interface (design only for now; e.g. RQ/Celery)
- Storage design: Qdrant / Weaviate / pgvector

## Coding standards

- Full type annotations; `mypy` clean.
- Docstrings on all public modules, classes, and functions.
- Ruff for linting.
- Tests for every new increment.

## Current status

- Schema 2.0.0: deterministic measurement layer plus AI interpretation layer are
  defined; measurement algorithms and AI interpretation execution are pending (module
  stubs with interfaces only).
- Skeleton only. Pipeline stages are stubs; no full pipeline implemented yet.
