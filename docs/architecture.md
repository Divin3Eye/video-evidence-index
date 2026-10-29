# Architecture

This document describes the target architecture of the Video Evidence Index. It is
the design increment companion to the strict output schema in
`schemas/video_evidence_index.json`.

## Overview

The pipeline turns raw video evidence into a searchable, timestamp-grounded index of
facts. Every emitted fact must be traceable to source media and auditable.

Design constraints (see `AGENTS.md`):

- Facts are never invented; the pipeline abstains or marks low confidence when
  evidence is missing.
- Every fact is timestamp-grounded (source start/end, frame or audio) alongside its
  confidence. Ungrounded facts are rejected.
- The multimodal provider is swappable; Gemini is optional-only and not required.

## Measurement → Interpretation layering

The index is layered in two tiers:

1. **Measurement layer (foundational truth).** Deterministic, non-AI measurements are
   computed with exact algorithms: shots/cuts (pixel/histogram difference plus
   PySceneDetect content/threshold signals, fades/dissolves), motion (OpenCV optical
   flow, motion energy plus camera movement class), appearance (color/brightness/
   contrast/saturation histograms, dominant colors, sharpness/Laplacian variance, black
   or frozen frames), saliency (OpenCV spectral residual or fine-grained saliency,
   standout regions including background), audio (EBU R128/RMS loudness, silence
   segments, onsets/beats/tempo via librosa, speech-vs-music heuristics), container and
   stream metadata, and keyframes (saved references per shot and per salient event).
   Each measurement carries exact source timestamps and confidence exactly 1.0 with
   rationale `deterministic/exact`.
2. **Interpretation layer (secondary).** AI/semantic interpretations (transcript,
   visual descriptions, summaries, entities, narrative, style) are generated above the
   measurements. Each interpretation references one or more `measurement_ids` it is
   grounded on and must not contradict the referenced measurements.

```mermaid
flowchart TD
    SRC["Source Video Evidence"] --> M["Deterministic Measurement Layer<br/>(non-ML, exact)"]
    M --> F["Fusion and Validation<br/>(grounding and abstain)"]
    F --> STORE["Storage<br/>(Vector + Metadata)"]
    STORE --> AI["AI Interpretation Layer<br/>(secondary, swappable)"]
    AI -->|"references measurement_ids"| M
    AI -->|"must not contradict"| F
    STORE --> Q["Agent Query Tools"]
```

The measurement layer is authoritative. The interpretation layer is derived and can
never override or contradict it. Moments link to both layers through `measurement_ids`
and `interpretation_ids`, while the video-level `measurements` and `interpretations`
arrays hold the authoritative and derived collections respectively.

## High-level pipeline

```mermaid
flowchart TD
    SRC["Source Video Evidence"] --> IN["Ingest and Normalize<br/>(FFmpeg)"]
    IN --> FE["Parallel Feature Extraction"]
    FE --> FUS["Fusion and Timeline Alignment"]
    FUS --> VAL["Validate"]
    VAL --> STORE["Storage<br/>(Vector + Metadata)"]
    STORE --> Q["Agent Query Tools"]

    FE --> FE_SCENE["Scene Detection<br/>(PySceneDetect)"]
    FE --> FE_ASR["ASR<br/>(faster-whisper)"]
    FE --> FE_DIAR["Diarization<br/>(pyannote or free alt)"]
    FE --> FE_VISION["Visual Analysis<br/>(Swappable Multimodal)"]
    FE --> FE_EMB["Embeddings"]
    FE --> FE_CV["Optional Computer Vision"]

    Q -.->|"Timestamp-grounded retrieval"| STORE
```

Stage order: `ingest -> features -> fusion -> validate -> store -> query`.

## Stage-by-stage design

### Ingest and Normalize (stage: `ingest`)

- FFmpeg is used to probe, decode and normalize source media (codec, format,
  resolution normalization, audio extraction to a separate audio track).
- Compute SHA-256 of the source, record duration, and capture probe confidence.
- Emit ingest artifacts (normalized audio, probe metadata) for downstream stages.
- Failures (corrupt file, missing codec) abort the video before any feature work;
  no partial facts are produced.

### Parallel Feature Extraction (stage: `features`)

- **Scene detection:** PySceneDetect on sampled frames; produces scenes/shots with
  start/end, keyframe refs, summary inputs, and provenance (detector model + version).
- **ASR:** `faster-whisper` transcription of the extracted audio into timestamped
  speech segments; word-level timings preferred; confidence recorded per segment.
- **Diarization:** `pyannote` or a free alternative; attaches speaker labels to speech
  segments.
- **Visual analysis:** swappable multimodal provider behind the `VisionProvider`
  interface; defaults to `opencode/nemotron-3.5-super-vl-free`, falls back to
  `Qwen2.5-VL`; frame sampling plus visual description (actions, people, objects,
  camera, on-screen text/OCR).
- **Embeddings:** vector embeddings for frames/moments for retrieval.
- **Optional computer vision:** additional CV signals beyond the multimodal default.

### Fusion and Timeline Alignment (stage: `fusion`)

- Fuse frame-level visual evidence, ASR transcript segments, diarization labels and
  scene boundaries into candidate moments.
- Align timestamps across modalities (frame timestamps vs. audio time base) to produce
  grounded moment start/end pairs.
- Emit candidate structured moments (before final strict-schema emission).

### Structured Output and Validation (stage: `validate`)

- Emit structured moments conforming to `schemas/video_evidence_index.json` (schema
  version 2.0.0 with deterministic measurements and AI interpretations).
- Enforce grounding: moment timestamps must fall inside source/scene bounds and
  transcript/visual timings must be consistent.
- Apply confidence thresholds; low-confidence or ungrounded moments are abstained
  (or explicitly marked low confidence with rationale).

### Storage (stage: `store`)

- Persist vector embeddings plus full metadata (moments, keyframes, provenance,
  confidence) to the vector store (Qdrant / Weaviate / pgvector) and metadata store.

### Agent Query Tools (stage: `query`)

- Query interface over the index (semantic + timestamp-grounded retrieval) returning
  candidate facts with source timestamps, confidence and provenance.

## Data flow

```
source video
  -> ffmpeg normalize (probe, audio extract, hash, duration)
  -> deterministic measurements (exact, non-ML)
  -> stage context: video metadata + artifacts
  -> parallel features (scenes, asr, diarization, vision, embeddings, cv)
  -> fusion: candidate moments with aligned start/end
  -> validate: grounded + confidence gate
  -> store: moments (schema) + vectors + metadata
  -> query: agent-facing retrieval
```

Stages consume and return a pipeline context mapping; stage order and context flow are
owned by the orchestrator (`pipeline/orchestrator.py`).

## Failure modes, retries and recovery

- **Ingest failures** (ffmpeg errors, missing file): retry with exponential backoff;
  failed videos are quarantined and never produce facts.
- **Measurement failures**: deterministic measurement stages abstain or fail; AI
  interpretations must not fabricate content to fill the gap, and the video yields no
  ungrounded facts until measurements succeed.
- **Feature failures**: vision provider fallback to `Qwen2.5-VL`; ASR retries (model
  download / device issues); diarization fallback; scene detection retries; optional CV
  failures do not block core facts.
- **Fusion failures**: realign timestamps or drop unalignable candidates.
- **Validation failures**: ungrounded or low-confidence moments are abstained;
  interpretations that contradict referenced deterministic measurements are rejected.
- **Storage failures**: retry with backoff; vector/metadata writes are idempotent per
  `video_id`.
- **Recovery**: per-video idempotency keyed on `video_id` + source hash; failed stages
  re-queue; partial stage artifacts remain auditable.

## Scaling

- **Queues:** RQ/Celery design interface for now; stage tasks enqueue per video.
- **Workers:** horizontal workers per stage/task; parallel sub-tasks within a video.
- **Caching:** audio fingerprints, ASR segment caches, keyframe caches, embedding
  caches keyed by content hash.
- **Cost controls:** frame sampling limits, max moments/scenes per video, embedding
  batch sizes, provider tier selection.
- **Tiered quality:** draft tier (low-res frames, small ASR model) vs. production tier
  (higher resolution frames, larger ASR model, stronger vision).

## Observability

- **Metrics:** stage wall time/duration, counts, confidence histograms, queue depth,
  error rates, provider latency.
- **Logging:** structured logs with stage, `video_id`, model, model version.
- **Quality signals:** abstain rate, grounding failure rate, confidence distribution,
  human review queue size.

## Multimodal provider and Gemini policy

- Gemini is optional-only and not required.
- The multimodal path is swappable behind the provider interface.
- Default vision model: `opencode/nemotron-3.5-super-vl-free`.
- Fallback vision model: `Qwen2.5-VL`.
- ASR: `faster-whisper`; diarization: `pyannote` or a free alternative.

The swappable multimodal provider applies only to the AI interpretation layer
(transcript, visual descriptions, summaries). The deterministic measurement layer must
not depend on ML or AI providers; it uses exact, non-ML algorithms instead.
