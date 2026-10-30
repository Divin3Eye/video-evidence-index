# Roadmap

Next increments for the Video Evidence Index.

## Increment 1 — Provider implementations and configuration

- Implement vision provider adapters behind the swappable provider interface.
- Implement `faster-whisper` ASR and pyannote / free-alternative diarization adapters.
- Add provider selection and factory configuration.

## Increment 2 — Ingest stage

- FFmpeg-based source validation and probing.
- Hashing and source asset registration.

## Increment 3 — Feature extraction

- Frame sampling via PySceneDetect.
- Embedding generation and frame-level storage.

## Increment 4 — Fusion

- Temporal fusion of frame-level and audio evidence into candidate facts.

## Increment 5 — Validation

- Confidence thresholds and abstain rules for ungrounded facts.

## Increment 6 — Store

- Vector store (Qdrant / Weaviate / pgvector) and metadata persistence adapters.

## Increment 7 — Query tools and agent interface.

## Increment 8 — Queue orchestration and API layer.

## Increment 9 — End-to-end skeleton (implemented)

The minimal end-to-end skeleton now runs a full pipeline over a source video and
emits no invented evidence.

**Implemented:**

- Real ingest stage via FFmpeg/ffprobe: validates the input file, extracts duration,
  width, height, fps, codec, audio presence, SHA-256 hash and optional audio WAV;
  fails clearly on bad input.
- Scene detection: PySceneDetect when installed, otherwise a deterministic fallback
  that splits the source into fixed-length scenes (5s) documented as fallback.
- ASR stage: `faster-whisper` when installed; empty transcript with stub provenance
  when unavailable (no speech is fabricated).
- Diarization stage: `pyannote` when installed; empty speaker list when unavailable.
- Vision stage: swappable providers (`opencode` default, `Qwen2.5-VL` fallback); local
  offline runs use the `StubVisionProvider` which returns low-confidence abstentions
  ("visual analysis unavailable") with stub provenance.
- Fusion stage: builds the hierarchical index (`schema_version`, video metadata,
  scenes, moments) from available features only.
- Validation stage: validates the produced index against
  `schemas/video_evidence_index.json` via `jsonschema`; the index is marked
  `ready` only when valid, otherwise `invalid` / `not_ready`.
- Storage stage: writes the validated index to `indexes/<video_id>.json` via the local
  filesystem index store; vector store remains stubbed.
- CLI entrypoint: `python -m video_evidence_index.cli process <video_path> --out <dir>`.
- Tests: schema example validity, ingest on a generated video, end-to-end pipeline
  producing a schema-valid index.

**Real vs stubbed in this increment:**

- Real: FFmpeg/ffprobe ingest, deterministic fallback scene segmentation, pipeline
  orchestration, strict schema validation, local JSON storage, CLI.
- Stubbed / low-confidence abstentions: scene content summaries and moments,
  ASR transcripts, diarization labels, vision descriptions, embeddings and vector
  search. No visual or transcript facts are invented; unavailable stages yield empty
  lists or low-confidence abstentions.

## Increment 10 — Measurement layer and interpretation layer (schema/interfaces)

- Schema bumped to `2.0.0` with a per-video deterministic `measurements` section
  (exact timestamps, confidence 1.0 with rationale `deterministic/exact`, deterministic
  provenance) and a separate AI `interpretations` layer that references
  `measurement_ids` and must not contradict referenced measurements.
- Measurement types: shots/cuts, motion, appearance, saliency, audio, container/stream
  metadata, keyframes.
- Moments may link to both measurements and interpretations via
  `measurement_ids` / `interpretation_ids`.
- Added empty measurement module stubs (`src/video_evidence_index/measurements/`) with
  interfaces for cuts, motion, appearance, saliency, audio, metadata, keyframes and the
  measurement runner; no algorithm bodies yet.
- Next increments: implement deterministic measurement algorithms and the AI
  interpretation execution above the measurement layer.

## Increment 11 — Deterministic detector verification tests

- Added `tests/test_measurements_detection.py` with ffmpeg-generated synthetic
  fixtures for hard cuts, silence+tone audio, black frames, and static vs moving
  motion; detectors are exercised end to end over the generated media.
- Updated `tests/test_e2e.py` to pin the `2.0.0` schema version and assert the
  full pipeline emits a non-empty deterministic measurement set.

**Real vs stubbed in this increment:**

- Real: ffmpeg fixture generation, deterministic detector execution, assertions.
- Pending: production cut-tuning iterations and AI interpretation execution.

## NEXT SESSION (start 31 Oct 2026): Tool-calling AI editor agent
Replace one-shot plan JSON generation with a tool-calling loop (OpenCode free model, e.g. deepseek-v4.1-flash-free).
Tools: get_kill_events, get_beats/next_beat(t), get_motion(t0,t1), add_cut(src_in,src_out,at), add_speed_ramp, add_zoom_punch(t), add_shake(t), add_flash(t), set_music_window, render_preview, verify.
Tools enforce rules (kill on beat, max 1.3x on impacts, flash never covers a kill) and return errors so the AI fixes single actions.
Also: reduce HUD/kill_feed false positives in event scorer; wire EventMeasurer into the normal `process` path; lower opening-clip speed.
Feedback on v2 montage (Sumit): "still wrong but better than before".
- Rendering look: no user option; the AI decides render/look choices itself.
- Song understanding layer (deterministic first): section segmentation (intro/build/drop/breakdown/outro), drum hits (kick/snare/hat/bass via band onsets), bars/downbeats, energy curve, risers/silences; optional AI mood/lyrics description that cannot override timings. Expose as tools: get_song_sections, next_kick_after(t), get_energy(t0,t1).
