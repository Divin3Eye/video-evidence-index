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

## Increment 12 — Tool-calling AI editor agent and song understanding (implemented)

Replaced one-shot plan editing as the default path with a bounded tool-calling loop
using the OpenCode free model (`opencode/deepseek-v4.1-flash-free`). `--no-agent`
keeps the legacy one-shot generator as a fallback.

**Implemented:**

- `edit/agent.py`: JSON tool-call loop (`{"tool": ...}` / `{"final": ...}`),
  transcript feedback, bounded steps, direct-plan compatibility, and deterministic
  finalization of the accumulated host plan.
- `edit/tools.py`: host tools for kill/impact queries, beats, motion, song sections,
  kick/energy queries, cuts, speed ramps, zoom punches, shakes, flashes, music window,
  preview validation, verifier metrics and finalize.
- Grammar enforced by tools: kill/gunshot impact within one frame of a beat with
  backward-trim repair suggestions; speed <=1.3x on impacts; opening clip <=1.0x
  (preferred 0.85-1.0); flash never covers a kill frame; effects on impacts/drop;
  music `source_in` fixed to the deterministic analysis window.
- `edit/song.py`: deterministic song layer with tempo, beats, downbeats, bars,
  intro/build/drop/breakdown/outro sections, kick/snare/hat/bass onsets, RMS energy
  curve, risers and silences. Attached to `analyze_music()` as `song`.
- Event hardening: HUD-only `kill_feed` candidates before ~1.0s are dropped and
  HUD-only kill feeds are score-capped at 0.5 unless fused with audio.
- Opening speed cap also enforced in `validate_plan_structure`.
- Process-path regression test confirms deterministic `event` measurements are emitted
  and persisted by the normal pipeline and local store.
- Rendering look remains AI-editor-decided; no user-facing style/look CLI flag.

**Real vs stubbed in this increment:**

- Real: agent loop, host tools/grammar, song analysis, event demotion, process storage.
- Stubbed: `render_preview` records the request but does not run a real render; real
  rendering remains a separate VCE step.

## Increment 13 — General-purpose moment/arc understanding (implemented)

Replaced game-specific event truth with generic, deterministic moment understanding
for any footage (gameplay, documentary, vlog, sports). Game-specific kinds such as
`kill_feed`, `ace_banner` and audio-only `gunshot_impact` are no longer the editor's
source of truth and do not drive cuts.

**Implemented:**

- `measurements/moments.py`: fuses optical-flow motion peaks, scene/hard cuts,
  global/central frame change, audio transients, short-window audio energy and a
  speech/silence voice-band heuristic into key moments. Each moment has a payoff,
  a 0.4-2.0s setup look-back and a 0.4-0.6s readable reaction tail. Audio-only peaks
  without visual/motion support are dropped. Overlapping windows or payoffs within
  ~2.5s merge into multi-payoff arcs that keep every payoff time.
- Adaptive coarse → dense sampling: a cheap whole-video coarse pass (downscaled
  frame-diff, audio energy/transients, existing 2 fps motion windows) proposes
  candidate payoffs, then a dense pass runs full/near-full frame-rate motion and
  visual change only in ±2.0s windows around those candidates. This keeps
  frame-accurate setup/payoff/reaction timing around real action at a fraction of a
  full dense run, without HUD crops or kill-feed detectors.
- Deterministic measurements `type="moment"` and `type="arc"` are emitted by
  `FastMeasurementEngine`/the process path with confidence 1.0 and persisted by the
  runner. `condense_index` exposes `key_moments` and `arcs` (legacy `impact_events`
  remains only for back-compat).
- Editor grammar: `get_arcs` / `get_key_moments` are primary tools. Cuts may not fall
  inside a timeline-mapped protected arc, speed is capped at 1.0 inside arcs, and
  beat alignment shifts the music `source_in` or clip placement instead of trimming
  an arc. If no small shift works, the arc stays intact and beat sync is dropped with
  a recorded reason.
- Verifier adds `arcs_complete`, `no_cuts_inside_arcs`, `engagement_start_shown` and
  `setup_shown` checks (JSON report), alongside existing music correlation and
  loudness checks, and is wired into `--verify-render`.
- Tests cover synthetic motion+audio moments, 1.5s-apart payoff merging, arc/cut
  validation, and optional real clip smoke runs. Mocked agent tests remain offline.

**Real vs stubbed in this increment:**

- Real: deterministic moment/arc detection, adaptive dense refinement, editor grammar,
  protected-window verifier checks, process persistence.
- Optional: a free vision model may annotate short contact-sheet windows as an
  interpretation referencing measurement IDs, but it cannot move deterministic
  payoff/setup times.
