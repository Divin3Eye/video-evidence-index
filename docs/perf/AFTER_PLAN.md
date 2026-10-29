# Performance after plan (fast measurement engine)

## What changed

- Added `src/video_evidence_index/measurements/frame_source.py` with `FrameSource`:
  a single ffmpeg rawvideo decode pass that optionally downscales frames to an
  analysis width (default 480px) while keeping source dimensions for metadata.
- Added `src/video_evidence_index/measurements/engine.py` with `FastMeasurementEngine`:
  one decode pass emits shots, motion, appearance, saliency, audio and keyframe
  measurements. Optical flow / saliency run at reduced rates with densified sampling
  (±0.5s) around hard-cut candidates. Audio measurer runs concurrently via a worker
  thread while the frame loop runs.
- `DeterministicMeasurementRunner` now uses `FastMeasurementEngine` by default; the
  legacy per-measurer path is available behind `VEI_LEGACY_MEASURE=1`.
- Updated dissolve detection (`cuts.dissolve_event_from_window`) to require a sustained
  monotonic blend over several frames with low window motion before emitting a
  dissolve/fade event (rejects gameplay false positives).
- Updated camera classification (`motion._classify_camera_movement`) to evaluate the flow
  field before the static fallback so slow Ken Burns zoom is classified as `zoom` instead of
  `static`; added `motion.frame_is_frozen` residual-flow based frozen-frame detection.

## Measured results

- See `scripts/benchmark.py` for per-stage and per-measurement timings and
  `--expect-cuts` regression checks.

## Next

- Continue tuning analysis width and motion rates against the regression cut set
  (ep3: 2.5, 4.5, 9.467, 13.167, 15.067, 17.8, 20.333, 23.133, 30.433; clip01: 8.95, 20.62,
  21.43, 22.68) with frame-exact refinement.
