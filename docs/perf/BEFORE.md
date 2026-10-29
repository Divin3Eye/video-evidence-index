# Performance baseline (before speedup)

## Full videos (prior runs)
- ep3_short (34.47s, 1080x1920): **2097.3 s** (~35 min)
- clip01 (30.23s, 1920x1080): **1561.5 s** (~26 min)

## Profiled 5s extract of ep3 (cProfile)
- Total: **304.7 s** for 5s of video
- Top cumulative:
  - `calcOpticalFlowFarneback`: **211.1 s** (motion.py)
  - KeyframeMeasurer / extract_keyframe subprocess: **~49.5 s**
  - SaliencyMeasurer: **~25.3 s**
  - CutMeasurer: **~16.4 s**
- Root cause: each measurer re-decodes full-res independently; Farneback on full HD every frame window; keyframe-per-frame ffmpeg seeks.

## Target
- 30–35s 1080p in **under ~60s** on this box; cut timestamps unchanged.
