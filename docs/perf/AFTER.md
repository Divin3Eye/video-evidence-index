# Performance after FastMeasurementEngine

## Before → After (full clips on this box)

| Video | Duration | Before | After (total pipeline) | Measure stage | Speedup |
|-------|----------|--------|------------------------|---------------|---------|
| ep3_short (1080x1920) | 34.47s | **2097.3 s** | **53.6 s** | 51.4 s | **~39×** |
| clip01 (1920x1080) | 30.23s | **1561.5 s** | **16.6 s** | 14.3 s | **~94×** |
| ep3_5s extract | 5.07s | 304.7 s | ~14.3 s | ~14.3 s | ~21× |

Target was &lt;~60s for 30–35s 1080p — **met**.

## Cut regression
- ep3 hard cuts: 2.500, 4.500, 9.467, 13.167, 15.067, 17.800, 20.333, 23.133, 30.433 — **all matched** (±0.15)
- clip01 hard cuts: 8.95, 20.62, 21.43, 22.68 — **all matched**

## Dissolve false positives (clip01)
- Before: **40** dissolves
- After: **1** dissolve (+ 4 hard cuts)

## Per-stage (ep3_short after)
- ingest 0.39s, measure 51.4s, features 1.70s, fusion/validate/store &lt;0.2s

## What changed
- Single ffmpeg decode of downscaled analysis frames shared across detectors
- Full-fps cheap hist/diff for cuts; optical flow / appearance / saliency on sample schedule
- Audio concurrent with video decode
- Keyframes: per-shot + top salient only (not per-frame)
- Stricter dissolve (monotonic blend + low motion); zoom vs frozen/pan/tilt
