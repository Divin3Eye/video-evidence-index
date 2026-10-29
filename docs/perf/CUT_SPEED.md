# Cut-pass speedup (Increment B)

## Change

- `DEFAULT_ANALYSIS_WIDTH`: 320 → **160** (cheap hist/diff + luma only; keyframes still extracted at source quality via separate path)
- `_mean_abs_diff`: `np.mean(np.abs(...float32))` → **`cv2.absdiff(...).mean()`** (uint8 path, less allocation)
- Luma mean/std: `np.mean`/`np.std` → **`cv2.meanStdDev`**

## Cut regression (±0.15s)

| Video | Expected hard cuts | Observed after | Result |
|-------|--------------------|----------------|--------|
| ep3_short | 2.500, 4.500, 9.467, 13.167, 15.067, 17.800, 20.333, 23.133, 30.433 | same | **PASS** |
| clip01 | 8.95, 20.62, 21.43, 22.68 | 8.948, 20.622, 21.432, 22.684 (+23.457 dissolve/soft) | **PASS** (hard cuts matched) |

## Timings (measure-only, `VEI_INTERPRET=0`)

| Video | Duration | analyze_cheap before | analyze_cheap after | Engine wall after | vs realtime |
|-------|----------|----------------------|---------------------|-------------------|-------------|
| ep3_short | 34.5s | **27.16s** (docs/perf/bench_ep3_full.json) | **0.26s** | **8.36s** | **~4.1× faster than realtime** |
| clip01 | 30.2s | **6.80s** (docs/perf/bench_clip01.json) | **0.09s** | **6.17s** | **~4.9× faster than realtime** |

Artifacts: `/workspace/vei-test/perf/bench_ep3_cutb.json`, `bench_clip01_cutb.json`.

## Tests

`VEI_INTERPRET=0 pytest`: **29 passed**.
