# Edit Reliability Plan — VEI + VCE montage pipeline

**Status:** active after clip01 montage v1 failure (see `/workspace/vce-test/montage_diagnosis.md`).  
**Goal:** an AI-generated edit that lands kills on beats with audible music cannot pass validation unless evidence, engine, planner, and post-render checks all agree.

## Failure classes we must prevent

| Class | Example from v1 | Owner |
|-------|-----------------|--------|
| Missing data | No kill/impact timestamps → AI used motion proxies | VEI measurements |
| Pipeline bug | Max-RMS music window + half-time BPM | VEI edit/music |
| Engine bug | Audio ignored `source_in`; quiet `amix` | VCE render |
| AI planning | 2.62× ACE banner; flash washed hit | Planner prompt + constraints |
| No feedback | Valid JSON ≠ good montage | Post-render verifier + repair |

## 1. Event layer (first-class deterministic measurements)

### Contract
Every indexed video emits **impact/event measurements** with confidence 1.0 algorithm tags (deterministic), never invented by the LLM:

```json
{
  "type": "event",
  "start": 4.899,
  "end": 4.950,
  "value": {
    "kind": "gunshot_impact|kill_feed|ace_banner|muzzle_flash|generic_impact",
    "score": 0.0,
    "confidence": 1.0,
    "evidence_ids": ["meas_audio_onset_…", "meas_hud_…", "meas_motion_…"],
    "sources": {"audio": true, "hud": true, "motion": true}
  }
}
```

### Detectors (fuse → scored events)
1. **Audio transients:** onset strength + short-window spectral profile (high-frequency burst vs speech); peak pick with refractory ~80–120ms.
2. **Kill-feed / HUD:** top-right region frame-diff; optional cheap OCR/template for “ACE” / kill icons.
3. **Muzzle / screen flash cues:** brief luma spikes localized or global.
4. **Motion change:** optical-flow / energy deltas used only as **support**, never as sole kill evidence.
5. **Fusion:** cluster within ~150ms; boost score when ≥2 modalities agree; demote lone motion spikes.

### Clip01 acceptance (golden)
| Expected | Approx t | Kind |
|----------|----------|------|
| Kill/impact | ~4.9s | gunshot_impact (+hud if visible) |
| Kill/impact | ~6.0s | gunshot_impact |
| Kill/impact | ~8.3–8.8s | gunshot_impact |
| ACE banner | ~8.95s | ace_banner (not a kill to “hit”) |

`condense_index` **must** expose `impact_events[]` (top-N by score) to the planner. Motion windows remain available but secondary.

## 2. Music analysis contracts

### BPM
- Estimate tempo with `start_bpm≈128–140` and default; if estimates differ by ~2×, prefer the grid that maximizes onset–beat alignment in the chosen window.
- Emit both `tempo_bpm` and `beat_grid` (quarter) plus optional `subdivision_grid` (eighth).
- Half/double check is mandatory before plan gen; log both candidates.

### Drop / phrase start
- **Do not** select max mean-RMS alone.
- Score candidate starts by: RMS *rise* into window, onset novelty, distance from true start (≥~8–15s prefer after intro), and section length ≥ target duration.
- Emit `music_window: {start, end, reason, drop_score}`.

### Planner input
Pass: window, relative beats, subdivision beats, drop reason, tempo + alternate tempo.

## 3. Engine audio contract + tests

### Behavior
For each `audio` layer:
1. `atrim`/`aseek` to `source_in`…`source_out`
2. `atempo` if `speed ≠ 1` (within ffmpeg limits / chain)
3. Place on timeline at layer `in` via `adelay` / `asetpts`
4. Apply static `volume` and **volume keyframes** (piecewise or ffmpeg `volume` eval)
5. `amix=inputs=N:normalize=0` (or loudness-normalize the *bus* to a target LUFS, never silent crush)
6. Filtergraph labels: `volume=G[aN]` — never `volume=G:[aN]`

### Automated tests (VCE)
- Fixture: known music file + plan with `source_in=T`. Assert output↔trimmed music **Pearson corr > 0.5**.
- Assert mean volume within budget (e.g. greater than −18 dBFS for a loud bed at volume≥0.5).
- Assert silent path still works with zero audio layers.
- Regression: clip01 montage plan audio section.

## 4. Planner constraints (editing grammar)

Hard rules (validated structurally where possible + prompt):
1. Each **kill/gunshot** event used in the edit must land within **±1 frame** of a beat (trim **backward** from impact).
2. Prefer `impact_events` over raw motion for cut points; ACE banner is **aftermath**, not the impact to sync unless explicitly an outro beat.
3. Speed: keyframed ramp into kills (e.g. ~1.1–1.3× approach → ~0.4–0.7× around impact → 1×). **Ban speed > ~1.3× on kill/ACE-key moments.**
4. Flash: ≤1–2 frames / short decay, **on drop/impact only**; must not fully wash the kill frame (opacity/duration caps).
5. Zoom punch / shake: transform keyframes (or dedicated effects) on impacts only.
6. Music bed uses analysis `music_window.start` as `source_in`; game audio slices match video `source_in/out`.

Reject/repair plans that violate speed/flash caps or use ACE-only finale without prior impacts.

## 5. Post-render verifier + AI repair loop

### Verifier metrics (deterministic)
Run after every `vce render` for montage plans:

| Metric | Pass hint |
|--------|-----------|
| `music_corr` | corr(output audio, music[source_in:source_out]) > 0.5 |
| `loudness_mean_db` | > −18 (configurable) for music-bed plans |
| `cut_beat_err_ms` | median \|cut − nearest beat\| < 1 frame |
| `kill_beat_err_ms` | for each used kill event, impact mapped to timeline near a beat |
| `impact_coverage` | ≥ N planned kills from top events (e.g. ≥2 of top-3) |
| `max_speed_on_impact` | ≤ 1.3 |

Emit JSON report beside the mp4.

### Repair loop
1. Generate plan → validate schema → render → verify.  
2. On failure: feed verifier JSON + plan + constraints back to planner (max **2** retries).  
3. If still failing: stop and surface report (do not silently ship).

CLI sketch: `vei edit ... --verify-render --max-repair 2 --vce /path/to/vce`.

## 6. Golden regression clips

| Clip | Path | Expectations |
|------|------|----------------|
| clip01 Valorant | `/workspace/vei-test/clip01/` | Events near 4.9 / 6.0 / 8.3–8.8; ACE ~8.95; music corr/loudness pass on v2 montage |
| (future) short synthetic | tone + flash frames | Perfect event/beat alignment |

Store expected event windows in `tests/golden/clip01_events.json`. CI: measure clip01 → assert events in windows; optional short render smoke if budget allows.

## 7. Implementation order (this initiative)

1. Reliability plan doc (this file) — committed.  
2. VEI event detectors + condense + golden test on clip01.  
3. VCE audio mix fix + correlation/loudness tests.  
4. Music BPM/drop contracts in edit planner.  
5. Planner grammar + event context; zoom/shake via keyframes/effects if needed.  
6. Verifier + repair loop wired into `vei edit`.  
7. Regenerate ~8s montage → `valorant_montage_v2.mp4` with verifier report.

## 8. Non-goals
- Valorant-only hardcoding in the engine core (detectors may use generic HUD-region heuristics; game-specific templates stay in VEI optional packs).  
- Hand-authored edit plans for shipping montages.

## References
- `/workspace/vce-test/montage_diagnosis.md` — v1 root causes.  
- Research brief: `/workspace/vce-test/montage_research.md`.
