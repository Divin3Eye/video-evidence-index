# Adaptive coarse → dense (required for moment arcs)

Context: Sumit asked whether the speedup lost kill/moment accuracy.

Facts from docs/perf:
- Before FastMeasurementEngine: clip01 ~1561s (~26 min), ep3_short ~2097s (~35 min). Full-res, per-measurer decode, Farneback every window, many keyframes.
- After: clip01 measure ~14–17s. analysis_width=160, heavy path ~2 fps, densify ±0.5s around cut candidates only, keyframes per-shot + top salient.
- Hard cuts stayed accurate; sparse heavy sampling can miss fine payoff timing for *moments*.

Requirement for moment/arc detector:
1. Coarse cheap pass whole video → candidates.
2. Dense near-full-fps pass only around candidates (±1.5–2.5s) to refine setup/payoff/reaction.
3. General-purpose only (no game HUD).
