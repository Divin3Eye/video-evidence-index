"""Generic deterministic key-moment and arc detection for any footage.

The detector fuses modality-agnostic signals: optical-flow motion windows,
global/central frame change, hard cuts, audio transients and short-window audio
energy. It does not use game-specific templates, HUD crops or gunshot labels. A
key moment is a local peak of the fused score with a payoff time, a setup look-back
and a readable reaction tail. Nearby moments are merged into multi-payoff arcs whose
protected window spans setup through reaction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cv2
import librosa
import numpy as np

from video_evidence_index.measurements.audio import AudioMeasurer
from video_evidence_index.measurements.cuts import _mean_abs_diff
from video_evidence_index.measurements.events import pick_peak_indices
from video_evidence_index.measurements.frame_source import FrameSource
from video_evidence_index.measurements.motion import (
    _compute_flow,
    _mean_magnitude,
)
from video_evidence_index.models.base import (
    Confidence,
    DeterministicProvenance,
    Measurement,
)
from video_evidence_index.utils import media

MOMENT_VERSION = "1.0.0"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_AUDIO_HOP_LENGTH = 512
DEFAULT_AUDIO_N_FFT = 1024
DEFAULT_AUDIO_BLIP_REFRACTORY_SECONDS = 0.12
DEFAULT_AUDIO_BLIP_MIN_SCORE = 0.2
DEFAULT_VISUAL_ANALYSIS_WIDTH = 160
DEFAULT_VISUAL_SAMPLE_FPS = 12.0
DEFAULT_FRAME_DIFF_THRESHOLD = 38.0
DEFAULT_GRID_SECONDS = 0.05
DEFAULT_PEAK_REFRACTORY_SECONDS = 0.4
DEFAULT_MIN_MOMENT_SCORE = 0.3
DEFAULT_MIN_RELATIVE_PEAK = 0.45
DEFAULT_LOOKBACK_SECONDS = 2.0
DEFAULT_MIN_SETUP_SECONDS = 0.4
DEFAULT_REACTION_MIN_SECONDS = 0.4
DEFAULT_REACTION_MAX_SECONDS = 0.6
DEFAULT_MERGE_PAYOFF_SECONDS = 2.5
DEFAULT_SUPPORT_THRESHOLD = 0.2
DEFAULT_DENSE_RADIUS_SECONDS = 2.0
DEFAULT_DENSE_ANALYSIS_WIDTH = 240
DEFAULT_DENSE_TARGET_FPS = 30.0
DEFAULT_DENSE_GRID_SECONDS = 1.0 / 30.0
DEFAULT_VOICE_LOW_HZ = 300.0
DEFAULT_VOICE_HIGH_HZ = 3400.0
MOMENT_FUSION_WEIGHTS = {
    "motion": 0.35,
    "audio_transient": 0.25,
    "audio_energy": 0.15,
    "visual_change": 0.20,
    "scene_cut": 0.05,
}


def _normalize_series(values: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """Normalize a non-negative series by a high percentile and clip to ``0..1``.

    Args:
        values: Raw signal values.
        percentile: Percentile used as the normalization scale.

    Returns:
        A normalized float array with the same shape.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array
    scale = max(float(np.percentile(array, percentile)), 1e-9)
    return np.clip(array / scale, 0.0, 1.0)


def _max_in_window(
    times: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    radius_seconds: float,
) -> np.ndarray:
    """Sample the maximum series value within a radius around each grid time.

    Args:
        times: Source timestamps for ``values``.
        values: Source signal values.
        grid: Target timestamps.
        radius_seconds: Half-width of the sampling window in seconds.

    Returns:
        A float array aligned with ``grid``.
    """
    if times.size == 0 or values.size == 0:
        return np.zeros(grid.shape, dtype=np.float64)
    output = np.zeros(grid.shape, dtype=np.float64)
    for index, timestamp in enumerate(grid):
        nearest = int(np.argmin(np.abs(times - float(timestamp))))
        if abs(float(times[nearest]) - float(timestamp)) <= radius_seconds:
            output[index] = float(values[nearest])
        else:
            left = int(np.searchsorted(times, float(timestamp) - radius_seconds))
            right = int(np.searchsorted(times, float(timestamp) + radius_seconds))
            if right > left:
                output[index] = float(np.max(values[left:right]))
    return output


def _nearest_in_window(
    times: np.ndarray,
    values: np.ndarray,
    grid: np.ndarray,
    radius_seconds: float,
) -> np.ndarray:
    """Sample the nearest series value within a radius around each grid time.

    Args:
        times: Source timestamps for ``values``.
        values: Source signal values.
        grid: Target timestamps.
        radius_seconds: Maximum accepted nearest-sample distance in seconds.

    Returns:
        A float array aligned with ``grid``.
    """
    if times.size == 0 or values.size == 0:
        return np.zeros(grid.shape, dtype=np.float64)
    output = np.zeros(grid.shape, dtype=np.float64)
    for index, timestamp in enumerate(grid):
        nearest = int(np.argmin(np.abs(times - float(timestamp))))
        if abs(float(times[nearest]) - float(timestamp)) <= radius_seconds:
            output[index] = float(values[nearest])
    return output


def _motion_windows(context: Mapping[str, Any]) -> list[dict[str, float]]:
    """Normalize motion measurements or dictionaries from the pipeline context.

    Args:
        context: Pipeline context that may carry ``motion_measurements``.

    Returns:
        Motion window dictionaries with ``start``, ``end`` and ``motion_energy``.
    """
    raw = context.get("motion_measurements")
    windows: list[dict[str, float]] = []
    if not isinstance(raw, Sequence):
        return windows
    for item in raw:
        if isinstance(item, Measurement):
            value = item.value or {}
            windows.append(
                {
                    "start": float(item.start),
                    "end": float(item.end),
                    "motion_energy": float(value.get("motion_energy") or 0.0),
                }
            )
        elif isinstance(item, Mapping):
            start = item.get("start")
            end = item.get("end")
            value_mapping = item.get("value")
            energy = (
                value_mapping.get("motion_energy")
                if isinstance(value_mapping, Mapping)
                else item.get("motion_energy")
            )
            if isinstance(start, (int, float)) and isinstance(end, (int, float)):
                windows.append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "motion_energy": float(energy or 0.0),
                    }
                )
    return windows


def _motion_series(
    windows: Sequence[Mapping[str, float]],
    grid: np.ndarray,
) -> np.ndarray:
    """Build a blocky motion-energy series from window measurements.

    Args:
        windows: Motion windows with ``start``, ``end`` and ``motion_energy``.
        grid: Target timestamps.

    Returns:
        Raw motion energy sampled at each grid time.
    """
    output = np.zeros(grid.shape, dtype=np.float64)
    for window in windows:
        start = float(window.get("start") or 0.0)
        end = float(window.get("end") or start)
        energy = float(window.get("motion_energy") or 0.0)
        mask = (grid >= start - 1e-9) & (grid <= end + 1e-9)
        output[mask] = np.maximum(output[mask], energy)
    return output


def _scan_visual(
    video_path: str,
    probe: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, np.ndarray | list[float]]:
    """Scan frames for generic global/central visual change and hard cuts.

    Args:
        video_path: Local source video path.
        probe: Probe details with width, height, fps and duration.
        params: Effective moment parameters.

    Returns:
        Visual signal arrays keyed by ``times``, ``global_diff``, ``central_diff``
        and ``cut_times``.
    """
    width = int(probe.get("width") or 0)
    height = int(probe.get("height") or 0)
    fps = float(probe.get("fps") or 0.0)
    if width <= 0 or height <= 0 or fps <= 0.0:
        return {
            "times": np.asarray([], dtype=np.float64),
            "global_diff": np.asarray([], dtype=np.float64),
            "central_diff": np.asarray([], dtype=np.float64),
            "cut_times": [],
        }
    analysis_width = int(params.get("moment_analysis_width") or DEFAULT_VISUAL_ANALYSIS_WIDTH)
    sample_fps = float(params.get("moment_visual_fps") or DEFAULT_VISUAL_SAMPLE_FPS)
    frame_interval = max(1, round(fps / sample_fps)) if sample_fps > 0.0 else 1
    diff_threshold = float(
        params.get("frame_diff_threshold") or DEFAULT_FRAME_DIFF_THRESHOLD
    )
    source = FrameSource(
        video_path,
        width,
        height,
        fps,
        analysis_width=analysis_width,
        frame_interval=frame_interval,
    )
    times: list[float] = []
    global_diffs: list[float] = []
    central_diffs: list[float] = []
    cut_times: list[float] = []
    previous_gray: np.ndarray | None = None
    try:
        for timestamp, frame in source.frames():
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                if frame.ndim == 3
                else frame
            )
            if gray.size == 0:
                continue
            frame_height, frame_width = gray.shape[:2]
            x0 = round(frame_width * 0.20)
            x1 = max(x0 + 1, round(frame_width * 0.80))
            y0 = round(frame_height * 0.20)
            y1 = max(y0 + 1, round(frame_height * 0.80))
            center = gray[y0:y1, x0:x1]
            if previous_gray is not None:
                global_diff = _mean_abs_diff(previous_gray, gray)
                central_diff = _mean_abs_diff(
                    previous_gray[y0:y1, x0:x1],
                    center,
                )
                times.append(float(timestamp))
                global_diffs.append(float(global_diff))
                central_diffs.append(float(central_diff))
                if global_diff > diff_threshold:
                    cut_times.append(float(timestamp))
            previous_gray = gray
    finally:
        source.close()
    return {
        "times": np.asarray(times, dtype=np.float64),
        "global_diff": np.asarray(global_diffs, dtype=np.float64),
        "central_diff": np.asarray(central_diffs, dtype=np.float64),
        "cut_times": cut_times,
    }


def _scan_audio(
    video_path: str,
    context: Mapping[str, Any],
    params: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """Extract transients, short-window energy and a voice-band heuristic from audio.

    Args:
        video_path: Local source video path.
        context: Pipeline context carrying optional audio artifacts.
        params: Effective moment parameters.

    Returns:
        Audio signal arrays keyed by ``times``, ``onset``, ``rms``, ``voice_ratio``
        and ``transient_times``. Empty arrays are returned when audio is unavailable.
    """
    empty = {
        "times": np.asarray([], dtype=np.float64),
        "onset": np.asarray([], dtype=np.float64),
        "rms": np.asarray([], dtype=np.float64),
        "voice_ratio": np.asarray([], dtype=np.float64),
        "transient_times": np.asarray([], dtype=np.float64),
    }
    try:
        audio_path = AudioMeasurer()._resolve_audio_path(video_path, dict(context))
        samples, sample_rate = librosa.load(
            audio_path,
            sr=DEFAULT_SAMPLE_RATE,
            mono=True,
        )
        audio = np.asarray(samples, dtype=np.float32)
        if audio.size == 0 or sample_rate <= 0.0:
            return empty
        hop_length = int(params.get("moment_audio_hop") or DEFAULT_AUDIO_HOP_LENGTH)
        n_fft = int(params.get("moment_audio_n_fft") or DEFAULT_AUDIO_N_FFT)
        onset = np.asarray(
            librosa.onset.onset_strength(
                y=audio,
                sr=float(sample_rate),
                hop_length=hop_length,
            ),
            dtype=np.float64,
        )
        rms = np.asarray(
            librosa.feature.rms(
                y=audio,
                frame_length=n_fft,
                hop_length=hop_length,
            )[0],
            dtype=np.float64,
        )
        spectrum = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))
        frequencies = librosa.fft_frequencies(sr=float(sample_rate), n_fft=n_fft)
        voice_band = spectrum[
            (frequencies >= DEFAULT_VOICE_LOW_HZ)
            & (frequencies <= DEFAULT_VOICE_HIGH_HZ)
        ].sum(axis=0)
        total_band = spectrum.sum(axis=0)
        voice_ratio = np.asarray(
            voice_band / (total_band + 1e-9),
            dtype=np.float64,
        )
        frame_count = min(onset.size, rms.size, voice_ratio.size)
        if frame_count == 0:
            return empty
        onset = onset[:frame_count]
        rms = rms[:frame_count]
        voice_ratio = voice_ratio[:frame_count]
        times = np.asarray(
            librosa.frames_to_time(
                np.arange(frame_count),
                sr=float(sample_rate),
                hop_length=hop_length,
                n_fft=n_fft,
            ),
            dtype=np.float64,
        )
        onset_norm = _normalize_series(onset)
        refractory = float(
            params.get("moment_blip_refractory_seconds")
            or DEFAULT_AUDIO_BLIP_REFRACTORY_SECONDS
        )
        min_score = float(
            params.get("moment_blip_min_score") or DEFAULT_AUDIO_BLIP_MIN_SCORE
        )
        transient_indices = pick_peak_indices(
            times,
            onset_norm,
            refractory,
            min_score,
        )
        transient_times = np.asarray(
            [float(times[index]) for index in transient_indices],
            dtype=np.float64,
        )
        return {
            "times": times,
            "onset": onset,
            "rms": rms,
            "voice_ratio": voice_ratio,
            "transient_times": transient_times,
        }
    except Exception:  # noqa: BLE001
        return empty


def _fuse_signals(
    grid: np.ndarray,
    *,
    motion: np.ndarray,
    audio_onset: np.ndarray,
    audio_energy: np.ndarray,
    visual_change: np.ndarray,
    scene_cut: np.ndarray,
) -> np.ndarray:
    """Fuse normalized modality signals into a single moment score series.

    Args:
        grid: Common timeline in seconds.
        motion: Normalized motion energy.
        audio_onset: Normalized audio transient strength.
        audio_energy: Normalized short-window RMS energy.
        visual_change: Normalized global/central frame change.
        scene_cut: Binary hard-cut support.

    Returns:
        A fused score array aligned with ``grid``.
    """
    del grid
    fused = (
        MOMENT_FUSION_WEIGHTS["motion"] * motion
        + MOMENT_FUSION_WEIGHTS["audio_transient"] * audio_onset
        + MOMENT_FUSION_WEIGHTS["audio_energy"] * audio_energy
        + MOMENT_FUSION_WEIGHTS["visual_change"] * visual_change
        + MOMENT_FUSION_WEIGHTS["scene_cut"] * scene_cut
    )
    return np.clip(fused, 0.0, 1.0)


def _setup_time(
    grid: np.ndarray,
    fused: np.ndarray,
    peak_index: int,
    baseline: float,
    peak_score: float,
    params: Mapping[str, Any],
) -> float:
    """Find the action onset before a payoff peak.

    Args:
        grid: Common timeline in seconds.
        fused: Fused score series.
        peak_index: Index of the payoff peak.
        baseline: Background score baseline.
        peak_score: Fused score at the payoff.
        params: Effective moment parameters.

    Returns:
        The setup start timestamp in seconds.
    """
    payoff = float(grid[peak_index])
    lookback = float(params.get("moment_lookback_seconds") or DEFAULT_LOOKBACK_SECONDS)
    minimum = float(
        params.get("moment_min_setup_seconds") or DEFAULT_MIN_SETUP_SECONDS
    )
    threshold = max(0.22 * peak_score, baseline * 1.5, 0.12)
    start_time = max(0.0, payoff - lookback)
    end_time = max(start_time, payoff - minimum)
    start_index = int(np.searchsorted(grid, start_time, side="left"))
    end_index = int(np.searchsorted(grid, end_time, side="right")) - 1
    end_index = max(start_index, min(end_index, peak_index))
    onset_index = peak_index
    while onset_index > start_index and fused[onset_index - 1] >= threshold:
        onset_index -= 1
    onset_index = min(onset_index, end_index)
    return min(payoff - minimum, max(start_time, float(grid[onset_index])))


def _reaction_time(
    grid: np.ndarray,
    fused: np.ndarray,
    peak_index: int,
    baseline: float,
    peak_score: float,
    params: Mapping[str, Any],
) -> float:
    """Find a readable reaction tail after a payoff peak.

    Args:
        grid: Common timeline in seconds.
        fused: Fused score series.
        peak_index: Index of the payoff peak.
        baseline: Background score baseline.
        peak_score: Fused score at the payoff.
        params: Effective moment parameters.

    Returns:
        The reaction end timestamp in seconds.
    """
    payoff = float(grid[peak_index])
    minimum = float(
        params.get("moment_reaction_min_seconds") or DEFAULT_REACTION_MIN_SECONDS
    )
    maximum = float(
        params.get("moment_reaction_max_seconds") or DEFAULT_REACTION_MAX_SECONDS
    )
    threshold = max(0.35 * peak_score, baseline * 1.2, 0.1)
    start_index = int(np.searchsorted(grid, payoff + minimum, side="left"))
    end_index = int(np.searchsorted(grid, payoff + maximum, side="right")) - 1
    for index in range(start_index, max(start_index, end_index) + 1):
        if index < fused.size and fused[index] <= threshold:
            return float(grid[index])
    return min(float(grid[-1]) if grid.size else payoff + maximum, payoff + maximum)


def _moment_from_peak(
    grid: np.ndarray,
    fused: np.ndarray,
    index: int,
    baseline: float,
    signals: Mapping[str, np.ndarray],
    params: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a key-moment dictionary from one fused-score peak.

    Args:
        grid: Common timeline in seconds.
        fused: Fused score series.
        index: Peak index.
        baseline: Background score baseline.
        signals: Normalized modality signal arrays.
        params: Effective moment parameters.

    Returns:
        A key-moment dictionary with payoff, setup and reaction timestamps.
    """
    payoff = float(grid[index])
    peak_score = float(fused[index])
    setup_start = _setup_time(grid, fused, index, baseline, peak_score, params)
    reaction_end = _reaction_time(grid, fused, index, baseline, peak_score, params)
    return {
        "payoff": round(payoff, 6),
        "setup_start": round(max(0.0, setup_start), 6),
        "reaction_end": round(max(reaction_end, payoff + 0.01), 6),
        "score": round(peak_score, 6),
        "signals": {
            name: round(float(values[index]), 6)
            for name, values in signals.items()
            if values.size > index
        },
    }


def detect_key_moments(
    grid: np.ndarray,
    fused: np.ndarray,
    signals: Mapping[str, np.ndarray],
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Turn a fused score series into de-duplicated key moments.

    Audio-only peaks without visual or motion confirmation are dropped. Each
    surviving peak gets a setup look-back and a readable reaction tail.

    Args:
        grid: Common timeline in seconds.
        fused: Fused score series.
        signals: Normalized modality signal arrays used for confirmation.
        params: Optional moment parameter overrides.

    Returns:
        Key-moment dictionaries sorted by payoff time.
    """
    merged = dict(params or {})
    if grid.size == 0 or fused.size == 0:
        return []
    refractory = float(
        merged.get("moment_peak_refractory_seconds")
        or DEFAULT_PEAK_REFRACTORY_SECONDS
    )
    candidate_indices = pick_peak_indices(grid, fused, refractory, 0.0)
    if not candidate_indices:
        candidate_indices = [int(np.argmax(fused))]
    peak_max = float(np.max(fused))
    min_score = max(
        float(merged.get("moment_min_score") or DEFAULT_MIN_MOMENT_SCORE),
        float(merged.get("moment_min_relative_peak") or DEFAULT_MIN_RELATIVE_PEAK)
        * peak_max,
    )
    support_threshold = float(
        merged.get("moment_support_threshold") or DEFAULT_SUPPORT_THRESHOLD
    )
    baseline = float(np.median(fused))
    moments: list[dict[str, Any]] = []
    for index in candidate_indices:
        score = float(fused[index])
        if score < min_score:
            continue
        motion = signals.get("motion", np.zeros(fused.shape))
        visual = signals.get("visual_change", np.zeros(fused.shape))
        cuts = signals.get("scene_cut", np.zeros(fused.shape))
        audio = signals.get("audio_transient", np.zeros(fused.shape))
        support = max(
            float(motion[index]) if motion.size > index else 0.0,
            float(visual[index]) if visual.size > index else 0.0,
            float(cuts[index]) if cuts.size > index else 0.0,
        )
        audio_strength = float(audio[index]) if audio.size > index else 0.0
        if audio_strength >= 0.5 and support < support_threshold:
            continue
        moments.append(
            _moment_from_peak(grid, fused, index, baseline, signals, merged)
        )
    return sorted(moments, key=lambda moment: float(moment["payoff"]))


def merge_moments_into_arcs(
    moments: Sequence[Mapping[str, Any]],
    merge_payoff_seconds: float = DEFAULT_MERGE_PAYOFF_SECONDS,
) -> list[dict[str, Any]]:
    """Merge overlapping or close key moments into multi-payoff arcs.

    Args:
        moments: Key-moment dictionaries with ``payoff``, ``setup_start``,
            ``reaction_end`` and ``score``.
        merge_payoff_seconds: Maximum payoff gap that still merges into one arc.

    Returns:
        Arc dictionaries sorted by setup start, each keeping every payoff time.
    """
    arcs: list[dict[str, Any]] = []
    for moment in sorted(moments, key=lambda item: float(item["payoff"])):
        payoff = float(moment["payoff"])
        setup_start = float(moment["setup_start"])
        reaction_end = float(moment["reaction_end"])
        score = float(moment.get("score") or 0.0)
        signals = dict(moment.get("signals") or {})
        if arcs:
            last = arcs[-1]
            close = any(
                abs(payoff - float(value)) <= merge_payoff_seconds + 1e-9
                for value in last["payoffs"]
            )
            overlap = setup_start <= float(last["reaction_end"]) + 1e-6
            if close or overlap:
                last["setup_start"] = round(
                    min(float(last["setup_start"]), setup_start),
                    6,
                )
                last["reaction_end"] = round(
                    max(float(last["reaction_end"]), reaction_end),
                    6,
                )
                last["payoffs"].append(round(payoff, 6))
                last["payoffs"] = sorted(set(last["payoffs"]))
                if score > float(last["score"]):
                    last["score"] = round(score, 6)
                    last["payoff"] = round(payoff, 6)
                for name, value in signals.items():
                    last["signals"][name] = max(
                        float(last["signals"].get(name) or 0.0),
                        float(value or 0.0),
                    )
                continue
        arcs.append(
            {
                "setup_start": round(setup_start, 6),
                "payoff": round(payoff, 6),
                "reaction_end": round(reaction_end, 6),
                "score": round(score, 6),
                "payoffs": [round(payoff, 6)],
                "signals": {name: round(float(value), 6) for name, value in signals.items()},
            }
        )
    for arc in arcs:
        arc["moment_count"] = len(arc["payoffs"])
        arc["payoff"] = round(float(arc["payoff"]), 6)
    return sorted(arcs, key=lambda arc: float(arc["setup_start"]))


def _merge_windows(
    windows: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping or touching dense-analysis windows.

    Args:
        windows: ``(start, end)`` windows in seconds.

    Returns:
        Merged windows sorted by start.
    """
    merged: list[tuple[float, float]] = []
    for start, end in sorted(windows):
        if merged and start <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _scan_dense(
    video_path: str,
    probe: Mapping[str, Any],
    params: Mapping[str, Any],
    windows: Sequence[tuple[float, float]],
) -> dict[str, np.ndarray]:
    """Run a dense frame/motion scan only inside candidate windows.

    Args:
        video_path: Local source video path.
        probe: Probe details with width, height and fps.
        params: Effective moment parameters.
        windows: Merged candidate windows in seconds.

    Returns:
        Dense signal arrays keyed by ``times``, ``global_diff``,
        ``central_diff`` and ``motion_energy``.
    """
    empty = {
        "times": np.asarray([], dtype=np.float64),
        "global_diff": np.asarray([], dtype=np.float64),
        "central_diff": np.asarray([], dtype=np.float64),
        "motion_energy": np.asarray([], dtype=np.float64),
    }
    if not windows:
        return empty
    width = int(probe.get("width") or 0)
    height = int(probe.get("height") or 0)
    fps = float(probe.get("fps") or 0.0)
    if width <= 0 or height <= 0 or fps <= 0.0:
        return empty
    analysis_width = int(
        params.get("moment_dense_analysis_width") or DEFAULT_DENSE_ANALYSIS_WIDTH
    )
    target_fps = float(
        params.get("moment_dense_fps") or DEFAULT_DENSE_TARGET_FPS
    )
    frame_interval = max(1, round(fps / target_fps)) if target_fps > 0.0 else 1
    frame_step = float(frame_interval) / fps

    def _covered(timestamp: float, padding: float = 0.0) -> bool:
        return any(
            start - padding <= timestamp <= end + padding for start, end in windows
        )

    source = FrameSource(
        video_path,
        width,
        height,
        fps,
        analysis_width=analysis_width,
        frame_interval=frame_interval,
    )
    times: list[float] = []
    global_diffs: list[float] = []
    central_diffs: list[float] = []
    motion_energies: list[float] = []
    previous_gray: np.ndarray | None = None
    previous_timestamp: float | None = None
    try:
        for timestamp, frame in source.frames():
            timestamp = float(timestamp)
            if not _covered(timestamp, padding=2.0 * frame_step):
                previous_gray = None
                previous_timestamp = None
                continue
            gray = (
                cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
                if frame.ndim == 3
                else frame
            )
            if gray.size == 0:
                continue
            if (
                previous_gray is not None
                and previous_timestamp is not None
                and timestamp - previous_timestamp <= 2.0 * frame_step + 1e-6
                and _covered(timestamp)
            ):
                frame_height, frame_width = gray.shape[:2]
                x0 = round(frame_width * 0.20)
                x1 = max(x0 + 1, round(frame_width * 0.80))
                y0 = round(frame_height * 0.20)
                y1 = max(y0 + 1, round(frame_height * 0.80))
                global_diff = _mean_abs_diff(previous_gray, gray)
                central_diff = _mean_abs_diff(
                    previous_gray[y0:y1, x0:x1],
                    gray[y0:y1, x0:x1],
                )
                motion_energy = _mean_magnitude(
                    _compute_flow(previous_gray, gray)
                )
                times.append(timestamp)
                global_diffs.append(float(global_diff))
                central_diffs.append(float(central_diff))
                motion_energies.append(float(motion_energy))
            previous_gray = gray
            previous_timestamp = timestamp
    finally:
        source.close()
    return {
        "times": np.asarray(times, dtype=np.float64),
        "global_diff": np.asarray(global_diffs, dtype=np.float64),
        "central_diff": np.asarray(central_diffs, dtype=np.float64),
        "motion_energy": np.asarray(motion_energies, dtype=np.float64),
    }


def refine_moments_from_dense(
    coarse_moments: Sequence[Mapping[str, Any]],
    dense: Mapping[str, np.ndarray],
    audio: Mapping[str, np.ndarray],
    duration: float,
    fps: float,
    params: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Refine coarse payoffs with dense frame/motion/audio analysis.

    Args:
        coarse_moments: Key moments detected by the coarse pass.
        dense: Dense signal arrays from :func:`_scan_dense`.
        audio: Full-resolution audio signal arrays.
        duration: Source duration in seconds.
        fps: Source frame rate.
        params: Optional moment parameter overrides.

    Returns:
        Refined key moments. Coarse moments are kept when a dense window yields
        no usable peak.
    """
    merged_params = dict(params or {})
    dense_times = np.asarray(dense.get("times", []), dtype=np.float64)
    if dense_times.size == 0 or not coarse_moments:
        return [dict(moment) for moment in coarse_moments]
    radius = float(
        merged_params.get("moment_dense_radius_seconds")
        or DEFAULT_DENSE_RADIUS_SECONDS
    )
    windows = _merge_windows(
        [
            (max(0.0, float(moment["payoff"]) - radius), min(duration, float(moment["payoff"]) + radius))
            for moment in coarse_moments
        ]
    )
    grid_step = float(
        merged_params.get("moment_dense_grid_seconds")
        or (1.0 / fps if fps > 0.0 else DEFAULT_DENSE_GRID_SECONDS)
    )
    grid_step = max(min(grid_step, DEFAULT_DENSE_GRID_SECONDS), 1.0 / 120.0)
    dense_global = np.asarray(dense.get("global_diff", []), dtype=np.float64)
    dense_central = np.asarray(dense.get("central_diff", []), dtype=np.float64)
    dense_motion = np.asarray(dense.get("motion_energy", []), dtype=np.float64)
    audio_times = np.asarray(audio.get("times", []), dtype=np.float64)
    onset = np.asarray(audio.get("onset", []), dtype=np.float64)
    rms = np.asarray(audio.get("rms", []), dtype=np.float64)
    voice_ratio = np.asarray(audio.get("voice_ratio", []), dtype=np.float64)
    diff_threshold = float(
        merged_params.get("frame_diff_threshold") or DEFAULT_FRAME_DIFF_THRESHOLD
    )
    refined: list[dict[str, Any]] = []
    for start, end in windows:
        indices = np.flatnonzero(
            (dense_times >= start - 1e-9) & (dense_times <= end + 1e-9)
        )
        if indices.size == 0:
            continue
        window_times = dense_times[indices]
        fine_grid = np.arange(start, end + grid_step * 0.5, grid_step, dtype=np.float64)
        if fine_grid.size < 2:
            continue
        visual_change = np.maximum(
            _normalize_series(_nearest_in_window(window_times, dense_global[indices], fine_grid, grid_step * 1.5)),
            _normalize_series(_nearest_in_window(window_times, dense_central[indices], fine_grid, grid_step * 1.5)),
        )
        motion = _normalize_series(
            _max_in_window(window_times, dense_motion[indices], fine_grid, grid_step * 1.5)
        )
        audio_onset = _normalize_series(
            _max_in_window(audio_times, onset, fine_grid, 0.05)
        )
        audio_energy = _normalize_series(
            _max_in_window(audio_times, rms, fine_grid, 0.08)
        )
        voice = _nearest_in_window(audio_times, voice_ratio, fine_grid, 0.08)
        scene_cut = np.zeros(fine_grid.shape, dtype=np.float64)
        for dense_index in indices.tolist():
            if float(dense_global[dense_index]) > diff_threshold:
                scene_cut[np.abs(fine_grid - float(dense_times[dense_index])) <= grid_step * 1.5] = 1.0
        fused = _fuse_signals(
            fine_grid,
            motion=motion,
            audio_onset=audio_onset,
            audio_energy=audio_energy,
            visual_change=visual_change,
            scene_cut=scene_cut,
        )
        signals = {
            "motion": motion,
            "visual_change": visual_change,
            "audio_transient": audio_onset,
            "audio_energy": audio_energy,
            "scene_cut": scene_cut,
            "voice_ratio": voice,
            "speech_like": (voice >= 0.5).astype(np.float64),
        }
        dense_params = dict(merged_params)
        dense_params["moment_peak_refractory_seconds"] = min(
            0.25,
            float(merged_params.get("moment_peak_refractory_seconds") or DEFAULT_PEAK_REFRACTORY_SECONDS),
        )
        refined.extend(
            detect_key_moments(fine_grid, fused, signals, dense_params)
        )
    if not refined:
        return [dict(moment) for moment in coarse_moments]
    deduped: list[dict[str, Any]] = []
    for moment in sorted(refined, key=lambda item: float(item["payoff"])):
        if deduped and abs(float(moment["payoff"]) - float(deduped[-1]["payoff"])) < 0.15:
            if float(moment.get("score") or 0.0) > float(deduped[-1].get("score") or 0.0):
                deduped[-1] = moment
            continue
        deduped.append(moment)
    for coarse in coarse_moments:
        payoff = float(coarse["payoff"])
        if not any(abs(payoff - float(moment["payoff"])) <= 0.35 for moment in deduped):
            deduped.append(dict(coarse))
    return sorted(deduped, key=lambda moment: float(moment["payoff"]))


class MomentMeasurer:
    """Deterministic general-purpose key-moment and arc measurer.

    The measurer runs a cheap visual change scan, audio transient/energy analysis
    and motion-window fusion, then emits ``moment`` and ``arc`` measurements with
    exact timestamps and confidence 1.0. It never invents a moment when neither
    visual/motion nor audio evidence is present.
    """

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        """Configure the moment measurer.

        Args:
            params: Optional overrides for fusion thresholds and analysis cadence.
        """
        self.params = dict(params or {})

    def measure(
        self,
        video_path: str,
        context: dict[str, Any] | None = None,
    ) -> list[Measurement]:
        """Return deterministic moment and arc measurements for ``video_path``.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional pipeline context carrying motion measurements,
                artifacts and measurement parameters.

        Returns:
            Moment measurements followed by merged arc measurements, all with
            exact timestamps and confidence 1.0.
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        merged: dict[str, Any] = dict(self.params)
        merged.update(ctx.get("measurement_params") or {})
        probe = self._probe(video_path, ctx)
        duration = float(probe.get("duration_seconds") or 0.0)
        if duration <= 0.0:
            return []
        grid_seconds = float(merged.get("moment_grid_seconds") or DEFAULT_GRID_SECONDS)
        grid = np.arange(0.0, duration + grid_seconds * 0.5, grid_seconds, dtype=np.float64)
        if grid.size == 0:
            return []

        visual = _scan_visual(video_path, probe, merged)
        audio = _scan_audio(video_path, ctx, merged)
        visual_times = np.asarray(visual["times"], dtype=np.float64)
        global_diff = np.asarray(visual["global_diff"], dtype=np.float64)
        central_diff = np.asarray(visual["central_diff"], dtype=np.float64)
        cut_times = np.asarray(list(visual["cut_times"]), dtype=np.float64)
        audio_times = np.asarray(audio["times"], dtype=np.float64)
        onset = np.asarray(audio["onset"], dtype=np.float64)
        rms = np.asarray(audio["rms"], dtype=np.float64)
        voice_ratio = np.asarray(audio["voice_ratio"], dtype=np.float64)

        motion = _normalize_series(_motion_series(_motion_windows(ctx), grid))
        visual_global = _normalize_series(
            _nearest_in_window(visual_times, global_diff, grid, 0.12)
        )
        visual_central = _normalize_series(
            _nearest_in_window(visual_times, central_diff, grid, 0.12)
        )
        visual_change = np.maximum(visual_global, visual_central)
        audio_onset = _normalize_series(
            _max_in_window(audio_times, onset, grid, 0.08)
        )
        audio_energy = _normalize_series(
            _max_in_window(audio_times, rms, grid, 0.10)
        )
        voice = _nearest_in_window(audio_times, voice_ratio, grid, 0.10)
        scene_cut = np.zeros(grid.shape, dtype=np.float64)
        for cut in cut_times.tolist():
            scene_cut[np.abs(grid - float(cut)) <= 0.08] = 1.0

        fused = _fuse_signals(
            grid,
            motion=motion,
            audio_onset=audio_onset,
            audio_energy=audio_energy,
            visual_change=visual_change,
            scene_cut=scene_cut,
        )
        signals = {
            "motion": motion,
            "visual_change": visual_change,
            "audio_transient": audio_onset,
            "audio_energy": audio_energy,
            "scene_cut": scene_cut,
            "voice_ratio": voice,
            "speech_like": (voice >= 0.5).astype(np.float64),
        }
        moments = detect_key_moments(grid, fused, signals, merged)
        if moments:
            dense_windows = _merge_windows(
                [
                    (
                        max(
                            0.0,
                            float(moment["payoff"])
                            - float(
                                merged.get("moment_dense_radius_seconds")
                                or DEFAULT_DENSE_RADIUS_SECONDS
                            ),
                        ),
                        min(
                            duration,
                            float(moment["payoff"])
                            + float(
                                merged.get("moment_dense_radius_seconds")
                                or DEFAULT_DENSE_RADIUS_SECONDS
                            ),
                        ),
                    )
                    for moment in moments
                ]
            )
            dense = _scan_dense(video_path, probe, merged, dense_windows)
            moments = refine_moments_from_dense(
                moments,
                dense,
                audio,
                duration,
                float(probe.get("fps") or 0.0),
                merged,
            )
        arcs = merge_moments_into_arcs(
            moments,
            float(
                merged.get("moment_merge_payoff_seconds")
                or DEFAULT_MERGE_PAYOFF_SECONDS
            ),
        )
        return self._to_measurements(moments, arcs, merged)

    def _to_measurements(
        self,
        moments: Sequence[Mapping[str, Any]],
        arcs: Sequence[Mapping[str, Any]],
        params: Mapping[str, Any],
    ) -> list[Measurement]:
        """Convert moment and arc dictionaries into deterministic measurements.

        Args:
            moments: Key-moment dictionaries.
            arcs: Merged arc dictionaries.
            params: Effective moment parameters for provenance.

        Returns:
            Moment measurements followed by arc measurements.
        """
        provenance = DeterministicProvenance(
            type="deterministic",
            algorithm="multimodal_moment_fusion",
            version=MOMENT_VERSION,
            params={
                "grid_seconds": float(
                    params.get("moment_grid_seconds") or DEFAULT_GRID_SECONDS
                ),
                "merge_payoff_seconds": float(
                    params.get("moment_merge_payoff_seconds")
                    or DEFAULT_MERGE_PAYOFF_SECONDS
                ),
            },
        )
        confidence = Confidence(score=1.0, rationale="deterministic/exact")
        measurements: list[Measurement] = []
        for index, moment in enumerate(moments, start=1):
            measurements.append(
                Measurement(
                    measurement_id=f"meas_moment_{index:03d}",
                    video_id="",
                    type="moment",
                    start=float(moment["setup_start"]),
                    end=float(moment["reaction_end"]),
                    value={
                        "payoff": float(moment["payoff"]),
                        "setup_start": float(moment["setup_start"]),
                        "reaction_end": float(moment["reaction_end"]),
                        "score": float(moment["score"]),
                        "signals": dict(moment.get("signals") or {}),
                    },
                    confidence=confidence,
                    provenance=provenance,
                    exact=True,
                )
            )
        for index, arc in enumerate(arcs, start=1):
            measurements.append(
                Measurement(
                    measurement_id=f"meas_arc_{index:03d}",
                    video_id="",
                    type="arc",
                    start=float(arc["setup_start"]),
                    end=float(arc["reaction_end"]),
                    value={
                        "setup_start": float(arc["setup_start"]),
                        "payoff": float(arc["payoff"]),
                        "reaction_end": float(arc["reaction_end"]),
                        "payoffs": [float(value) for value in arc["payoffs"]],
                        "score": float(arc["score"]),
                        "moment_count": int(arc.get("moment_count") or len(arc["payoffs"])),
                        "signals": dict(arc.get("signals") or {}),
                    },
                    confidence=confidence,
                    provenance=provenance,
                    exact=True,
                )
            )
        return measurements

    @staticmethod
    def _probe(video_path: str, context: Mapping[str, Any]) -> dict[str, Any]:
        """Probe the source video, preferring an ingest result when available.

        Args:
            video_path: Local source video path.
            context: Pipeline context that may carry an ingest result.

        Returns:
            Probe details with duration, dimensions and fps fields.
        """
        ingest = context.get("ingest")
        if ingest is not None and hasattr(ingest, "duration_seconds"):
            return {
                "duration_seconds": float(ingest.duration_seconds),
                "width": int(ingest.width),
                "height": int(ingest.height),
                "fps": float(ingest.fps),
            }
        return media.probe_video(video_path)


__all__ = [
    "DEFAULT_DENSE_RADIUS_SECONDS",
    "DEFAULT_GRID_SECONDS",
    "DEFAULT_MERGE_PAYOFF_SECONDS",
    "DEFAULT_MIN_MOMENT_SCORE",
    "DEFAULT_PEAK_REFRACTORY_SECONDS",
    "DEFAULT_REACTION_MAX_SECONDS",
    "DEFAULT_REACTION_MIN_SECONDS",
    "MOMENT_VERSION",
    "MomentMeasurer",
    "detect_key_moments",
    "merge_moments_into_arcs",
    "refine_moments_from_dense",
]
