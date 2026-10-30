"""Deterministic song understanding for beat-aligned edit planning.

The song layer derives tempo, bars/downbeats, section labels, per-band drum onsets,
an RMS energy curve, risers and silences directly from audio. It is a deterministic
measurement aid: optional AI mood or lyric text may be attached elsewhere, but it must
never override or rewrite these timings.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import librosa
import numpy as np

SONG_VERSION = "1.0.0"
DEFAULT_SAMPLE_RATE = 22050
DEFAULT_HOP_LENGTH = 512
DEFAULT_START_BPM = 140.0
ENERGY_STEP_SECONDS = 0.25
HALF_DOUBLE_MIN_RATIO = 1.8
HALF_DOUBLE_MAX_RATIO = 2.2
BEAT_ALIGNMENT_TOLERANCE_SECONDS = 0.12
MIN_SECTION_BARS = 2
MAX_BAND_ONSETS = 600
DRUM_BANDS: Mapping[str, tuple[float, float]] = {
    "kick": (30.0, 120.0),
    "snare": (1200.0, 3500.0),
    "hat": (6000.0, 12000.0),
    "bass": (40.0, 200.0),
}
BAND_REFRACTORY_SECONDS: Mapping[str, float] = {
    "kick": 0.14,
    "snare": 0.10,
    "hat": 0.05,
    "bass": 0.12,
}
SECTION_KINDS = ("intro", "build", "drop", "breakdown", "outro")


def _round(value: float, digits: int = 6) -> float:
    """Return ``value`` as a rounded finite float.

    Args:
        value: Numeric value.
        digits: Decimal places to keep.

    Returns:
        The rounded float.
    """
    number = float(value)
    if not math.isfinite(number):
        return 0.0
    return round(number, digits)


def _empty_song(music_path: str | Path, duration_seconds: float = 0.0) -> dict[str, Any]:
    """Return the empty deterministic song analysis used when audio is unusable.

    Args:
        music_path: Music file path.
        duration_seconds: Known duration in seconds.

    Returns:
        An analysis dictionary with empty timing lists.
    """
    return {
        "music": str(Path(music_path).resolve()),
        "duration_seconds": _round(duration_seconds),
        "tempo_bpm": 0.0,
        "beat_times": [],
        "downbeats": [],
        "bars": [],
        "sections": [],
        "drums": {name: [] for name in DRUM_BANDS},
        "energy_curve": [],
        "risers": [],
        "silences": [],
    }


def _alignment_score(
    onset_times: np.ndarray | Sequence[float],
    beat_times: np.ndarray | Sequence[float],
    tolerance: float = BEAT_ALIGNMENT_TOLERANCE_SECONDS,
) -> float:
    """Return the F1 agreement of a beat grid with detected onsets.

    Args:
        onset_times: Onset timestamps in seconds.
        beat_times: Candidate beat timestamps in seconds.
        tolerance: Maximum beat/onset distance in seconds.

    Returns:
        An F1 score in the ``0..1`` range.
    """
    onsets = np.asarray(onset_times, dtype=np.float64)
    beats = np.asarray(beat_times, dtype=np.float64)
    if onsets.size == 0 or beats.size == 0:
        return 0.0
    distances = np.abs(onsets[:, None] - beats[None, :])
    beat_hit = float(np.mean(np.min(distances, axis=0) <= tolerance))
    onset_hit = float(np.mean(np.min(distances, axis=1) <= tolerance))
    total = beat_hit + onset_hit
    if total <= 0.0:
        return 0.0
    return 2.0 * beat_hit * onset_hit / total


def _tempo_grid(
    samples: np.ndarray,
    sample_rate: float,
    onset_times: np.ndarray | Sequence[float],
) -> tuple[float, list[float]]:
    """Choose a tempo grid, resolving half/double ambiguity by onset alignment.

    Args:
        samples: Mono audio samples.
        sample_rate: Sample rate in Hz.
        onset_times: Detected onset timestamps for alignment scoring.

    Returns:
        A tuple of the selected tempo in BPM and sorted beat timestamps.
    """
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[float, int]] = set()
    for start_bpm in (None, DEFAULT_START_BPM):
        try:
            kwargs: dict[str, Any] = {} if start_bpm is None else {"start_bpm": start_bpm}
            tempo_value, beat_frames = librosa.beat.beat_track(
                y=samples,
                sr=float(sample_rate),
                **kwargs,
            )
            beat_values = np.asarray(
                librosa.frames_to_time(
                    np.asarray(beat_frames).reshape(-1),
                    sr=float(sample_rate),
                ),
                dtype=np.float64,
            )
            tempo_array = np.asarray(tempo_value).reshape(-1)
            tempo = float(tempo_array[0]) if tempo_array.size else 0.0
        except (ValueError, FloatingPointError):
            continue
        if tempo <= 0.0 or beat_values.size == 0:
            continue
        key = (round(tempo, 3), int(beat_values.size))
        if key in seen:
            continue
        seen.add(key)
        beats = [round(float(value), 6) for value in beat_values]
        candidates.append(
            {
                "tempo_bpm": tempo,
                "beats": beats,
                "alignment_score": _alignment_score(onset_times, beats),
                "start_bpm": start_bpm,
            }
        )
    if not candidates:
        return 0.0, []

    def _is_half_double(first: float, second: float) -> bool:
        if first <= 0.0 or second <= 0.0:
            return False
        ratio = max(first, second) / min(first, second)
        return HALF_DOUBLE_MIN_RATIO <= ratio <= HALF_DOUBLE_MAX_RATIO

    ambiguous = any(
        _is_half_double(
            float(candidates[first]["tempo_bpm"]),
            float(candidates[second]["tempo_bpm"]),
        )
        for first in range(len(candidates))
        for second in range(first + 1, len(candidates))
    )
    if ambiguous:
        selected = max(
            candidates,
            key=lambda candidate: (
                float(candidate.get("alignment_score") or 0.0),
                float(candidate.get("tempo_bpm") or 0.0),
            ),
        )
    else:
        selected = next(
            (candidate for candidate in candidates if candidate.get("start_bpm") is None),
            candidates[0],
        )
    return _round(float(selected["tempo_bpm"]), 3), list(selected["beats"])


def _peak_indices(
    scores: np.ndarray,
    refractory_frames: int,
    min_score: float,
) -> list[int]:
    """Pick deterministic local-maximum peak indices with a refractory gap.

    Args:
        scores: Non-negative score array.
        refractory_frames: Minimum gap between accepted peaks in frames.
        min_score: Minimum normalized score for a peak.

    Returns:
        Accepted peak indices sorted by time.
    """
    if scores.size == 0:
        return []
    candidates: list[int] = []
    for index in range(scores.size):
        score = float(scores[index])
        if not math.isfinite(score) or score < min_score:
            continue
        left = float(scores[index - 1]) if index > 0 else -math.inf
        right = float(scores[index + 1]) if index + 1 < scores.size else -math.inf
        if score < left or score < right:
            continue
        if index > 0 and score == left:
            continue
        candidates.append(index)
    candidates.sort(key=lambda item: float(scores[item]), reverse=True)
    accepted: list[int] = []
    for index in candidates:
        if all(abs(index - other) >= refractory_frames for other in accepted):
            accepted.append(index)
    return sorted(accepted)


def _energy_curve(
    samples: np.ndarray,
    sample_rate: float,
    hop_length: int,
) -> tuple[list[dict[str, float]], np.ndarray, np.ndarray]:
    """Build a decimated RMS energy curve from audio.

    Args:
        samples: Mono audio samples.
        sample_rate: Sample rate in Hz.
        hop_length: STFT hop length in samples.

    Returns:
        A tuple of the public curve, the raw RMS frames and their timestamps.
    """
    if samples.size == 0:
        empty = np.asarray([], dtype=np.float64)
        return [], empty, empty
    rms = np.asarray(
        librosa.feature.rms(y=samples, frame_length=2048, hop_length=hop_length)[0],
        dtype=np.float64,
    )
    times = np.asarray(
        librosa.frames_to_time(
            np.arange(rms.shape[0]),
            sr=float(sample_rate),
            hop_length=hop_length,
            n_fft=2048,
        ),
        dtype=np.float64,
    )
    if rms.size == 0:
        return [], rms, times
    block_count = math.ceil(float(times[-1]) / ENERGY_STEP_SECONDS) + 1
    curve: list[dict[str, float]] = []
    for block in range(block_count):
        start = block * ENERGY_STEP_SECONDS
        end = start + ENERGY_STEP_SECONDS
        mask = (times >= start - 1e-9) & (times < end - 1e-9)
        if not bool(np.any(mask)):
            continue
        curve.append(
            {
                "t": _round(start, 3),
                "rms": _round(float(np.mean(rms[mask])), 6),
            }
        )
    return curve, rms, times


def _bars_from_beats(
    beats: Sequence[float],
    downbeat_phase: int,
    duration: float,
) -> list[dict[str, Any]]:
    """Build bar ranges from quarter-note beats and a downbeat phase.

    Args:
        beats: Beat timestamps in seconds.
        downbeat_phase: Beat index (0..3) that starts a bar.
        duration: Song duration in seconds.

    Returns:
        Bar dictionaries with index, start and end timestamps.
    """
    if not beats:
        return []
    downbeats = list(beats[downbeat_phase::4])
    if not downbeats:
        downbeats = [float(beats[0])]
    bars: list[dict[str, Any]] = []
    for index, start in enumerate(downbeats):
        end = downbeats[index + 1] if index + 1 < len(downbeats) else max(duration, float(start))
        if end <= start:
            end = min(duration, start + 60.0 / 129.0 * 4.0)
        bars.append(
            {
                "index": index,
                "start": _round(float(start)),
                "end": _round(float(end)),
            }
        )
    return bars


def _downbeat_phase(
    beats: Sequence[float],
    onset_envelope: np.ndarray,
    sample_rate: float,
    hop_length: int,
) -> int:
    """Choose the bar phase whose beat positions carry the most onset energy.

    Args:
        beats: Beat timestamps in seconds.
        onset_envelope: Onset strength envelope.
        sample_rate: Sample rate in Hz.
        hop_length: Hop length in samples.

    Returns:
        The downbeat phase index in ``0..3``.
    """
    if not beats or onset_envelope.size == 0:
        return 0
    frame_indices = np.asarray(
        librosa.time_to_frames(beats, sr=float(sample_rate), hop_length=hop_length),
        dtype=int,
    )
    frame_indices = np.clip(frame_indices, 0, onset_envelope.size - 1)
    scores = [0.0, 0.0, 0.0, 0.0]
    for position, frame in enumerate(frame_indices):
        scores[position % 4] += float(onset_envelope[frame])
    return int(max(range(4), key=lambda phase: scores[phase]))


def _bar_energy(
    bars: Sequence[Mapping[str, Any]],
    energy_times: np.ndarray,
    rms: np.ndarray,
) -> list[float]:
    """Compute mean RMS for each bar.

    Args:
        bars: Bar dictionaries with start/end timestamps.
        energy_times: RMS frame timestamps.
        rms: RMS frame values.

    Returns:
        Mean RMS per bar.
    """
    values: list[float] = []
    for bar in bars:
        start = float(bar["start"])
        end = float(bar["end"])
        mask = (energy_times >= start - 1e-9) & (energy_times < end - 1e-9)
        values.append(float(np.mean(rms[mask])) if bool(np.any(mask)) else 0.0)
    return values


def _merge_bar_labels(labels: Sequence[str]) -> list[dict[str, int]]:
    """Merge consecutive equal bar labels into section ranges.

    Args:
        labels: Per-bar labels.

    Returns:
        A list of ``{"start_bar", "end_bar", "label"}`` ranges (end exclusive).
    """
    if not labels:
        return []
    ranges: list[dict[str, Any]] = []
    start = 0
    current = labels[0]
    for index in range(1, len(labels)):
        if labels[index] != current:
            ranges.append({"start_bar": start, "end_bar": index, "label": current})
            start = index
            current = labels[index]
    ranges.append({"start_bar": start, "end_bar": len(labels), "label": current})

    merged: list[dict[str, Any]] = []
    for item in ranges:
        if (
            merged
            and item["end_bar"] - item["start_bar"] < MIN_SECTION_BARS
            and merged[-1]["label"] == item["label"]
        ):
            merged[-1]["end_bar"] = item["end_bar"]
            continue
        merged.append(dict(item))
    if len(merged) > 1 and merged[0]["end_bar"] - merged[0]["start_bar"] < MIN_SECTION_BARS:
        merged[1]["start_bar"] = merged[0]["start_bar"]
        merged.pop(0)
    if len(merged) > 1 and merged[-1]["end_bar"] - merged[-1]["start_bar"] < MIN_SECTION_BARS:
        merged[-2]["end_bar"] = merged[-1]["end_bar"]
        merged.pop()
    return merged


def _sections_from_bars(
    bars: Sequence[Mapping[str, Any]],
    bar_energy: Sequence[float],
    duration: float,
) -> list[dict[str, Any]]:
    """Label deterministic song sections from bar energy.

    Args:
        bars: Bar dictionaries with start/end timestamps.
        bar_energy: Mean RMS per bar.
        duration: Song duration in seconds.

    Returns:
        Section dictionaries with kind, start, end, energy and reason.
    """
    if not bars:
        return [
            {
                "kind": "intro",
                "start": 0.0,
                "end": _round(duration),
                "energy": 0.0,
                "reason": "no_bars",
            }
        ]
    energies = np.asarray(bar_energy, dtype=np.float64)
    if energies.size == 0 or float(np.max(energies)) <= 1e-9:
        return [
            {
                "kind": "intro",
                "start": _round(float(bars[0]["start"])),
                "end": _round(duration),
                "energy": 0.0,
                "reason": "silent",
            }
        ]
    high = float(np.percentile(energies, 70))
    low = float(np.percentile(energies, 30))
    labels = ["high" if value >= high else "low" if value <= low else "mid" for value in energies]
    ranges = _merge_bar_labels(labels)
    sections: list[dict[str, Any]] = []
    for position, item in enumerate(ranges):
        start_bar = int(item["start_bar"])
        end_bar = int(item["end_bar"])
        start = float(bars[start_bar]["start"])
        end = float(bars[end_bar - 1]["end"]) if end_bar - 1 < len(bars) else duration
        if position == 0:
            start = 0.0
        if position == len(ranges) - 1:
            end = max(end, duration)
        energy = float(np.mean(energies[start_bar:end_bar]))
        sections.append(
            {
                "kind": "build",
                "start": _round(start),
                "end": _round(end),
                "energy": _round(energy),
                "reason": str(item["label"]),
            }
        )

    sections[0]["kind"] = "intro"
    best_drop: int | None = None
    best_score = -math.inf
    for index in range(1, len(sections)):
        previous = sections[index - 1]
        current = sections[index]
        rise = (float(current["energy"]) - float(previous["energy"])) / (
            abs(float(previous["energy"])) + 1e-9
        )
        score = float(current["energy"]) * (1.0 + max(rise, 0.0))
        if (str(current["reason"]) == "high" or rise > 0.25) and score > best_score:
            best_score = score
            best_drop = index
    if best_drop is None and len(sections) > 1:
        best_drop = int(
            max(
                range(1, len(sections)),
                key=lambda index: float(sections[index]["energy"]),
            )
        )
    if best_drop is not None:
        sections[best_drop]["kind"] = "drop"
        sections[best_drop]["reason"] = "energy_rise"

    if best_drop is not None:
        drop_energy = float(sections[best_drop]["energy"])
        pre_drop = list(range(1, best_drop))
        breakdown_index = (
            min(pre_drop, key=lambda index: float(sections[index]["energy"]))
            if pre_drop
            else None
        )
        if breakdown_index is not None and float(sections[breakdown_index]["energy"]) >= drop_energy * 0.85:
            breakdown_index = None
        for index in range(1, best_drop):
            current = sections[index]
            if index == breakdown_index:
                current["kind"] = "breakdown"
                current["reason"] = "pre_drop_dip"
            else:
                current["kind"] = "build"
                current["reason"] = "pre_drop"
        for index in range(best_drop + 1, len(sections) - 1):
            current = sections[index]
            if float(current["energy"]) >= drop_energy * 0.85:
                current["kind"] = "drop"
                current["reason"] = "drop_body"
            elif float(current["energy"]) < drop_energy * 0.75:
                current["kind"] = "breakdown"
                current["reason"] = "post_drop_dip"
            else:
                current["kind"] = "build"
                current["reason"] = "post_drop"
    if len(sections) > 1:
        sections[-1]["kind"] = "outro"
        sections[-1]["reason"] = "final_section"
    sections = _merge_section_kinds(sections)
    for section in sections:
        section["end"] = _round(min(float(section["end"]), duration))
    return sections


def _merge_section_kinds(sections: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Merge adjacent sections that share the same kind.

    Args:
        sections: Section dictionaries with kind/start/end/energy/reason.

    Returns:
        Merged section dictionaries with weighted mean energy.
    """
    merged: list[dict[str, Any]] = []
    for section in sections:
        current = dict(section)
        if merged and str(merged[-1]["kind"]) == str(current["kind"]):
            previous = merged[-1]
            start = float(previous["start"])
            end = max(float(previous["end"]), float(current["end"]))
            span = max(end - start, 1e-9)
            previous_span = max(float(previous["end"]) - start, 0.0)
            current_span = max(end - float(current["start"]), 0.0)
            energy = (
                float(previous["energy"]) * previous_span
                + float(current["energy"]) * current_span
            ) / span
            previous["end"] = _round(end)
            previous["energy"] = _round(energy)
            previous["reason"] = f"{previous['reason']}+{current['reason']}"
            continue
        merged.append(current)
    return merged


def _risers(
    energy_curve: Sequence[Mapping[str, float]],
    step_seconds: float = ENERGY_STEP_SECONDS,
) -> list[dict[str, Any]]:
    """Detect short monotonic energy risers from the decimated energy curve.

    Args:
        energy_curve: Decimated energy curve entries with ``t`` and ``rms``.
        step_seconds: Time step between curve entries.

    Returns:
        A list of riser dictionaries with start, end and strength.
    """
    if len(energy_curve) < 6:
        return []
    values = np.asarray([float(entry["rms"]) for entry in energy_curve], dtype=np.float64)
    times = np.asarray([float(entry["t"]) for entry in energy_curve], dtype=np.float64)
    window = max(4, round(2.0 / step_seconds))
    risers: list[dict[str, Any]] = []
    active_start: int | None = None
    for end in range(window, len(values)):
        start = end - window
        segment = values[start : end + 1]
        differences = np.diff(segment)
        monotonic = float(np.mean(differences >= -1e-6)) if differences.size else 0.0
        rise = (float(segment[-1]) - float(segment[0])) / (abs(float(segment[0])) + 1e-9)
        if rise >= 0.35 and monotonic >= 0.7:
            if active_start is None:
                active_start = start
        elif active_start is not None:
            risers.append(
                {
                    "start": _round(float(times[active_start])),
                    "end": _round(float(times[end - 1])),
                    "strength": _round(
                        (float(values[end - 1]) - float(values[active_start]))
                        / (abs(float(values[active_start])) + 1e-9)
                    ),
                }
            )
            active_start = None
    if active_start is not None:
        risers.append(
            {
                "start": _round(float(times[active_start])),
                "end": _round(float(times[-1])),
                "strength": _round(
                    (float(values[-1]) - float(values[active_start]))
                    / (abs(float(values[active_start])) + 1e-9)
                ),
            }
        )
    return risers


def _silences(rms: np.ndarray, times: np.ndarray, threshold: float = 0.02) -> list[dict[str, Any]]:
    """Detect silence runs from RMS frames.

    Args:
        rms: RMS frame values.
        times: RMS frame timestamps.
        threshold: RMS below which a frame is silent.

    Returns:
        Silence segments with start, end and duration.
    """
    if rms.size == 0 or times.size == 0:
        return []
    segments: list[dict[str, Any]] = []
    start: float | None = None
    for index, value in enumerate(rms):
        silent = float(value) < threshold
        if silent and start is None:
            start = float(times[index])
        elif not silent and start is not None:
            end = float(times[index])
            if end - start >= 0.25:
                segments.append(
                    {"start": _round(start), "end": _round(end), "duration_seconds": _round(end - start)}
                )
            start = None
    if start is not None:
        end = float(times[-1])
        if end - start >= 0.25:
            segments.append(
                {"start": _round(start), "end": _round(end), "duration_seconds": _round(end - start)}
            )
    return segments


def _band_onsets(
    samples: np.ndarray,
    sample_rate: float,
    hop_length: int,
) -> dict[str, list[float]]:
    """Detect deterministic per-band drum/bass onsets.

    Args:
        samples: Mono audio samples.
        sample_rate: Sample rate in Hz.
        hop_length: STFT hop length in samples.

    Returns:
        Absolute onset timestamps keyed by ``kick``, ``snare``, ``hat`` and ``bass``.
    """
    if samples.size == 0:
        return {name: [] for name in DRUM_BANDS}
    spectrum = np.abs(librosa.stft(samples, n_fft=2048, hop_length=hop_length))
    frequencies = librosa.fft_frequencies(sr=float(sample_rate), n_fft=2048)
    frame_times = librosa.frames_to_time(
        np.arange(spectrum.shape[1]),
        sr=float(sample_rate),
        hop_length=hop_length,
        n_fft=2048,
    )
    onsets: dict[str, list[float]] = {}
    for name, (low_hz, high_hz) in DRUM_BANDS.items():
        band = spectrum[(frequencies >= low_hz) & (frequencies < high_hz)].sum(axis=0)
        flux = np.maximum(np.diff(band, prepend=band[0]), 0.0)
        scale = max(float(np.percentile(flux, 95)), 1e-9)
        normalized = np.clip(flux / scale, 0.0, 1.0)
        frame_rate = float(sample_rate) / float(hop_length)
        refractory = max(1, round(BAND_REFRACTORY_SECONDS[name] * frame_rate))
        accepted = _peak_indices(normalized, refractory, min_score=0.22)
        timestamps = [_round(float(frame_times[index])) for index in accepted]
        onsets[name] = timestamps[-MAX_BAND_ONSETS:] if len(timestamps) > MAX_BAND_ONSETS else timestamps
    return onsets


def analyze_song_from_samples(
    samples: np.ndarray,
    sample_rate: float,
    music_path: str | Path = "",
    duration_seconds: float | None = None,
) -> dict[str, Any]:
    """Derive deterministic song understanding from decoded mono samples.

    Args:
        samples: Mono audio samples.
        sample_rate: Sample rate in Hz.
        music_path: Original music path recorded in the result.
        duration_seconds: Optional duration override.

    Returns:
        A JSON-serializable song analysis with tempo, bars, sections, drums, energy,
        risers and silences.
    """
    if samples.size == 0 or sample_rate <= 0.0:
        return _empty_song(music_path, float(duration_seconds or 0.0))
    duration = float(duration_seconds) if duration_seconds is not None else float(samples.size) / float(sample_rate)
    onset_envelope = np.asarray(
        librosa.onset.onset_strength(y=samples, sr=float(sample_rate), hop_length=DEFAULT_HOP_LENGTH),
        dtype=np.float64,
    )
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_envelope,
        sr=float(sample_rate),
        hop_length=DEFAULT_HOP_LENGTH,
        units="frames",
        backtrack=False,
    )
    onset_times = librosa.frames_to_time(
        np.asarray(onset_frames).reshape(-1),
        sr=float(sample_rate),
        hop_length=DEFAULT_HOP_LENGTH,
    )
    tempo_bpm, beats = _tempo_grid(samples, float(sample_rate), onset_times)
    phase = _downbeat_phase(beats, onset_envelope, float(sample_rate), DEFAULT_HOP_LENGTH)
    bars = _bars_from_beats(beats, phase, duration)
    curve, rms, rms_times = _energy_curve(samples, float(sample_rate), DEFAULT_HOP_LENGTH)
    bar_energy = _bar_energy(bars, rms_times, rms)
    sections = _sections_from_bars(bars, bar_energy, duration)
    return {
        "music": str(Path(music_path).resolve()) if music_path else "",
        "duration_seconds": _round(duration),
        "tempo_bpm": tempo_bpm,
        "beat_times": beats,
        "downbeats": list(beats[phase::4]) if beats else [],
        "bars": bars,
        "sections": sections,
        "drums": _band_onsets(samples, float(sample_rate), DEFAULT_HOP_LENGTH),
        "energy_curve": curve,
        "risers": _risers(curve),
        "silences": _silences(rms, rms_times),
    }


def analyze_song(music_path: str | Path, target_duration: float | None = None) -> dict[str, Any]:
    """Analyze a music file into deterministic song structure and drum onsets.

    Args:
        music_path: Music file path.
        target_duration: Optional duration override; otherwise the decoded duration.

    Returns:
        A song analysis dictionary. Audio load failures return an empty analysis rather
        than inventing timing data.

    Raises:
        Nothing for missing audio: an empty analysis is returned so callers can abstain.
    """
    try:
        samples, sample_rate = librosa.load(str(music_path), sr=DEFAULT_SAMPLE_RATE, mono=True)
    except (OSError, RuntimeError, ValueError):
        return _empty_song(music_path, float(target_duration or 0.0))
    duration = float(target_duration) if target_duration is not None else None
    return analyze_song_from_samples(
        np.asarray(samples, dtype=np.float32),
        float(sample_rate),
        music_path,
        duration,
    )


def song_next_kick_after(song: Mapping[str, Any], timestamp: float) -> float | None:
    """Return the first kick onset at or after ``timestamp``.

    Args:
        song: Song analysis dictionary.
        timestamp: Absolute song timestamp in seconds.

    Returns:
        The kick timestamp, or ``None`` when no later kick exists.
    """
    drums = song.get("drums")
    if not isinstance(drums, Mapping):
        return None
    kicks = drums.get("kick")
    if not isinstance(kicks, Sequence) or isinstance(kicks, (str, bytes)):
        return None
    for value in kicks:
        if isinstance(value, (int, float)) and float(value) >= float(timestamp) - 1e-9:
            return _round(float(value))
    return None


def song_energy_between(
    song: Mapping[str, Any],
    start: float,
    end: float,
) -> dict[str, Any]:
    """Summarize the energy curve over an absolute song time range.

    Args:
        song: Song analysis dictionary.
        start: Range start in seconds.
        end: Range end in seconds.

    Returns:
        Mean/max/min RMS plus the matching curve points.
    """
    curve = song.get("energy_curve")
    if not isinstance(curve, Sequence):
        return {"start": _round(start), "end": _round(end), "mean_rms": None, "max_rms": None, "min_rms": None, "points": []}
    points = [
        dict(entry)
        for entry in curve
        if isinstance(entry, Mapping)
        and start - 1e-9 <= float(entry.get("t") or 0.0) <= end + 1e-9
    ]
    values = [float(entry.get("rms") or 0.0) for entry in points]
    return {
        "start": _round(start),
        "end": _round(end),
        "mean_rms": _round(float(np.mean(values))) if values else None,
        "max_rms": _round(max(values)) if values else None,
        "min_rms": _round(min(values)) if values else None,
        "points": points,
    }


__all__ = [
    "DEFAULT_HOP_LENGTH",
    "DEFAULT_SAMPLE_RATE",
    "DRUM_BANDS",
    "ENERGY_STEP_SECONDS",
    "SECTION_KINDS",
    "SONG_VERSION",
    "analyze_song",
    "analyze_song_from_samples",
    "song_energy_between",
    "song_next_kick_after",
]
