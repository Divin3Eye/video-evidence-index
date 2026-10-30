"""AI-assisted VCE edit plan generation grounded in a VEI index.

The planner condenses deterministic VEI measurements into prompt evidence, selects a
beat-aligned high-energy music window, asks a text model for a VCE edit plan, rewrites
media paths to absolute paths, and optionally validates the plan with the ``vce`` CLI.
No measurement values are invented: every value in the condensed evidence originates
from the supplied index.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from video_evidence_index.edit.moments import (
    check_arcs,
    normalize_arcs,
    normalize_key_moments,
)
from video_evidence_index.edit.song import analyze_song_from_samples
from video_evidence_index.errors import IngestError
from video_evidence_index.providers.base import ProviderUnavailableError, TextProvider
from video_evidence_index.providers.text import OpenCodeTextProvider
from video_evidence_index.providers.vision import (
    OPENCODE_VISION_MODEL,
    _run_opencode_cli,
)
from video_evidence_index.utils.jsonutil import extract_json_object, strip_code_fences

DEFAULT_PLANNER_MODEL = "opencode/deepseek-v4.1-flash-free"
PLAN_TIMEOUT_SECONDS = 1200.0
VISION_HINT_TIMEOUT_SECONDS = 300.0
MUSIC_MIN_START_SECONDS = 15.0
MUSIC_ANALYSIS_START_BPM = 140.0
MUSIC_HALF_DOUBLE_MIN_RATIO = 1.8
MUSIC_HALF_DOUBLE_MAX_RATIO = 2.2
MUSIC_BEAT_ALIGNMENT_TOLERANCE_SECONDS = 0.12
UNDERSTANDING_EXCERPT_CHARS = 4000
MAX_CUTS = 80
MAX_MOTION_WINDOWS = 10
MAX_SHOT_RANGES = 60
MAX_IMPACT_EVENTS = 20
MAX_KEY_MOMENTS = 30
MAX_ARCS = 20
MAX_SCHEMA_CHARS = 12000
PLAN_SCHEMA_VERSION = "0.1.0"
MAX_SPEED_ON_IMPACT = 1.3
TIMELINE_EPSILON_SECONDS = 1e-6
COVERAGE_HACK_ID_PATTERN = re.compile(r"^cov_", re.IGNORECASE)
COVERAGE_HACK_NAME_TOKEN = "coverage hack"

_VIDEO_FIELD_TOKENS = ("video",)
_MUSIC_FIELD_TOKENS = ("music", "soundtrack", "audio")
_PATH_FIELD_TOKENS = ("path", "file", "uri", "url", "src", "source", "asset")


class EditPlanError(RuntimeError):
    """Raised when an edit plan cannot be produced or validated."""


class EditPlanParseError(EditPlanError):
    """Raised when the model completion does not contain a JSON object."""


class EditPlanValidationError(EditPlanError):
    """Raised when a plan still fails VCE validation after one repair pass."""


def _load_json(path: str | Path) -> Any:
    """Load a JSON file.

    Args:
        path: JSON file path.

    Returns:
        The parsed JSON value.

    Raises:
        EditPlanError: If the file cannot be read or parsed.
    """
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise EditPlanError(f"failed to load JSON from {path}: {exc}") from exc


def _read_text(path: str | Path) -> str:
    """Read a UTF-8 text file.

    Args:
        path: Text file path.

    Returns:
        The file contents.

    Raises:
        EditPlanError: If the file cannot be read.
    """
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise EditPlanError(f"failed to read text from {path}: {exc}") from exc


def _round(value: Any, digits: int = 3) -> float | None:
    """Return ``value`` as a rounded float, or ``None`` when it is not numeric.

    Args:
        value: Candidate numeric value.
        digits: Decimal places to keep.

    Returns:
        The rounded float, or ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), digits)


def _aspect_ratio(width: int, height: int) -> str | None:
    """Return the reduced aspect ratio for a frame size.

    Args:
        width: Frame width in pixels.
        height: Frame height in pixels.

    Returns:
        A ratio such as ``16:9``, or ``None`` when dimensions are unusable.
    """
    if width <= 0 or height <= 0:
        return None
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _first_measurement_value(
    measurements: Sequence[Mapping[str, Any]],
    measurement_type: str,
) -> dict[str, Any]:
    """Return the value mapping of the first measurement of ``measurement_type``.

    Args:
        measurements: Index measurements.
        measurement_type: Measurement type name.

    Returns:
        The measurement value mapping, or an empty mapping.
    """
    for measurement in measurements:
        if measurement.get("type") == measurement_type:
            value = measurement.get("value")
            return dict(value) if isinstance(value, Mapping) else {}
    return {}


def _extract_cuts(
    measurements: Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[dict[str, Any]]]:
    """Extract hard cuts and non-cut transitions from deterministic shot measurements.

    Args:
        measurements: Index measurements of type ``shots``.

    Returns:
        A tuple of sorted hard-cut timestamps and transition dictionaries.
    """
    cuts: set[float] = set()
    transitions: list[dict[str, Any]] = []
    for measurement in measurements:
        if measurement.get("type") != "shots":
            continue
        value = measurement.get("value")
        if not isinstance(value, Mapping):
            continue
        nested_cuts = value.get("cuts")
        if isinstance(nested_cuts, list):
            for cut in nested_cuts:
                if isinstance(cut, Mapping):
                    start = _round(cut.get("start"))
                    if start is not None:
                        cuts.add(start)
        kind = str(value.get("kind") or "").lower()
        if kind == "cut" or (not kind and "cut_id" in value):
            start = _round(value.get("start", measurement.get("start")))
            if start is not None:
                cuts.add(start)
        elif kind:
            transitions.append(
                {
                    "kind": kind,
                    "start": _round(value.get("start", measurement.get("start"))),
                    "end": _round(value.get("end", measurement.get("end"))),
                }
            )
    return sorted(cuts), transitions


def _extract_impact_events(
    measurements: Sequence[Mapping[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Extract the highest-scoring deterministic impact events from an index.

    Args:
        measurements: Index measurements of type ``event``.
        limit: Maximum number of events to return.

    Returns:
        Event dictionaries with ``t``, ``kind`` and ``score`` sorted by score then time.
    """
    events: list[dict[str, Any]] = []
    for measurement in measurements:
        if measurement.get("type") != "event":
            continue
        value = measurement.get("value")
        if not isinstance(value, Mapping):
            continue
        timestamp = _round(measurement.get("start"))
        kind = str(value.get("kind") or "")
        score = _round(value.get("score"), 3)
        if timestamp is None or not kind:
            continue
        events.append({"t": timestamp, "kind": kind, "score": score or 0.0})
    events.sort(key=lambda item: (-float(item.get("score") or 0.0), float(item.get("t") or 0.0)))
    return events[:limit]


def _extract_key_moments(
    measurements: Sequence[Mapping[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Extract deterministic key moments from an index.

    Args:
        measurements: Index measurements of type ``moment``.
        limit: Maximum number of key moments to return.

    Returns:
        Key-moment dictionaries sorted by payoff time.
    """
    raw = [
        measurement
        for measurement in measurements
        if measurement.get("type") == "moment"
    ]
    moments = normalize_key_moments(raw)
    moments.sort(key=lambda item: float(item["payoff"]))
    return moments[:limit]


def _extract_arcs(
    measurements: Sequence[Mapping[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Extract deterministic protected arcs from an index.

    Args:
        measurements: Index measurements of type ``arc``.
        limit: Maximum number of arcs to return.

    Returns:
        Arc dictionaries sorted by descending score then setup start.
    """
    raw = [
        measurement
        for measurement in measurements
        if measurement.get("type") == "arc"
    ]
    arcs = normalize_arcs(raw)
    arcs.sort(
        key=lambda item: (-float(item.get("score") or 0.0), float(item["setup_start"]))
    )
    return arcs[:limit]


def _shot_ranges_from_scenes(
    scenes: Sequence[Mapping[str, Any]],
    cuts: Sequence[float],
    duration: float,
) -> list[dict[str, Any]]:
    """Build shot ranges from scenes, falling back to deterministic cut boundaries.

    Args:
        scenes: Index scenes.
        cuts: Hard-cut timestamps.
        duration: Video duration in seconds.

    Returns:
        A list of shot-range dictionaries with real source timestamps.
    """
    ranges: list[dict[str, Any]] = []
    for scene in scenes:
        start = _round(scene.get("start"))
        end = _round(scene.get("end"))
        if start is None or end is None:
            continue
        ranges.append(
            {
                "scene_id": str(scene.get("scene_id") or ""),
                "start": start,
                "end": end,
                "summary": str(scene.get("summary") or ""),
            }
        )
    if ranges or duration <= 0.0:
        return ranges
    boundaries = [0.0, *[cut for cut in cuts if 0.0 < cut < duration], duration]
    for index in range(len(boundaries) - 1):
        ranges.append(
            {
                "scene_id": f"range_{index + 1:03d}",
                "start": _round(boundaries[index]),
                "end": _round(boundaries[index + 1]),
                "summary": "",
            }
        )
    return ranges


def condense_index(
    index: Mapping[str, Any],
    understanding: str | None = None,
    *,
    max_cuts: int = MAX_CUTS,
    max_motion_windows: int = MAX_MOTION_WINDOWS,
    max_shot_ranges: int = MAX_SHOT_RANGES,
    understanding_chars: int = UNDERSTANDING_EXCERPT_CHARS,
) -> dict[str, Any]:
    """Condense a VEI index into prompt-sized, deterministic evidence.

    Args:
        index: Parsed VEI index document.
        understanding: Optional understanding markdown excerpt source.
        max_cuts: Maximum hard-cut timestamps to include.
        max_motion_windows: Maximum highest-motion windows to include.
        max_shot_ranges: Maximum shot ranges to include.
        understanding_chars: Maximum understanding characters to include.

    Returns:
        A compact evidence dictionary containing only values from the index.

    Raises:
        EditPlanError: If the index has no videos.
    """
    videos = index.get("videos")
    if not isinstance(videos, list) or not videos:
        raise EditPlanError("VEI index contains no videos")
    video = videos[0]
    measurements = [m for m in video.get("measurements") or [] if isinstance(m, Mapping)]
    metadata = _first_measurement_value(measurements, "metadata")
    duration_seconds = float(video.get("duration_seconds") or metadata.get("duration_seconds") or 0.0)
    width = int(metadata.get("width") or 0)
    height = int(metadata.get("height") or 0)
    fps = _round(metadata.get("fps"), 3)

    cuts, transitions = _extract_cuts(measurements)
    motion_windows: list[dict[str, Any]] = []
    for measurement in measurements:
        if measurement.get("type") != "motion":
            continue
        value = measurement.get("value")
        if not isinstance(value, Mapping):
            continue
        motion_windows.append(
            {
                "start": _round(measurement.get("start")),
                "end": _round(measurement.get("end")),
                "motion_energy": _round(value.get("motion_energy"), 3),
                "camera_movement": [str(item) for item in value.get("camera_movement") or []],
            }
        )
    motion_windows.sort(
        key=lambda item: float(item.get("motion_energy") or 0.0),
        reverse=True,
    )
    shot_ranges = _shot_ranges_from_scenes(
        [scene for scene in video.get("scenes") or [] if isinstance(scene, Mapping)],
        cuts,
        duration_seconds,
    )
    impact_events = _extract_impact_events(measurements, MAX_IMPACT_EVENTS)
    key_moments = _extract_key_moments(measurements, MAX_KEY_MOMENTS)
    arcs = _extract_arcs(measurements, MAX_ARCS)
    condensed: dict[str, Any] = {
        "video_id": str(video.get("video_id") or ""),
        "duration_seconds": _round(duration_seconds),
        "size": {
            "width": width,
            "height": height,
            "resolution": f"{width}x{height}" if width and height else "",
            "aspect_ratio": _aspect_ratio(width, height),
        },
        "fps": fps,
        "hard_cuts": cuts[:max_cuts],
        "transitions": transitions[:max_cuts],
        "top_motion_windows": motion_windows[:max_motion_windows],
        "key_moments": key_moments,
        "arcs": arcs,
        "impact_events": impact_events,
        "shot_ranges": shot_ranges[:max_shot_ranges],
        "counts": {
            "hard_cuts": len(cuts),
            "transitions": len(transitions),
            "motion_windows": len(motion_windows),
            "key_moments": len(key_moments),
            "arcs": len(arcs),
            "impact_events": len(impact_events),
            "shot_ranges": len(shot_ranges),
        },
    }
    if understanding:
        condensed["understanding_excerpt"] = understanding[:understanding_chars]
    return condensed


def _coerce_beat_values(payload: Any) -> list[float]:
    """Normalize common beats-file shapes into sorted absolute timestamps.

    Args:
        payload: A list of numbers, list of objects, or mapping with beat arrays.

    Returns:
        Sorted unique beat timestamps in seconds.
    """
    raw_items: Any = payload
    if isinstance(payload, Mapping):
        for key in (
            "beat_times",
            "beats_in_window_abs",
            "beats_absolute",
            "beats",
            "times",
            "onsets",
            "beats_relative",
            "beats_relative_dense",
        ):
            if key in payload:
                raw_items = payload[key]
                break
    if not isinstance(raw_items, list):
        return []
    values: set[float] = set()
    for item in raw_items:
        candidate: Any = item
        if isinstance(item, Mapping):
            candidate = item.get("time", item.get("start", item.get("timestamp")))
        if isinstance(candidate, bool) or not isinstance(candidate, (int, float)):
            continue
        value = float(candidate)
        if value >= 0.0 and math.isfinite(value):
            values.add(round(value, 6))
    return sorted(values)


def load_beats(path: str | Path) -> list[float]:
    """Load beat timestamps from a JSON sidecar.

    Args:
        path: Beats JSON path.

    Returns:
        Sorted absolute beat timestamps in seconds.

    Raises:
        EditPlanError: If the file cannot be read or contains no usable beats.
    """
    beats = _coerce_beat_values(_load_json(path))
    if not beats:
        raise EditPlanError(f"beats file contains no usable timestamps: {path}")
    return beats


def _infer_tempo(beats: Sequence[float]) -> float:
    """Infer a tempo from beat intervals for sidecar inputs.

    Args:
        beats: Sorted absolute beat timestamps.

    Returns:
        Estimated beats per minute, or ``0.0`` when fewer than two beats exist.
    """
    if len(beats) < 2:
        return 0.0
    intervals = np.diff(np.asarray(beats, dtype=np.float64))
    intervals = intervals[intervals > 0.0]
    if intervals.size == 0:
        return 0.0
    return round(60.0 / float(np.median(intervals)), 3)


def _beat_alignment_score(
    onset_times: Sequence[float],
    beat_times: Sequence[float],
    tolerance: float = MUSIC_BEAT_ALIGNMENT_TOLERANCE_SECONDS,
) -> float:
    """Score how well a beat grid aligns with detected onsets.

    The score is the F1 of two match rates: beats that have a nearby onset and onsets
    that have a nearby beat. This rewards dense grids that explain more of the music's
    transient structure without ignoring precision.

    Args:
        onset_times: Detected onset timestamps in seconds.
        beat_times: Candidate beat timestamps in seconds.
        tolerance: Maximum distance in seconds for a beat/onset match.

    Returns:
        An F1 alignment score in the ``0..1`` range.
    """
    onsets = np.asarray(onset_times, dtype=np.float64)
    beats = np.asarray(beat_times, dtype=np.float64)
    if onsets.size == 0 or beats.size == 0:
        return 0.0
    distances = np.abs(onsets[:, None] - beats[None, :])
    beat_hit_rate = float(np.mean(np.min(distances, axis=0) <= tolerance))
    onset_hit_rate = float(np.mean(np.min(distances, axis=1) <= tolerance))
    total = beat_hit_rate + onset_hit_rate
    if total <= 0.0:
        return 0.0
    return 2.0 * beat_hit_rate * onset_hit_rate / total


def _tempo_candidates(
    samples: np.ndarray,
    sample_rate: float,
    onset_times: Sequence[float],
) -> list[dict[str, Any]]:
    """Estimate tempo grids with the default and ``start_bpm=140`` priors.

    Args:
        samples: Mono audio samples.
        sample_rate: Sample rate in Hz.
        onset_times: Detected onset timestamps used for grid alignment scoring.

    Returns:
        Candidate dictionaries with ``tempo_bpm``, ``beats``, ``alignment_score`` and
        ``start_bpm``.
    """
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[float, int]] = set()
    for start_bpm in (None, MUSIC_ANALYSIS_START_BPM):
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
            tempo = round(float(tempo_array[0]), 3) if tempo_array.size else 0.0
        except (ValueError, FloatingPointError):
            continue
        if tempo <= 0.0 or beat_values.size == 0:
            continue
        key = (tempo, int(beat_values.size))
        if key in seen:
            continue
        seen.add(key)
        beat_list = [round(float(value), 6) for value in beat_values]
        candidates.append(
            {
                "tempo_bpm": tempo,
                "beats": beat_list,
                "alignment_score": round(
                    _beat_alignment_score(onset_times, beat_list),
                    6,
                ),
                "start_bpm": start_bpm,
            }
        )
    return candidates


def _is_half_double_pair(first: float, second: float) -> bool:
    """Return whether two tempi are approximately a factor-of-two apart.

    Args:
        first: First tempo in BPM.
        second: Second tempo in BPM.

    Returns:
        ``True`` when the ratio is inside the half/double tolerance band.
    """
    if first <= 0.0 or second <= 0.0:
        return False
    ratio = max(first, second) / min(first, second)
    return MUSIC_HALF_DOUBLE_MIN_RATIO <= ratio <= MUSIC_HALF_DOUBLE_MAX_RATIO


def _select_tempo_candidate(
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Choose the best tempo grid, resolving half/double ambiguity by alignment.

    Args:
        candidates: Tempo candidates from audio analysis and/or a beats sidecar.

    Returns:
        The selected candidate and an alternate candidate when one exists.

    Raises:
        EditPlanError: If no usable candidate remains.
    """
    if not candidates:
        raise EditPlanError("music analysis produced no usable tempo grid")
    materialized = [dict(candidate) for candidate in candidates]
    selected = materialized[0]
    alternate: dict[str, Any] | None = materialized[1] if len(materialized) > 1 else None
    ambiguous = any(
        _is_half_double_pair(
            float(materialized[first]["tempo_bpm"]),
            float(materialized[second]["tempo_bpm"]),
        )
        for first in range(len(materialized))
        for second in range(first + 1, len(materialized))
    )
    if ambiguous:
        selected = max(
            materialized,
            key=lambda candidate: (
                float(candidate.get("alignment_score") or 0.0),
                float(candidate.get("tempo_bpm") or 0.0),
            ),
        )
    else:
        default_candidate = next(
            (candidate for candidate in materialized if candidate.get("start_bpm") is None),
            None,
        )
        sidecar_candidate = next(
            (candidate for candidate in materialized if candidate.get("source") == "sidecar"),
            None,
        )
        selected = default_candidate or sidecar_candidate or materialized[0]
    alternate = next(
        (candidate for candidate in materialized if candidate is not selected),
        None,
    )
    return selected, alternate


def _subdivision_beats(
    relative_beats: Sequence[float],
    duration: float,
) -> list[float]:
    """Build an eighth-note subdivision grid from quarter-note beats.

    Args:
        relative_beats: Window-relative quarter-note beat timestamps.
        duration: Window duration in seconds.

    Returns:
        Sorted window-relative subdivision timestamps including midpoints.
    """
    subdivisions = {round(float(beat), 6) for beat in relative_beats}
    ordered = sorted(subdivisions)
    for first, second in itertools.pairwise(ordered):
        midpoint = round((first + second) / 2.0, 6)
        if midpoint <= duration + 1e-6:
            subdivisions.add(midpoint)
    return sorted(
        beat for beat in subdivisions if -1e-6 <= beat <= float(duration) + 1e-6
    )


def select_music_window_details(
    beats: Sequence[float],
    energy_times: Sequence[float],
    energy_values: Sequence[float],
    total_duration: float,
    target_duration: float,
    min_start_seconds: float = MUSIC_MIN_START_SECONDS,
    onset_times: Sequence[float] | None = None,
    onset_values: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Select a beat-aligned drop/phrase window using rise and onset novelty.

    The selection deliberately does not use maximum mean RMS alone. It scores each
    candidate start by RMS rise into the window, onset novelty, transient strength at
    the window entrance, and a small steady-energy term. Candidates after
    ``min_start_seconds`` are preferred so the edit usually starts after the intro.

    Args:
        beats: Absolute beat timestamps in seconds.
        energy_times: Music RMS sample timestamps in seconds.
        energy_values: RMS values aligned with ``energy_times``.
        total_duration: Music duration in seconds.
        target_duration: Requested edit duration in seconds.
        min_start_seconds: Preferred lower bound for the window start.
        onset_times: Optional onset timestamps; defaults to RMS-positive changes.
        onset_values: Optional onset strengths aligned with ``onset_times``.

    Returns:
        A window dictionary with ``start``, ``end``, ``reason``, ``drop_score`` and the
        component metrics used for the decision.
    """
    if total_duration <= 0.0 or target_duration <= 0.0:
        return {
            "start": 0.0,
            "end": 0.0,
            "duration_seconds": 0.0,
            "reason": "no_duration",
            "drop_score": 0.0,
        }
    window_duration = min(float(target_duration), float(total_duration))
    latest_start = max(0.0, float(total_duration) - window_duration)
    tolerance = 1e-6
    candidates = sorted(
        {
            float(beat)
            for beat in beats
            if float(beat) >= -tolerance and float(beat) <= latest_start + tolerance
        }
    )
    if not candidates:
        candidates = [0.0]
    threshold = min(float(min_start_seconds), latest_start)
    preferred = [candidate for candidate in candidates if candidate >= threshold - tolerance]
    evaluated = preferred or candidates
    times = np.asarray(energy_times, dtype=np.float64)
    values = np.asarray(energy_values, dtype=np.float64)
    have_energy = times.size > 0 and values.size == times.size

    if have_energy:
        rms_scale = max(float(np.max(values)), 1e-9)
    else:
        rms_scale = 1.0
    if onset_times is not None and onset_values is not None:
        onset_time_array = np.asarray(onset_times, dtype=np.float64)
        onset_value_array = np.asarray(onset_values, dtype=np.float64)
    elif have_energy:
        onset_time_array = times
        onset_value_array = np.maximum(np.diff(values, prepend=values[0]), 0.0)
    else:
        onset_time_array = np.asarray([], dtype=np.float64)
        onset_value_array = np.asarray([], dtype=np.float64)
    onset_scale = (
        max(float(np.percentile(onset_value_array, 95)), 1e-9)
        if onset_value_array.size
        else 1.0
    )

    def _score(start: float) -> dict[str, float]:
        end = min(start + window_duration, float(total_duration))
        pre_start = max(0.0, start - max(1.0, window_duration * 0.5))
        metrics = {
            "rms_rise": 0.0,
            "onset_novelty": 0.0,
            "entrance_novelty": 0.0,
            "energy_level": 0.0,
            "window_rms": 0.0,
            "pre_rms": 0.0,
            "drop_score": 0.0,
        }
        if have_energy:
            window_mask = (times >= start - tolerance) & (times < end + tolerance)
            pre_mask = (times >= pre_start - tolerance) & (times < start - tolerance)
            if bool(np.any(window_mask)):
                window_rms = float(np.mean(values[window_mask]))
                pre_rms = float(np.mean(values[pre_mask])) if bool(np.any(pre_mask)) else 0.0
                metrics["window_rms"] = window_rms
                metrics["pre_rms"] = pre_rms
                metrics["rms_rise"] = (window_rms - pre_rms) / (abs(pre_rms) + 1e-9)
                metrics["energy_level"] = window_rms / rms_scale
        if onset_value_array.size:
            window_onset_mask = (onset_time_array >= start - tolerance) & (
                onset_time_array < end + tolerance
            )
            pre_onset_mask = (onset_time_array >= pre_start - tolerance) & (
                onset_time_array < start - tolerance
            )
            if bool(np.any(window_onset_mask)):
                window_onset = float(np.mean(onset_value_array[window_onset_mask]))
                pre_onset = (
                    float(np.mean(onset_value_array[pre_onset_mask]))
                    if bool(np.any(pre_onset_mask))
                    else 0.0
                )
                metrics["onset_novelty"] = (window_onset - pre_onset) / (abs(pre_onset) + 1e-9)
            entrance_end = min(end, start + max(0.5, window_duration * 0.25))
            entrance_mask = (onset_time_array >= start - tolerance) & (
                onset_time_array < entrance_end + tolerance
            )
            if bool(np.any(entrance_mask)):
                metrics["entrance_novelty"] = (
                    float(np.mean(onset_value_array[entrance_mask])) / onset_scale
                )
        rms_term = min(max(metrics["rms_rise"], -1.0), 3.0)
        onset_term = min(max(metrics["onset_novelty"], -1.0), 3.0)
        metrics["drop_score"] = (
            0.45 * rms_term
            + 0.35 * onset_term
            + 0.15 * metrics["entrance_novelty"]
            + 0.05 * metrics["energy_level"]
        )
        return metrics

    best_start = evaluated[0]
    best_metrics = _score(best_start)
    for start in evaluated[1:]:
        metrics = _score(start)
        if metrics["drop_score"] > best_metrics["drop_score"] + 1e-12:
            best_start = start
            best_metrics = metrics

    contributions = {
        "rms_rise": max(best_metrics["rms_rise"], 0.0) * 0.45,
        "onset_novelty": max(best_metrics["onset_novelty"], 0.0) * 0.35,
        "entrance_novelty": best_metrics["entrance_novelty"] * 0.15,
        "energy_level": best_metrics["energy_level"] * 0.05,
    }
    reason_parts = [
        name
        for name, value in sorted(
            contributions.items(),
            key=lambda item: item[1],
            reverse=True,
        )
        if value > 1e-9
    ]
    reason = "+".join(reason_parts[:2]) or "no_novelty"
    end = min(best_start + window_duration, float(total_duration))
    return {
        "start": round(best_start, 6),
        "end": round(end, 6),
        "duration_seconds": round(end - best_start, 6),
        "reason": reason,
        "drop_score": round(best_metrics["drop_score"], 6),
        "rms_rise": round(best_metrics["rms_rise"], 6),
        "onset_novelty": round(best_metrics["onset_novelty"], 6),
        "entrance_novelty": round(best_metrics["entrance_novelty"], 6),
        "window_rms": round(best_metrics["window_rms"], 6),
        "pre_rms": round(best_metrics["pre_rms"], 6),
    }


def select_music_window(
    beats: Sequence[float],
    energy_times: Sequence[float],
    energy_values: Sequence[float],
    total_duration: float,
    target_duration: float,
    min_start_seconds: float = MUSIC_MIN_START_SECONDS,
    onset_times: Sequence[float] | None = None,
    onset_values: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Select a beat-aligned drop/phrase window.

    Args:
        beats: Absolute beat timestamps in seconds.
        energy_times: Music RMS sample timestamps in seconds.
        energy_values: RMS values aligned with ``energy_times``.
        total_duration: Music duration in seconds.
        target_duration: Requested edit duration in seconds.
        min_start_seconds: Preferred lower bound for the window start.
        onset_times: Optional onset timestamps used for novelty scoring.
        onset_values: Optional onset strengths aligned with ``onset_times``.

    Returns:
        The selected ``(start, end)`` window in seconds.
    """
    details = select_music_window_details(
        beats,
        energy_times,
        energy_values,
        total_duration,
        target_duration,
        min_start_seconds,
        onset_times,
        onset_values,
    )
    return float(details["start"]), float(details["end"])


def analyze_music(
    music_path: str | Path,
    target_duration: float,
    beats_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load music beats, resolve half/double tempo, and choose a drop/phrase window.

    Args:
        music_path: Music file path.
        target_duration: Requested edit duration in seconds.
        beats_path: Optional precomputed beats JSON; when audio is readable it is treated
            as one candidate grid and compared against audio-derived grids.

    Returns:
        Music analysis with absolute duration, selected and alternate tempo, quarter and
        eighth beat grids, and a ``window`` carrying ``reason`` and ``drop_score``.

    Raises:
        EditPlanError: If audio cannot be loaded or analyzed, or no usable beats exist.
    """
    samples = np.asarray([], dtype=np.float32)
    sr: int | float = 0
    audio_error: Exception | None = None
    try:
        y, sr = librosa.load(str(music_path), sr=22050, mono=True)
        samples = np.asarray(y, dtype=np.float32)
    except (OSError, RuntimeError, ValueError, IngestError) as exc:
        audio_error = exc
    total_duration = float(samples.size) / float(sr) if sr else 0.0

    onset_envelope = np.asarray([], dtype=np.float64)
    onset_frame_times = np.asarray([], dtype=np.float64)
    detected_onset_times: list[float] = []
    rms = np.asarray([], dtype=np.float64)
    energy_times = np.asarray([], dtype=np.float64)
    if samples.size > 0 and sr:
        hop_length = 512
        onset_envelope = np.asarray(
            librosa.onset.onset_strength(y=samples, sr=float(sr), hop_length=hop_length),
            dtype=np.float64,
        )
        onset_frame_times = np.asarray(
            librosa.frames_to_time(
                np.arange(onset_envelope.shape[0]),
                sr=float(sr),
                hop_length=hop_length,
                n_fft=2048,
            ),
            dtype=np.float64,
        )
        detected_frames = librosa.onset.onset_detect(
            onset_envelope=onset_envelope,
            sr=float(sr),
            hop_length=hop_length,
            units="frames",
            backtrack=False,
        )
        detected_onset_times = [
            round(float(value), 6)
            for value in librosa.frames_to_time(
                np.asarray(detected_frames).reshape(-1),
                sr=float(sr),
                hop_length=hop_length,
            )
        ]
        rms = np.asarray(
            librosa.feature.rms(y=samples, frame_length=2048, hop_length=hop_length)[0],
            dtype=np.float64,
        )
        energy_times = np.asarray(
            librosa.frames_to_time(
                np.arange(rms.shape[0]),
                sr=float(sr),
                hop_length=hop_length,
                n_fft=2048,
            ),
            dtype=np.float64,
        )

    candidates: list[dict[str, Any]] = []
    if beats_path is not None:
        sidecar_beats = load_beats(beats_path)
        candidates.append(
            {
                "tempo_bpm": _infer_tempo(sidecar_beats),
                "beats": list(sidecar_beats),
                "alignment_score": round(
                    _beat_alignment_score(detected_onset_times, sidecar_beats),
                    6,
                ),
                "start_bpm": None,
                "source": "sidecar",
            }
        )
    if samples.size > 0 and sr:
        candidates.extend(_tempo_candidates(samples, float(sr), detected_onset_times))
    if not candidates:
        if audio_error is not None:
            raise EditPlanError(f"failed to load music {music_path}: {audio_error}") from audio_error
        raise EditPlanError(f"failed to analyze music beats for {music_path}")

    selected, alternate = _select_tempo_candidate(candidates)
    beats = [round(float(beat), 6) for beat in selected["beats"]]
    tempo_bpm = round(float(selected["tempo_bpm"]), 3)
    alternate_tempo_bpm = (
        round(float(alternate["tempo_bpm"]), 3) if alternate is not None else None
    )
    source = str(selected.get("source") or "librosa")

    if samples.size > 0 and sr:
        onset_values = onset_envelope
        onset_times_for_window = onset_frame_times
    else:
        median_interval = 60.0 / tempo_bpm if tempo_bpm > 0.0 else 0.5
        total_duration = max(max(beats) + median_interval, float(target_duration))
        energy_times = np.asarray(beats, dtype=np.float64)
        rms = np.ones(energy_times.shape[0], dtype=np.float64)
        onset_times_for_window = np.asarray([], dtype=np.float64)
        onset_values = np.asarray([], dtype=np.float64)

    window = select_music_window_details(
        beats,
        energy_times.tolist(),
        rms.tolist(),
        total_duration,
        target_duration,
        MUSIC_MIN_START_SECONDS,
        onset_times_for_window.tolist(),
        onset_values.tolist(),
    )
    start = float(window["start"])
    end = float(window["end"])
    relative_beats = sorted(
        round(float(beat) - start, 6)
        for beat in beats
        if start - 1e-6 <= float(beat) <= end + 1e-6
    )
    relative_beats = [max(0.0, relative) for relative in relative_beats]
    song = analyze_song_from_samples(
        np.asarray(samples, dtype=np.float32),
        float(sr) if sr else 0.0,
        music_path,
        total_duration,
    )
    return {
        "music": str(Path(music_path).resolve()),
        "source": source,
        "song": song,
        "duration_seconds": round(total_duration, 6),
        "tempo_bpm": tempo_bpm,
        "alternate_tempo_bpm": alternate_tempo_bpm,
        "tempo_candidates": [
            {
                "tempo_bpm": round(float(candidate["tempo_bpm"]), 3),
                "alignment_score": round(float(candidate.get("alignment_score") or 0.0), 6),
                "n_beats": len(candidate.get("beats") or []),
                "source": str(candidate.get("source") or "librosa"),
            }
            for candidate in candidates
        ],
        "window": window,
        "beats": relative_beats,
        "subdivision_beats": _subdivision_beats(relative_beats, end - start),
        "beat_times": beats,
    }


def write_beats_sidecar(out_path: str | Path, music: Mapping[str, Any]) -> Path:
    """Write the beats analysis next to the plan output.

    Args:
        out_path: Destination plan path; the sidecar uses the same stem.
        music: Music analysis returned by :func:`analyze_music`.

    Returns:
        The written sidecar path.
    """
    plan_path = Path(out_path)
    sidecar = plan_path.with_name(f"{plan_path.stem}.beats.json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(dict(music), indent=2), encoding="utf-8")
    return sidecar


def _compact_schema(value: Any) -> Any:
    """Recursively remove non-structural schema metadata for compact prompts.

    Args:
        value: JSON schema node.

    Returns:
        The compacted schema node.
    """
    if isinstance(value, dict):
        kept: dict[str, Any] = {}
        for key, child in value.items():
            if key in {"description", "title", "examples", "example", "default", "$comment"}:
                continue
            kept[key] = _compact_schema(child)
        return kept
    if isinstance(value, list):
        return [_compact_schema(item) for item in value]
    return value


def schema_for_prompt(schema: Mapping[str, Any], max_chars: int = MAX_SCHEMA_CHARS) -> tuple[str, str]:
    """Serialize a VCE schema for the prompt, compacting it when it is large.

    Args:
        schema: Loaded VCE edit-plan JSON schema.
        max_chars: Maximum serialized characters before compacting.

    Returns:
        A tuple of the schema text and the mode (``full`` or ``compact``).
    """
    full = json.dumps(schema, indent=2, sort_keys=True)
    if len(full) <= max_chars:
        return full, "full"
    compact = json.dumps(_compact_schema(schema), separators=(",", ":"), sort_keys=True)
    return compact, "compact"


def build_planner_prompt(
    evidence: Mapping[str, Any],
    brief: str,
    music: Mapping[str, Any],
    schema_text: str,
    schema_mode: str,
    target_duration: float,
    vision_hints: str | None = None,
) -> str:
    """Build the strict VCE edit-plan prompt from grounded evidence.

    Args:
        evidence: Condensed VEI evidence.
        brief: Human style brief.
        music: Music analysis with a selected window and relative beats.
        schema_text: VCE edit-plan schema text.
        schema_mode: Whether the schema is ``full`` or ``compact``.
        target_duration: Requested edit duration in seconds.
        vision_hints: Optional keyframe contact-sheet hints.

    Returns:
        The text-only planner prompt.
    """
    size = dict(evidence.get("size") or {})
    aspect = size.get("aspect_ratio") or "unknown"
    window = dict(music.get("window") or {})
    arcs = list(evidence.get("arcs") or [])
    key_moments = list(evidence.get("key_moments") or [])
    impact_events = list(evidence.get("impact_events") or [])
    music_prompt = {
        "window": window,
        "tempo_bpm": music.get("tempo_bpm"),
        "alternate_tempo_bpm": music.get("alternate_tempo_bpm"),
        "relative_beats": list(music.get("beats") or []),
        "subdivision_beats": list(music.get("subdivision_beats") or []),
        "drop_reason": window.get("reason"),
        "drop_score": window.get("drop_score"),
    }
    lines = [
        "You are a senior video editor designing a short montage edit plan for the VCE renderer.",
        "Use only the deterministic evidence and music timing supplied below. Never invent shots,",
        "timestamps, facts or measurement values. Return ONLY one JSON object: no markdown fences,",
        "no prose, no commentary before or after it.",
        "",
        f"TARGET DURATION: {float(target_duration):.3f} seconds",
        f"SOURCE ASPECT RATIO: {aspect}",
        "",
        "STYLE BRIEF:",
        brief.strip(),
        "",
        "PROTECTED ARCS (deterministic scene/moment windows; setup_start through reaction_end;",
        "the payoff is the sync point and the whole arc must stay readable):",
        json.dumps(arcs, indent=2, sort_keys=True),
        "",
        "KEY MOMENTS (deterministic individual payoff peaks; arcs are merged from these):",
        json.dumps(key_moments, indent=2, sort_keys=True),
        "",
        "LEGACY IMPACT EVENTS (back-compat only; NOT the editor source of truth):",
        json.dumps(impact_events, indent=2, sort_keys=True),
        "",
        "CONDENSED VEI EVIDENCE (deterministic measurements):",
        json.dumps(dict(evidence), indent=2, sort_keys=True),
        "",
        "MUSIC WINDOW AND BEATS:",
        json.dumps(music_prompt, indent=2, sort_keys=True),
        "",
        f"VCE EDIT PLAN JSON SCHEMA ({schema_mode}):",
        schema_text,
        "",
        "HARD RULES:",
        f'1. Set "schema_version" to exactly "{PLAN_SCHEMA_VERSION}".',
        "2. Every source timestamp must be real and must come from the evidence above; stay within the",
        "   source duration and use the music window for the edit. Do not fabricate timestamps.",
        "3. Sync cuts and layer changes to the supplied relative beat timestamps whenever possible.",
        "4. Keep the original game/evidence audio under the music (duck music, do not replace source audio).",
        "5. Use the source aspect ratio from the evidence; do not assume letterboxing or crop unless the schema requires it.",
        "6. Return only JSON that validates against the supplied VCE schema.",
        '7. Define an "assets" array of {"id","path","kind"} entries for every source used by a layer.',
        '8. Every video/audio/image layer "asset_id" MUST be the exact id string from "assets" (for',
        '   example "clip01"). Never use a file path, filename, URI or extension as asset_id.',
        '9. "color_grade" effect params MUST include numeric "exposure", "contrast" and "saturation".',
        '10. "chromatic_aberration" effect params MUST include numeric "amount".',
        "11. ARC COMPLETENESS: include each selected arc from setup_start through reaction_end in a",
        "    single video layer. Never cut away mid-arc or start a cut at the payoff.",
        "12. PROTECTED WINDOWS: no cut or layer boundary may fall strictly inside a protected arc",
        "    on the timeline. Prefer arcs/key_moments over legacy impact_events for cut decisions.",
        "13. SPEED: never exceed 1.0x inside a protected arc; do not speed up through action.",
        "14. MUSIC SYNC: align the arc payoff to a beat/kick/downbeat by shifting the music",
        "    source_in or the clip placement. NEVER shorten or trim an arc source range to force a",
        "    beat. If no small shift works, keep the arc intact and drop beat-sync for that payoff.",
        "15. FLASH: only on a drop/payoff, at most 1-2 frames or a very short decay, and it must not",
        "    fully wash the payoff frame (cap opacity/duration).",
        "16. ZOOM PUNCH / SHAKE: use transform keyframes on payoffs (for example scale 1 -> 1.05 -> 1",
        "    with a small x/y shake), not on unrelated shots.",
        "17. MUSIC/AUDIO: set the music layer source_in from the music window (a small shift is",
        "    allowed for payoff sync). Every source-audio slice must match its video layer range.",
    ]
    if vision_hints:
        lines.extend(
            [
                "",
                "KEYFRAME CONTACT SHEET HINTS (advisory only; not a measurement):",
                vision_hints.strip(),
            ]
        )
    return "\n".join(lines)


def _vision_hints(sheet_path: str | Path) -> str:
    """Ask the vision model once for highlight hints from a contact sheet.

    Args:
        sheet_path: Keyframe contact-sheet image path.

    Returns:
        Concise advisory hints, or an empty string when the call fails.
    """
    prompt = (
        "This image is a keyframe contact sheet from a video. Identify the visually strongest "
        "highlight moments and any readable on-screen action. Return a short plain-text bullet list "
        "only; do not invent timestamps or facts that are not visible."
    )
    try:
        return _run_opencode_cli(
            OPENCODE_VISION_MODEL,
            prompt,
            Path(sheet_path),
            timeout_seconds=VISION_HINT_TIMEOUT_SECONDS,
        ).strip()
    except ProviderUnavailableError:
        return ""


def parse_plan_text(text: str) -> dict[str, Any]:
    """Parse a model completion into a JSON plan object.

    Args:
        text: Raw model completion, optionally wrapped in markdown fences.

    Returns:
        The parsed plan object.

    Raises:
        EditPlanParseError: If no JSON object can be extracted.
    """
    payload = extract_json_object(strip_code_fences(text))
    if payload is None:
        raise EditPlanParseError("model response did not contain a valid JSON object")
    return payload


def _is_video_field(key: str) -> bool:
    """Return whether a field name identifies a video asset."""
    return any(token in key for token in _VIDEO_FIELD_TOKENS) and "music" not in key


def _is_music_field(key: str) -> bool:
    """Return whether a field name identifies a music/audio asset."""
    return any(token in key for token in _MUSIC_FIELD_TOKENS)


def _is_path_field(key: str) -> bool:
    """Return whether a field name identifies a path-like asset value."""
    return any(token in key for token in _PATH_FIELD_TOKENS)


def _asset_path_tokens(value: str) -> set[str]:
    """Return strings that can identify an asset path in a plan.

    Args:
        value: Raw asset path or path-like identifier.

    Returns:
        A set containing the raw value, normalized form, basename and resolved path.
    """
    raw = value.strip()
    if not raw:
        return set()
    tokens = {raw, raw.replace("\\", "/"), Path(raw).name}
    try:
        tokens.add(str(Path(raw).expanduser().resolve()))
    except (OSError, RuntimeError):
        pass
    return {token for token in tokens if token}


def _asset_entry_path(asset: Mapping[str, Any]) -> str | None:
    """Return the path-like value of an ``assets[]`` entry.

    Args:
        asset: Asset mapping from a VCE plan.

    Returns:
        The asset path string, or ``None`` when no path field is present.
    """
    for key in ("path", "file", "uri", "url", "src", "source"):
        value = asset.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _layer_context(node: Mapping[str, Any], inherited: str | None) -> str | None:
    """Infer the media kind of a layer or asset mapping.

    Args:
        node: Layer or asset mapping.
        inherited: Media kind inherited from a parent mapping.

    Returns:
        ``video``, ``audio``, ``image`` or the inherited context.
    """
    raw = node.get("type", node.get("kind", node.get("role")))
    if not isinstance(raw, str):
        return inherited
    lowered = raw.lower()
    if "video" in lowered:
        return "video"
    if "music" in lowered or "audio" in lowered:
        return "audio"
    if "image" in lowered or "still" in lowered:
        return "image"
    return inherited


def _normalize_asset_ids(
    plan: dict[str, Any],
    video_path: str | Path,
    music_path: str | Path,
) -> dict[str, Any]:
    """Replace path-like layer ``asset_id`` values with ids declared in ``assets[]``.

    Args:
        plan: Plan whose asset paths are already absolute where possible.
        video_path: Local source video path.
        music_path: Local music path.

    Returns:
        A new plan whose video/audio/image layers reference asset ids, not paths.
    """
    assets = plan.get("assets")
    asset_ids: set[str] = set()
    path_to_id: dict[str, str] = {}
    ids_by_kind: dict[str, list[str]] = {"video": [], "audio": [], "image": []}
    if isinstance(assets, list):
        for asset in assets:
            if not isinstance(asset, Mapping):
                continue
            asset_id = asset.get("id")
            if not isinstance(asset_id, str) or not asset_id.strip():
                continue
            asset_id = asset_id.strip()
            asset_ids.add(asset_id)
            kind = str(asset.get("kind") or "").lower()
            if kind in ids_by_kind:
                ids_by_kind[kind].append(asset_id)
            path_value = _asset_entry_path(asset)
            if path_value is not None:
                for token in _asset_path_tokens(path_value):
                    path_to_id[token] = asset_id

    video_tokens = _asset_path_tokens(str(video_path))
    music_tokens = _asset_path_tokens(str(music_path))
    preferred = {
        "video": next((path_to_id[token] for token in video_tokens if token in path_to_id), None),
        "audio": next((path_to_id[token] for token in music_tokens if token in path_to_id), None),
    }

    def _resolve(value: str, kind: str | None) -> str:
        stripped = value.strip()
        if not stripped:
            return value
        if stripped in asset_ids:
            return stripped
        for token in _asset_path_tokens(stripped):
            if token in path_to_id:
                return path_to_id[token]
        candidate_kind = kind
        if candidate_kind is None:
            if _asset_path_tokens(stripped) & video_tokens:
                candidate_kind = "video"
            elif _asset_path_tokens(stripped) & music_tokens:
                candidate_kind = "audio"
        preferred_id = preferred.get(candidate_kind or "")
        if preferred_id:
            return preferred_id
        kind_ids = ids_by_kind.get(candidate_kind or "", [])
        if len(kind_ids) == 1:
            return kind_ids[0]
        return value

    def _walk_ids(node: Any, context: str | None = None) -> Any:
        if isinstance(node, dict):
            local_context = _layer_context(node, context)
            normalized: dict[str, Any] = {}
            for key, value in node.items():
                if str(key).lower() == "asset_id" and isinstance(value, str):
                    normalized[str(key)] = _resolve(value, local_context)
                else:
                    normalized[str(key)] = _walk_ids(value, local_context)
            return normalized
        if isinstance(node, list):
            return [_walk_ids(item, context) for item in node]
        return node

    return _walk_ids(plan)


def rewrite_asset_paths(
    plan: Mapping[str, Any],
    video_path: str | Path,
    music_path: str | Path,
) -> dict[str, Any]:
    """Rewrite media paths to absolute paths and normalize layer asset ids.

    Args:
        plan: Parsed VCE edit plan.
        video_path: Local source video path.
        music_path: Local music path.

    Returns:
        A new plan with matching asset paths made absolute and every video/audio/image
        layer ``asset_id`` mapped back to an id declared in ``assets[]`` when possible.
    """
    absolute_video = str(Path(video_path).resolve())
    absolute_music = str(Path(music_path).resolve())
    video_basename = Path(video_path).name
    music_basename = Path(music_path).name
    original_video = str(video_path)
    original_music = str(music_path)

    def _walk(node: Any, context: str | None = None) -> Any:
        if isinstance(node, dict):
            kind = node.get("type", node.get("kind", node.get("role")))
            local_context = context
            if isinstance(kind, str):
                lowered_kind = kind.lower()
                if "video" in lowered_kind:
                    local_context = "video"
                elif "music" in lowered_kind or "audio" in lowered_kind:
                    local_context = "music"
            rewritten: dict[str, Any] = {}
            for key, value in node.items():
                lowered_key = str(key).lower()
                if lowered_key in {"id", "asset_id"}:
                    rewritten[str(key)] = _walk(value, local_context)
                    continue
                child_context = local_context
                if _is_music_field(lowered_key):
                    child_context = "music"
                elif _is_video_field(lowered_key):
                    child_context = "video"
                if isinstance(value, str):
                    path_key = _is_path_field(lowered_key)
                    matches_video = value in {original_video, video_basename} or Path(value).name == video_basename
                    matches_music = value in {original_music, music_basename} or Path(value).name == music_basename
                    if _is_music_field(lowered_key) or (path_key and child_context == "music"):
                        rewritten[str(key)] = absolute_music
                        continue
                    if _is_video_field(lowered_key) or (path_key and child_context == "video"):
                        rewritten[str(key)] = absolute_video
                        continue
                    if matches_video:
                        rewritten[str(key)] = absolute_video
                        continue
                    if matches_music:
                        rewritten[str(key)] = absolute_music
                        continue
                rewritten[str(key)] = _walk(value, child_context)
            return rewritten
        if isinstance(node, list):
            return [_walk(item, context) for item in node]
        return node

    return _normalize_asset_ids(_walk(dict(plan)), video_path, music_path)


def _plan_layers(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the flat layer list from common VCE plan shapes.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        A list of layer mappings, or an empty list.
    """
    direct = plan.get("layers")
    if isinstance(direct, list):
        return [layer for layer in direct if isinstance(layer, Mapping)]
    for key in ("timeline", "video"):
        nested = plan.get(key)
        if isinstance(nested, Mapping):
            layers = nested.get("layers", nested.get("tracks"))
            if isinstance(layers, list):
                return [layer for layer in layers if isinstance(layer, Mapping)]
    tracks = plan.get("tracks")
    if isinstance(tracks, list):
        return [layer for layer in tracks if isinstance(layer, Mapping)]
    return []


def _event_records(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize condensed impact events into timestamped records.

    Args:
        evidence: Condensed VEI evidence.

    Returns:
        Event dictionaries with rounded ``t``, ``kind`` and ``score`` values.
    """
    records: list[dict[str, Any]] = []
    raw_events = evidence.get("impact_events")
    if not isinstance(raw_events, list):
        return records
    for event in raw_events:
        if not isinstance(event, Mapping):
            continue
        timestamp = _round(event.get("t", event.get("time", event.get("start"))))
        kind = str(event.get("kind") or "")
        if timestamp is None or not kind:
            continue
        records.append(
            {
                "t": timestamp,
                "kind": kind,
                "score": float(_round(event.get("score"), 3) or 0.0),
            }
        )
    return records


def _kill_event_records(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return only kill/impact events, excluding aftermath banners.

    Args:
        events: Normalized event records.

    Returns:
        Kill/impact event records sorted by descending score then time.
    """
    kill_kinds = {"gunshot_impact", "kill_feed", "generic_impact"}
    kills = [dict(event) for event in events if str(event.get("kind")) in kill_kinds]
    kills.sort(key=lambda event: (-float(event.get("score") or 0.0), float(event.get("t") or 0.0)))
    return kills


def _source_layer_range(layer: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return a layer's finite source range when it has one.

    Args:
        layer: VCE layer mapping.

    Returns:
        ``(source_in, source_out)`` or ``None`` when the layer has no usable range.
    """
    source_in = _round(layer.get("source_in"), 6)
    source_out = _round(layer.get("source_out"), 6)
    if source_in is None or source_out is None or source_out <= source_in:
        return None
    return source_in, source_out


def _layer_speed(layer: Mapping[str, Any]) -> float:
    """Return a layer's positive speed, defaulting to ``1.0``.

    Args:
        layer: VCE layer mapping.

    Returns:
        The layer speed.
    """
    speed = _round(layer.get("speed"), 6)
    return float(speed) if speed is not None and speed > 0.0 else 1.0


def _range_contains(source_range: tuple[float, float], timestamp: float) -> bool:
    """Return whether a source range contains a timestamp inclusively.

    Args:
        source_range: ``(source_in, source_out)`` in seconds.
        timestamp: Source timestamp in seconds.

    Returns:
        ``True`` when the timestamp is inside the range.
    """
    return source_range[0] - 1e-6 <= timestamp <= source_range[1] + 1e-6


def _plan_duration_seconds(plan: Mapping[str, Any]) -> float | None:
    """Return a plan's declared edit duration when present.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        The positive duration in seconds, or ``None`` when the plan does not declare one.
    """
    output = plan.get("output")
    candidates: list[Any] = []
    if isinstance(output, Mapping):
        candidates.append(output.get("duration_seconds"))
    candidates.extend((plan.get("duration_seconds"), plan.get("duration")))
    for candidate in candidates:
        duration = _round(candidate, 6)
        if duration is not None and duration > 0.0:
            return duration
    return None


def coverage_hack_layer_errors(
    layer: Mapping[str, Any],
    duration: float | None,
) -> list[str]:
    """Return errors for a video layer that is a verifier coverage hack.

    Coverage hacks are layers whose id/name marks them as arc-coverage padding or
    whose timeline range lies outside the edit duration. Such layers are never
    legitimate evidence and must not be used to satisfy coverage metrics.

    Args:
        layer: VCE video layer mapping.
        duration: Declared edit duration in seconds, or ``None`` when unknown.

    Returns:
        Human-readable error messages; empty when the layer is acceptable.
    """
    layer_id = str(layer.get("id") or "")
    name = str(layer.get("name") or "")
    errors: list[str] = []
    if COVERAGE_HACK_ID_PATTERN.match(layer_id):
        errors.append(
            f"video layer id {layer_id!r} matches the forbidden /^cov_/ "
            "coverage-hack pattern"
        )
    if COVERAGE_HACK_NAME_TOKEN in name.lower():
        errors.append(
            f"video layer {layer_id!r} name {name!r} mentions 'coverage hack'; "
            "coverage padding is not permitted"
        )
    if duration is None or duration <= 0.0:
        return errors
    timeline_in = _round(layer.get("in"), 6)
    timeline_out = _round(layer.get("out"), 6)
    if timeline_in is not None and timeline_in >= duration - TIMELINE_EPSILON_SECONDS:
        errors.append(
            f"video layer {layer_id!r} starts at timeline {timeline_in:.3f}s, "
            f"at/after the {duration:.3f}s plan duration; it lies outside the edit"
        )
    elif timeline_out is not None and timeline_out <= TIMELINE_EPSILON_SECONDS:
        start_label = f"{timeline_in:.3f}s" if timeline_in is not None else "unknown"
        errors.append(
            f"video layer {layer_id!r} range [{start_label}, {timeline_out:.3f}s] "
            f"lies entirely outside the [0, {duration:.3f}]s edit duration"
        )
    return errors


def validate_plan_structure(
    plan: Mapping[str, Any],
    evidence: Mapping[str, Any],
    music: Mapping[str, Any] | None = None,
    *,
    max_speed_on_impact: float = MAX_SPEED_ON_IMPACT,
    min_impacts: int | None = None,
    duration: float | None = None,
) -> list[str]:
    """Validate generic editing-grammar constraints that JSON schema cannot express.

    The helper protects deterministic arcs and key moments: selected arcs must stay
    complete from setup through reaction, cuts may not fall strictly inside a
    protected arc on the timeline, and speed may not exceed ``1.0`` inside an arc.
    Legacy ``impact_events`` are never required as the editor source of truth.

    Args:
        plan: Parsed VCE edit plan.
        evidence: Condensed VEI evidence containing ``arcs`` and/or ``key_moments``.
        music: Optional music analysis (currently used to tolerate an empty window).
        max_speed_on_impact: Legacy fallback speed cap for impact-overlap layers when
            no arcs/key moments are available.
        min_impacts: Deprecated and ignored; kept for call-site compatibility.
        duration: Optional edit duration override used when the plan does not declare
            ``output.duration_seconds``.

    Returns:
        A list of human-readable structural validation errors; empty when valid.
    """
    del music, min_impacts
    events = _event_records(evidence)
    arcs = normalize_arcs(evidence.get("arcs") or evidence.get("key_moments") or [])
    plan_duration = _plan_duration_seconds(plan)
    if plan_duration is None:
        plan_duration = _round(duration, 6)
    errors: list[str] = []
    for layer in _plan_layers(plan):
        if str(layer.get("type") or "").lower() != "video":
            continue
        errors.extend(coverage_hack_layer_errors(layer, plan_duration))
    source_layers = [
        layer
        for layer in _plan_layers(plan)
        if str(layer.get("type") or "").lower() == "video"
        and _source_layer_range(layer) is not None
    ]
    if source_layers:
        opening_layer = min(
            source_layers,
            key=lambda layer: (float(layer.get("in") or 0.0), source_layers.index(layer)),
        )
        opening_speed = _layer_speed(opening_layer)
        if opening_speed > 1.0 + 1e-9:
            errors.append(
                f"opening clip {opening_layer.get('id')!r} uses speed {opening_speed:.3f} > 1.0; "
                "the first/establishing clip must be <=1.0x (prefer 0.85-1.0 slow-mo into "
                "the first payoff)"
            )

    if arcs and source_layers:
        report = check_arcs(plan, arcs)
        for detail in report["arcs"]:
            window_label = (
                f"arc {detail['index']} [{detail['setup_start']:.3f}, "
                f"{detail['reaction_end']:.3f}]s"
            )
            if not detail["complete"]:
                errors.append(
                    f"{window_label} is not fully covered; include setup_start through "
                    "reaction_end in a single video layer instead of cutting mid-arc"
                )
            if detail["cuts_inside"]:
                errors.append(
                    f"{window_label} has cut/layer boundaries inside the protected window at "
                    + ", ".join(f"{value:.3f}s" for value in detail["cuts_inside"])
                )
        for layer in source_layers:
            source_range = _source_layer_range(layer)
            if source_range is None:
                continue
            source_in, source_out = source_range
            overlapping = [
                arc
                for arc in arcs
                if source_in - 1e-6 <= float(arc["reaction_end"])
                and float(arc["setup_start"]) <= source_out + 1e-6
            ]
            if overlapping and _layer_speed(layer) > 1.0 + 1e-9:
                arc = overlapping[0]
                errors.append(
                    f"layer {layer.get('id')!r} uses speed {_layer_speed(layer):.3f} > 1.0 "
                    f"inside protected arc [{float(arc['setup_start']):.3f}, "
                    f"{float(arc['reaction_end']):.3f}]s; never speed up through the action"
                )
    elif source_layers:
        for layer in source_layers:
            source_range = _source_layer_range(layer)
            if source_range is None:
                continue
            source_in, source_out = source_range
            speed = _layer_speed(layer)
            overlapping = [
                event
                for event in events
                if source_in - 1e-6 <= float(event["t"]) <= source_out + 1e-6
            ]
            if overlapping and speed > max_speed_on_impact + 1e-9:
                event = min(overlapping, key=lambda item: abs(float(item["t"]) - source_in))
                errors.append(
                    f"layer {layer.get('id')!r} uses speed {speed:.3f} > "
                    f"{max_speed_on_impact:.3f} over {event['kind']} at {event['t']}s "
                    f"(source {source_in}-{source_out}s)"
                )
    return errors


def _run_vce_validation(vce_bin: str | Path, plan_path: str | Path) -> tuple[bool, str]:
    """Run ``vce render <plan_path> --validate-only`` on a plan file.

    Args:
        vce_bin: Path to the ``vce`` executable.
        plan_path: Plan JSON path.

    Returns:
        A tuple of success and combined stdout/stderr diagnostics.
    """
    command = [str(vce_bin), "render", str(plan_path), "--validate-only"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"failed to run vce validation: {exc}"
    output = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part)
    return completed.returncode == 0, output


def _run_vce_render(
    vce_bin: str | Path,
    plan_path: str | Path,
    output_path: str | Path,
) -> tuple[bool, str]:
    """Render a validated plan with ``vce render <plan> -o <output>``.

    Args:
        vce_bin: Path to the ``vce`` executable.
        plan_path: Plan JSON path.
        output_path: Destination MP4 path.

    Returns:
        A tuple of success and combined stdout/stderr diagnostics.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(vce_bin),
        "render",
        str(plan_path),
        "-o",
        str(target),
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=1800,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"failed to run vce render: {exc}"
    output = "\n".join(part for part in (completed.stdout.strip(), completed.stderr.strip()) if part)
    return completed.returncode == 0, output


def _write_plan(path: str | Path, plan: Mapping[str, Any]) -> Path:
    """Write a plan JSON file.

    Args:
        path: Destination plan path.
        plan: Plan object.

    Returns:
        The written path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(plan), indent=2), encoding="utf-8")
    return target


def _count_layers(plan: Mapping[str, Any]) -> int:
    """Count timeline layers in common VCE plan shapes.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        The number of layers, or ``0`` when none are present.
    """
    direct = plan.get("layers")
    if isinstance(direct, list):
        return len(direct)
    for key in ("timeline", "video"):
        nested = plan.get(key)
        if isinstance(nested, Mapping):
            layers = nested.get("layers", nested.get("tracks"))
            if isinstance(layers, list):
                return len(layers)
    tracks = plan.get("tracks")
    return len(tracks) if isinstance(tracks, list) else 0


def _collect_plan_errors(
    plan: Mapping[str, Any],
    target: Path,
    evidence: Mapping[str, Any],
    music: Mapping[str, Any],
    validate_vce: str | Path | None,
) -> tuple[list[str], str | None]:
    """Collect structural and VCE validation errors for a plan.

    Args:
        plan: Parsed VCE edit plan.
        target: Written plan path passed to ``vce``.
        evidence: Condensed VEI evidence.
        music: Music analysis.
        validate_vce: Optional ``vce`` executable path.

    Returns:
        A tuple of structural error messages and VCE diagnostics when validation failed.
    """
    structural_errors = validate_plan_structure(plan, evidence, music)
    vce_errors: str | None = None
    if validate_vce is not None:
        ok, output = _run_vce_validation(validate_vce, target)
        if not ok:
            vce_errors = output
    return structural_errors, vce_errors


def _validation_repair_prompt(
    base_prompt: str,
    plan: Mapping[str, Any],
    structural_errors: Sequence[str],
    vce_errors: str | None,
) -> str:
    """Build a prompt that repairs structural or schema validation failures.

    Args:
        base_prompt: Original planner prompt.
        plan: Invalid plan.
        structural_errors: Editing-grammar validation errors.
        vce_errors: VCE validation diagnostics.

    Returns:
        The repair prompt.
    """
    lines = [base_prompt, ""]
    if vce_errors:
        lines.extend(
            [
                "The previous plan failed VCE validation with these errors:",
                vce_errors,
                "",
            ]
        )
    if structural_errors:
        lines.extend(
            [
                "The previous plan failed structural editing-grammar validation with these errors:",
                *[f"- {error}" for error in structural_errors],
                "",
            ]
        )
    lines.extend(
        [
            "REPAIR REQUIREMENTS:",
            '- Every video/audio/image layer "asset_id" must exactly match an id in "assets[]",',
            "  never a file path, filename, URI or extension.",
            '- Every "color_grade" effect params object must include "exposure", "contrast" and',
            '  "saturation". Every "chromatic_aberration" params object must include "amount".',
            "- Keep speed <= 1.0 on every video layer whose source range overlaps a protected arc.",
            "- Keep every selected arc complete from setup_start through reaction_end; never cut mid-arc.",
            "",
            "Previous plan JSON:",
            json.dumps(dict(plan), indent=2),
            "",
            "Return ONLY a corrected JSON plan that fixes these validation errors.",
        ]
    )
    return "\n".join(lines)


def _verifier_repair_prompt(
    base_prompt: str,
    plan: Mapping[str, Any],
    report: Mapping[str, Any],
) -> str:
    """Build a repair prompt from a deterministic post-render verifier report.

    Args:
        base_prompt: Original planner prompt.
        plan: Rendered plan that failed verification.
        report: Verifier report JSON.

    Returns:
        The repair prompt.
    """
    return "\n".join(
        [
            base_prompt,
            "",
            "The rendered edit failed post-render verification. Verifier report JSON:",
            json.dumps(dict(report), indent=2, sort_keys=True),
            "",
            "REPAIR REQUIREMENTS:",
            "- Include every selected arc from setup_start through reaction_end; no cut may land inside a protected arc.",
            "- Align arc payoffs to beats by shifting music source_in or clip placement; never trim an arc to force a beat.",
            "- Keep speed <= 1.0 inside protected arcs; never speed up through the action.",
            "- Use flash only briefly on a payoff and never wash the payoff frame.",
            "- Keep the music layer source_in equal to the selected music window start.",
            "- Make game-audio slices match their video layer source_in/source_out ranges.",
            "",
            "Previous plan JSON:",
            json.dumps(dict(plan), indent=2),
            "",
            "Return ONLY a corrected JSON plan that improves the failing verifier metrics.",
        ]
    )


def generate_edit_plan(
    *,
    index_path: str | Path,
    video_path: str | Path,
    music_path: str | Path,
    brief_path: str | Path,
    schema_path: str | Path,
    out_path: str | Path,
    duration: float,
    beats_path: str | Path | None = None,
    understanding_path: str | Path | None = None,
    keyframes_sheet: str | Path | None = None,
    validate_vce: str | Path | None = None,
    verify_render: bool = False,
    render_out: str | Path | None = None,
    max_repair: int = 2,
    model: str | None = None,
    provider: TextProvider | None = None,
    use_agent: bool = True,
) -> dict[str, Any]:
    """Generate and persist a VCE edit plan from VEI evidence and music.

    Args:
        index_path: VEI index JSON path.
        video_path: Source video path.
        music_path: Music file path.
        brief_path: Style brief markdown/text path.
        schema_path: VCE edit-plan JSON schema path.
        out_path: Destination plan JSON path.
        duration: Requested edit duration in seconds.
        beats_path: Optional precomputed beats JSON path.
        understanding_path: Optional understanding markdown path.
        keyframes_sheet: Optional keyframe contact-sheet image path.
        validate_vce: Optional path to the ``vce`` executable for validation and rendering.
        verify_render: Render with ``validate_vce`` and run the post-render verifier.
        render_out: Optional rendered MP4 path; defaults to the plan stem plus ``.mp4``.
        max_repair: Maximum verifier-driven repair retries (capped at 2).
        model: Planner model identifier; defaults to ``opencode/deepseek-v4.1-flash-free``.
        provider: Optional text provider override (used by tests).
        use_agent: Use the tool-calling editor agent by default; ``False`` keeps the
            legacy one-shot plan generator as a fallback.

    Returns:
        A summary with ``out``, ``duration``, ``n_layers``, ``music_window``, ``model`` and,
        when verification runs, ``render`` and ``verification``.

    Raises:
        EditPlanError: If inputs cannot be read, the model output is unusable, or
            verification is requested without a VCE executable.
        EditPlanValidationError: If validation or post-render verification still fails after
            the configured repair passes.
    """
    if verify_render and validate_vce is None:
        raise EditPlanError("--verify-render requires --validate-vce")
    planner_model = model or DEFAULT_PLANNER_MODEL
    index = _load_json(index_path)
    schema = _load_json(schema_path)
    if not isinstance(index, Mapping):
        raise EditPlanError("VEI index must be a JSON object")
    if not isinstance(schema, Mapping):
        raise EditPlanError("VCE schema must be a JSON object")
    brief = _read_text(brief_path)
    understanding = _read_text(understanding_path) if understanding_path else None
    evidence = condense_index(index, understanding)
    music = analyze_music(music_path, float(duration), beats_path)
    write_beats_sidecar(out_path, music)
    schema_text, schema_mode = schema_for_prompt(schema)
    hints = _vision_hints(keyframes_sheet) if keyframes_sheet else None
    prompt = build_planner_prompt(
        evidence,
        brief,
        music,
        schema_text,
        schema_mode,
        float(duration),
        hints,
    )
    active_provider = provider or OpenCodeTextProvider(
        model=planner_model,
        timeout_seconds=PLAN_TIMEOUT_SECONDS,
    )
    if use_agent:
        from video_evidence_index.edit.agent import AgentEditPlanner

        agent_plan = AgentEditPlanner(
            evidence=evidence,
            music=music,
            video_path=str(video_path),
            music_path=str(music_path),
            duration=float(duration),
            provider=active_provider,
            schema_text=schema_text,
            schema_mode=schema_mode,
            brief=brief,
            vision_hints=hints,
        ).generate()
    else:
        agent_plan = parse_plan_text(active_provider.complete(prompt))
    plan = rewrite_asset_paths(agent_plan, video_path, music_path)
    target = _write_plan(out_path, plan)
    structural_errors, vce_errors = _collect_plan_errors(
        plan,
        target,
        evidence,
        music,
        validate_vce,
    )
    if structural_errors or vce_errors:
        repair_prompt = _validation_repair_prompt(
            prompt,
            plan,
            structural_errors,
            vce_errors,
        )
        repaired = parse_plan_text(active_provider.complete(repair_prompt))
        plan = rewrite_asset_paths(repaired, video_path, music_path)
        target = _write_plan(out_path, plan)
        structural_errors, vce_errors = _collect_plan_errors(
            plan,
            target,
            evidence,
            music,
            validate_vce,
        )
        if structural_errors or vce_errors:
            details = list(structural_errors)
            if vce_errors:
                details.append(f"VCE validation failed: {vce_errors}")
            raise EditPlanValidationError(
                "plan validation failed after one repair pass: " + "; ".join(details)
            )

    verification: dict[str, Any] | None = None
    render_path: Path | None = None
    if verify_render:
        from video_evidence_index.edit.verify import verify_render as _verify_render

        assert validate_vce is not None
        render_path = (
            Path(render_out) if render_out is not None else Path(out_path).with_suffix(".mp4")
        )
        rendered, render_output = _run_vce_render(validate_vce, target, render_path)
        if not rendered:
            raise EditPlanValidationError(f"vce render failed: {render_output}")
        verification = _verify_render(
            target,
            render_path,
            events=evidence.get("impact_events"),
            beats=music.get("beats"),
            arcs=evidence.get("arcs") or evidence.get("key_moments"),
        )
        repair_attempts = 0
        max_attempts = max(0, min(int(max_repair), 2))
        while not bool(verification.get("passed")) and repair_attempts < max_attempts:
            repair_attempts += 1
            verifier_prompt = _verifier_repair_prompt(prompt, plan, verification)
            repaired = parse_plan_text(active_provider.complete(verifier_prompt))
            plan = rewrite_asset_paths(repaired, video_path, music_path)
            target = _write_plan(out_path, plan)
            structural_errors, vce_errors = _collect_plan_errors(
                plan,
                target,
                evidence,
                music,
                validate_vce,
            )
            if structural_errors or vce_errors:
                details = list(structural_errors)
                if vce_errors:
                    details.append(f"VCE validation failed: {vce_errors}")
                raise EditPlanValidationError(
                    "verifier repair produced an invalid plan: " + "; ".join(details)
                )
            rendered, render_output = _run_vce_render(validate_vce, target, render_path)
            if not rendered:
                raise EditPlanValidationError(f"vce render failed after repair: {render_output}")
            verification = _verify_render(
                target,
                render_path,
                events=evidence.get("impact_events"),
                beats=music.get("beats"),
                arcs=evidence.get("arcs") or evidence.get("key_moments"),
            )
        if not bool(verification.get("passed")):
            raise EditPlanValidationError(
                "post-render verification failed after "
                f"{repair_attempts} repair pass(es); report: {verification.get('report')}"
            )

    summary: dict[str, Any] = {
        "out": str(target),
        "duration": float(duration),
        "n_layers": _count_layers(plan),
        "music_window": dict(music.get("window") or {}),
        "model": planner_model,
    }
    if verification is not None and render_path is not None:
        summary["render"] = str(render_path)
        summary["verification"] = verification
    return summary


__all__ = [
    "DEFAULT_PLANNER_MODEL",
    "MAX_CUTS",
    "MAX_IMPACT_EVENTS",
    "MAX_MOTION_WINDOWS",
    "MAX_SCHEMA_CHARS",
    "MAX_SHOT_RANGES",
    "MAX_SPEED_ON_IMPACT",
    "MUSIC_ANALYSIS_START_BPM",
    "MUSIC_MIN_START_SECONDS",
    "PLAN_SCHEMA_VERSION",
    "PLAN_TIMEOUT_SECONDS",
    "UNDERSTANDING_EXCERPT_CHARS",
    "VISION_HINT_TIMEOUT_SECONDS",
    "EditPlanError",
    "EditPlanParseError",
    "EditPlanValidationError",
    "analyze_music",
    "build_planner_prompt",
    "condense_index",
    "generate_edit_plan",
    "load_beats",
    "parse_plan_text",
    "rewrite_asset_paths",
    "schema_for_prompt",
    "select_music_window",
    "select_music_window_details",
    "validate_plan_structure",
    "write_beats_sidecar",
]
