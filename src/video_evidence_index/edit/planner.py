"""AI-assisted VCE edit plan generation grounded in a VEI index.

The planner condenses deterministic VEI measurements into prompt evidence, selects a
beat-aligned high-energy music window, asks a text model for a VCE edit plan, rewrites
media paths to absolute paths, and optionally validates the plan with the ``vce`` CLI.
No measurement values are invented: every value in the condensed evidence originates
from the supplied index.
"""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from video_evidence_index.errors import IngestError
from video_evidence_index.providers.base import ProviderUnavailableError, TextProvider
from video_evidence_index.providers.text import OpenCodeTextProvider
from video_evidence_index.providers.vision import (
    OPENCODE_VISION_MODEL,
    _run_opencode_cli,
)
from video_evidence_index.utils.jsonutil import extract_json_object, strip_code_fences

DEFAULT_PLANNER_MODEL = "opencode/deepseek-v4.1-flash-free"
PLAN_TIMEOUT_SECONDS = 600.0
VISION_HINT_TIMEOUT_SECONDS = 300.0
MUSIC_MIN_START_SECONDS = 15.0
UNDERSTANDING_EXCERPT_CHARS = 4000
MAX_CUTS = 80
MAX_MOTION_WINDOWS = 10
MAX_SHOT_RANGES = 60
MAX_IMPACT_EVENTS = 20
MAX_SCHEMA_CHARS = 12000
PLAN_SCHEMA_VERSION = "0.1.0"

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
        "impact_events": impact_events,
        "shot_ranges": shot_ranges[:max_shot_ranges],
        "counts": {
            "hard_cuts": len(cuts),
            "transitions": len(transitions),
            "motion_windows": len(motion_windows),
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
        for key in ("beats", "beat_times", "times", "onsets"):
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


def select_music_window(
    beats: Sequence[float],
    energy_times: Sequence[float],
    energy_values: Sequence[float],
    total_duration: float,
    target_duration: float,
    min_start_seconds: float = MUSIC_MIN_START_SECONDS,
) -> tuple[float, float]:
    """Select the highest-energy beat-aligned window, preferring after ``min_start_seconds``.

    Args:
        beats: Absolute beat timestamps in seconds.
        energy_times: Music energy sample timestamps in seconds.
        energy_values: Energy values aligned with ``energy_times``.
        total_duration: Music duration in seconds.
        target_duration: Requested edit duration in seconds.
        min_start_seconds: Preferred lower bound for the window start.

    Returns:
        The selected ``(start, end)`` window in seconds.
    """
    if total_duration <= 0.0 or target_duration <= 0.0:
        return 0.0, 0.0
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

    def _score(start: float) -> tuple[float, float]:
        end = min(start + window_duration, float(total_duration))
        if times.size == 0 or values.size != times.size:
            return 0.0, start
        mask = (times >= start - tolerance) & (times < end + tolerance)
        if not bool(np.any(mask)):
            return 0.0, start
        return float(np.mean(values[mask])), start

    best_score = -math.inf
    best_start = evaluated[0]
    for start in evaluated:
        score, _ = _score(start)
        if score > best_score + 1e-12:
            best_score = score
            best_start = start
    return round(best_start, 6), round(min(best_start + window_duration, float(total_duration)), 6)


def analyze_music(
    music_path: str | Path,
    target_duration: float,
    beats_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load music beats and choose a high-energy window for the edit.

    Args:
        music_path: Music file path.
        target_duration: Requested edit duration in seconds.
        beats_path: Optional precomputed beats JSON; otherwise beats are analyzed with librosa.

    Returns:
        Music analysis with absolute duration, ``window``, ``beats`` (window-relative) and
        ``beat_times`` (absolute).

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
    source = "sidecar"
    if beats_path is not None:
        beats = load_beats(beats_path)
        tempo_bpm = _infer_tempo(beats)
    else:
        if audio_error is not None:
            raise EditPlanError(f"failed to load music {music_path}: {audio_error}") from audio_error
        source = "librosa"
        try:
            tempo_value, beat_frames = librosa.beat.beat_track(y=samples, sr=float(sr))
            beat_times = librosa.frames_to_time(beat_frames, sr=float(sr))
            beats = [round(float(value), 6) for value in np.asarray(beat_times).reshape(-1)]
            tempo_array = np.asarray(tempo_value).reshape(-1)
            tempo_bpm = round(float(tempo_array[0]), 3) if tempo_array.size else 0.0
        except (ValueError, FloatingPointError) as exc:
            raise EditPlanError(f"failed to analyze music beats for {music_path}: {exc}") from exc

    if samples.size > 0 and sr:
        rms = np.asarray(
            librosa.feature.rms(y=samples, frame_length=2048, hop_length=512)[0],
            dtype=np.float64,
        )
        energy_times = np.asarray(
            librosa.frames_to_time(
                np.arange(rms.shape[0]),
                sr=float(sr),
                hop_length=512,
                n_fft=2048,
            ),
            dtype=np.float64,
        )
        energy_values = rms
    else:
        # Sidecar beats can still drive the window when the audio file is unavailable.
        median_interval = 60.0 / tempo_bpm if tempo_bpm > 0.0 else 0.5
        total_duration = max(max(beats) + median_interval, float(target_duration))
        energy_times = np.asarray(beats, dtype=np.float64)
        energy_values = np.ones(energy_times.shape[0], dtype=np.float64)

    start, end = select_music_window(
        beats,
        energy_times.tolist(),
        energy_values.tolist(),
        total_duration,
        target_duration,
    )
    relative_beats = sorted(
        round(float(beat) - start, 6)
        for beat in beats
        if start - 1e-6 <= float(beat) <= end + 1e-6
    )
    return {
        "music": str(Path(music_path).resolve()),
        "source": source,
        "duration_seconds": round(total_duration, 6),
        "tempo_bpm": tempo_bpm,
        "window": {
            "start": start,
            "end": end,
            "duration_seconds": round(end - start, 6),
        },
        "beats": [max(0.0, relative) for relative in relative_beats],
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
    music_prompt = {
        "window": window,
        "tempo_bpm": music.get("tempo_bpm"),
        "relative_beats": list(music.get("beats") or []),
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
    model: str | None = None,
    provider: TextProvider | None = None,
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
        validate_vce: Optional path to the ``vce`` executable for plan validation.
        model: Planner model identifier; defaults to ``opencode/deepseek-v4.1-flash-free``.
        provider: Optional text provider override (used by tests).

    Returns:
        A summary with ``out``, ``duration``, ``n_layers``, ``music_window`` and ``model``.

    Raises:
        EditPlanError: If inputs cannot be read, the model output is unusable, or validation
            still fails after one repair pass.
    """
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
    plan = rewrite_asset_paths(parse_plan_text(active_provider.complete(prompt)), video_path, music_path)
    target = _write_plan(out_path, plan)
    if validate_vce is not None:
        ok, errors = _run_vce_validation(validate_vce, target)
        if not ok:
            repair_prompt = "\n".join(
                [
                    prompt,
                    "",
                    "The previous plan failed VCE validation with these errors:",
                    errors,
                    "",
                    "REPAIR REQUIREMENTS:",
                    '- Every video/audio/image layer "asset_id" must exactly match an id in "assets[]",',
                    "  never a file path, filename, URI or extension.",
                    '- Every "color_grade" effect params object must include "exposure", "contrast" and',
                    '  "saturation". Every "chromatic_aberration" params object must include "amount".',
                    "",
                    "Previous plan JSON:",
                    json.dumps(plan, indent=2),
                    "",
                    "Return ONLY a corrected JSON plan that fixes these validation errors.",
                ]
            )
            repaired = parse_plan_text(active_provider.complete(repair_prompt))
            plan = rewrite_asset_paths(repaired, video_path, music_path)
            target = _write_plan(out_path, plan)
            repaired_ok, repaired_errors = _run_vce_validation(validate_vce, target)
            if not repaired_ok:
                raise EditPlanValidationError(
                    f"VCE validation failed after one repair pass: {repaired_errors}"
                )
    return {
        "out": str(target),
        "duration": float(duration),
        "n_layers": _count_layers(plan),
        "music_window": dict(music.get("window") or {}),
        "model": planner_model,
    }


__all__ = [
    "DEFAULT_PLANNER_MODEL",
    "MAX_CUTS",
    "MAX_IMPACT_EVENTS",
    "MAX_MOTION_WINDOWS",
    "MAX_SCHEMA_CHARS",
    "MAX_SHOT_RANGES",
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
    "write_beats_sidecar",
]
