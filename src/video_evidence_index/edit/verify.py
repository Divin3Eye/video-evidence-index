"""Deterministic post-render verification for beat-synced VCE montage plans.

The verifier compares a rendered MP4 against the plan that produced it and against the
music/event evidence supplied by the VEI planner. It does not use an AI model: every
metric is computed from the plan, the rendered audio track, and deterministic event or
beat timestamps. Reports are written next to the rendered MP4 so failures are auditable.
"""

from __future__ import annotations

import json
import math
import statistics
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from video_evidence_index.edit.moments import check_arcs

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_MUSIC_CORR_THRESHOLD = 0.5
DEFAULT_LOUDNESS_MEAN_DB = -18.0
DEFAULT_MAX_SPEED_ON_IMPACT = 1.3
DEFAULT_IMPACT_TOP_N = 3
DEFAULT_IMPACT_REQUIRED = 2
KILL_EVENT_KINDS = {"gunshot_impact", "kill_feed", "generic_impact"}
AUDIO_EXTENSIONS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav"}


class VerificationError(RuntimeError):
    """Raised when a verifier report cannot be produced."""


def _number(value: Any) -> float | None:
    """Return ``value`` as a finite float when possible.

    Args:
        value: Candidate numeric value.

    Returns:
        The finite float, or ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _load_json(path: str | Path) -> Any:
    """Load a JSON file.

    Args:
        path: JSON path.

    Returns:
        The parsed JSON value.

    Raises:
        VerificationError: If the file cannot be read or parsed.
    """
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"failed to load JSON from {path}: {exc}") from exc


def _plan_layers(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return plan layers from common VCE plan shapes.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Layer mappings.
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
    return [layer for layer in tracks if isinstance(layer, Mapping)] if isinstance(tracks, list) else []


def _asset_map(plan: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Build an asset-id to asset mapping.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Asset mappings keyed by declared id.
    """
    assets: dict[str, Mapping[str, Any]] = {}
    raw_assets = plan.get("assets")
    if isinstance(raw_assets, list):
        for asset in raw_assets:
            if isinstance(asset, Mapping):
                asset_id = asset.get("id")
                if isinstance(asset_id, str) and asset_id.strip():
                    assets[asset_id.strip()] = asset
    elif isinstance(raw_assets, Mapping):
        for key, asset in raw_assets.items():
            if isinstance(asset, Mapping):
                assets[str(key)] = asset
    return assets


def _asset_path(asset: Mapping[str, Any] | None) -> str | None:
    """Return the path-like value of an asset.

    Args:
        asset: Asset mapping.

    Returns:
        The path string, or ``None``.
    """
    if asset is None:
        return None
    for key in ("path", "file", "uri", "url", "src", "source"):
        value = asset.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _find_music_layer(
    plan: Mapping[str, Any],
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Find the plan's music bed audio layer and source path.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        A tuple of the best matching music layer and its asset path.
    """
    assets = _asset_map(plan)
    best: tuple[int, Mapping[str, Any] | None, str | None] = (0, None, None)
    for layer in _plan_layers(plan):
        if str(layer.get("type") or "").lower() != "audio":
            continue
        asset_id = str(layer.get("asset_id") or "")
        asset = assets.get(asset_id)
        path = _asset_path(asset)
        layer_label = " ".join(
            str(layer.get(key) or "") for key in ("id", "name", "role")
        ).lower()
        asset_label = " ".join(
            part
            for part in (asset_id.lower(), Path(path).name.lower() if path else "")
            if part
        )
        kind = str(asset.get("kind") if asset else "").lower()
        score = 0
        if "music" in layer_label or "soundtrack" in layer_label:
            score += 4
        if "music" in asset_label or "soundtrack" in asset_label:
            score += 3
        if kind == "audio":
            score += 2
        if path and Path(path).suffix.lower() in AUDIO_EXTENSIONS:
            score += 1
        if score > best[0]:
            best = (score, layer, path)
    return best[1], best[2]


def _source_range(layer: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return a finite positive source range for a layer.

    Args:
        layer: VCE layer mapping.

    Returns:
        ``(source_in, source_out)`` or ``None``.
    """
    source_in = _number(layer.get("source_in"))
    source_out = _number(layer.get("source_out"))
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
    speed = _number(layer.get("speed"))
    return speed if speed is not None and speed > 0.0 else 1.0


def _range_contains(source_range: tuple[float, float], timestamp: float) -> bool:
    """Return whether a source range contains a timestamp inclusively.

    Args:
        source_range: ``(source_in, source_out)`` in seconds.
        timestamp: Source timestamp in seconds.

    Returns:
        ``True`` when the timestamp is inside the range.
    """
    return source_range[0] - 1e-6 <= timestamp <= source_range[1] + 1e-6


def _normalize_events(events: Any) -> list[dict[str, Any]]:
    """Normalize evidence, verifier, or raw event inputs.

    Args:
        events: A sequence of event mappings or a mapping containing one.

    Returns:
        Event dictionaries with ``t``, ``kind`` and ``score`` values.
    """
    raw_items: Any = events
    if isinstance(events, Mapping):
        for key in ("impact_events", "events", "records"):
            if key in events:
                raw_items = events[key]
                break
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    records: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        timestamp = _number(item.get("t", item.get("time", item.get("start"))))
        kind = str(item.get("kind") or "")
        if timestamp is None or not kind:
            continue
        records.append(
            {
                "t": round(timestamp, 6),
                "kind": kind,
                "score": float(_number(item.get("score")) or 0.0),
            }
        )
    return records


def _kill_events(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return kill/impact events excluding aftermath banners.

    Args:
        events: Normalized event records.

    Returns:
        Kill events sorted by descending score then time.
    """
    kills = [dict(event) for event in events if str(event.get("kind")) in KILL_EVENT_KINDS]
    kills.sort(key=lambda event: (-float(event.get("score") or 0.0), float(event.get("t") or 0.0)))
    return kills


def _coerce_beat_values(payload: Any) -> list[float]:
    """Normalize common beats payload shapes into sorted timestamps.

    Args:
        payload: List of numbers/objects or mapping with beat arrays.

    Returns:
        Sorted unique beat timestamps.
    """
    raw_items: Any = payload
    if isinstance(payload, Mapping):
        for key in ("beats", "beat_times", "times", "onsets"):
            if key in payload:
                raw_items = payload[key]
                break
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, (str, bytes)):
        return []
    values: set[float] = set()
    for item in raw_items:
        candidate: Any = item
        if isinstance(item, Mapping):
            candidate = item.get("time", item.get("start", item.get("timestamp")))
        number = _number(candidate)
        if number is not None and number >= 0.0:
            values.add(round(number, 6))
    return sorted(values)


def _normalize_beats(beats: Any) -> list[float]:
    """Normalize a beats list, mapping, or JSON path.

    Args:
        beats: Beat sequence, mapping, or path.

    Returns:
        Sorted beat timestamps.
    """
    if beats is None:
        return []
    if isinstance(beats, (str, Path)):
        path = Path(beats)
        if not path.exists():
            return []
        return _coerce_beat_values(_load_json(path))
    return _coerce_beat_values(beats)


def _default_beats(plan_path: str | Path) -> list[float]:
    """Load the planner beats sidecar next to a plan when no beats are supplied.

    Args:
        plan_path: Plan JSON path.

    Returns:
        Sorted beat timestamps, or an empty list.
    """
    plan = Path(plan_path)
    for candidate in (
        plan.with_name(f"{plan.stem}.beats.json"),
        plan.with_suffix(".beats.json"),
    ):
        if candidate.exists():
            return _coerce_beat_values(_load_json(candidate))
    return []


def _extract_audio(
    path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    offset: float = 0.0,
    duration: float | None = None,
) -> np.ndarray:
    """Decode an audio stream to mono float samples with ffmpeg.

    Args:
        path: Media path.
        sample_rate: Output sample rate in Hz.
        offset: Start offset in seconds.
        duration: Optional duration in seconds.

    Returns:
        Mono float32 samples, or an empty array when decoding fails.
    """
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-ss",
        f"{max(0.0, float(offset)):.6f}",
    ]
    if duration is not None and duration > 0.0:
        command.extend(["-t", f"{float(duration):.6f}"])
    command.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ]
    )
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return np.asarray([], dtype=np.float32)
    if completed.returncode != 0 or not completed.stdout:
        return np.asarray([], dtype=np.float32)
    usable = len(completed.stdout) - (len(completed.stdout) % 4)
    if usable <= 0:
        return np.asarray([], dtype=np.float32)
    return np.frombuffer(completed.stdout[:usable], dtype="<f4").astype(np.float32)


def _pearson(first: np.ndarray, second: np.ndarray) -> float | None:
    """Return the Pearson correlation of two sample arrays.

    Args:
        first: First sample array.
        second: Second sample array.

    Returns:
        Correlation in ``-1..1``, or ``None`` when either signal is unusable.
    """
    length = min(first.size, second.size)
    if length < 2:
        return None
    left = np.asarray(first[:length], dtype=np.float64)
    right = np.asarray(second[:length], dtype=np.float64)
    left = left - float(np.mean(left))
    right = right - float(np.mean(right))
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= 1e-12 or right_norm <= 1e-12:
        return None
    value = float(np.dot(left, right) / (left_norm * right_norm))
    return max(-1.0, min(1.0, value))


def _mean_volume_db(path: str | Path) -> float | None:
    """Measure mean volume in dBFS with ffmpeg ``volumedetect``.

    Args:
        path: Media path.

    Returns:
        Mean volume in dBFS, or ``None`` when unavailable.
    """
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-i",
        str(path),
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    output = f"{completed.stdout}\n{completed.stderr}"
    for line in output.splitlines():
        marker = "mean_volume:"
        if marker in line:
            try:
                return float(line.split(marker, 1)[1].split("dB", 1)[0].strip())
            except (TypeError, ValueError):
                return None
    samples = _extract_audio(path)
    if samples.size == 0:
        return None
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    return 20.0 * math.log10(rms + 1e-12)


def _nearest_beat_error_ms(timestamp: float, beats: Sequence[float]) -> float | None:
    """Return the absolute distance from a timestamp to the nearest beat.

    Args:
        timestamp: Timeline timestamp in seconds.
        beats: Beat timestamps in seconds.

    Returns:
        Distance in milliseconds, or ``None`` when no beats are available.
    """
    if not beats:
        return None
    return min(abs(float(timestamp) - float(beat)) for beat in beats) * 1000.0


def _video_layers_with_source(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return video layers that have usable finite source ranges.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Video layer mappings with source ranges.
    """
    return [
        layer
        for layer in _plan_layers(plan)
        if str(layer.get("type") or "").lower() == "video"
        and _source_range(layer) is not None
    ]


def _cut_times(plan: Mapping[str, Any]) -> list[float]:
    """Return timeline cut times from video layer starts.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Sorted unique layer-in timestamps greater than zero.
    """
    cuts: set[float] = set()
    for layer in _plan_layers(plan):
        if str(layer.get("type") or "").lower() != "video":
            continue
        start = _number(layer.get("in"))
        if start is not None and start > 1e-6:
            cuts.add(round(start, 6))
    return sorted(cuts)


def _impact_details(
    plan: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    beats: Sequence[float],
) -> tuple[float | None, list[dict[str, Any]]]:
    """Compute impact-overlap speeds and per-event timeline beat errors.

    Args:
        plan: Parsed VCE edit plan.
        events: All normalized events.
        beats: Timeline-relative beat timestamps.

    Returns:
        A tuple of the maximum speed on an impact-overlapping layer and per-event details.
    """
    layers = _video_layers_with_source(plan)
    max_speed: float | None = None
    details: list[dict[str, Any]] = []
    kill_set = {float(event["t"]) for event in _kill_events(events)}
    for event in events:
        timestamp = float(event["t"])
        mapped: list[tuple[float, Mapping[str, Any]]] = []
        for layer in layers:
            source_range = _source_range(layer)
            if source_range is None:
                continue
            source_in, source_out = source_range
            if not (source_in - 1e-6 <= timestamp <= source_out + 1e-6):
                continue
            speed = _layer_speed(layer)
            timeline_start = _number(layer.get("in")) or 0.0
            timeline_time = timeline_start + (timestamp - source_in) / speed
            mapped.append((timeline_time, layer))
            max_speed = speed if max_speed is None else max(max_speed, speed)
        if not mapped or timestamp not in kill_set:
            continue
        error_ms = min(
            (
                value
                for value in (
                    _nearest_beat_error_ms(timeline_time, beats)
                    for timeline_time, _layer in mapped
                )
                if value is not None
            ),
            default=None,
        )
        timeline_time, layer = min(mapped, key=lambda item: item[0])
        details.append(
            {
                "event_t": timestamp,
                "kind": event["kind"],
                "layer_id": str(layer.get("id") or ""),
                "timeline_t": round(timeline_time, 6),
                "beat_err_ms": round(error_ms, 3) if error_ms is not None else None,
            }
        )
    return max_speed, details


def _impact_coverage(
    plan: Mapping[str, Any],
    kills: Sequence[Mapping[str, Any]],
    top_n: int,
) -> dict[str, Any]:
    """Compute coverage of the strongest kill events by plan video source ranges.

    Args:
        plan: Parsed VCE edit plan.
        kills: Kill event records sorted by score then time.
        top_n: Number of strongest kill events to evaluate.

    Returns:
        Coverage details with count, ratio and the top kill events.
    """
    top_kills = list(kills[: max(1, int(top_n))])
    layers = _video_layers_with_source(plan)
    covered: list[float] = []
    for event in top_kills:
        timestamp = float(event["t"])
        if any(
            (source_range := _source_range(layer)) is not None
            and _range_contains(source_range, timestamp)
            for layer in layers
        ):
            covered.append(timestamp)
    total = len(top_kills)
    return {
        "count": len(covered),
        "total": total,
        "ratio": (len(covered) / total) if total else None,
        "top_kill_times": [float(event["t"]) for event in top_kills],
        "covered_kill_times": covered,
    }


def _music_correlation(
    plan: Mapping[str, Any],
    render_path: str | Path,
) -> tuple[float | None, dict[str, Any]]:
    """Correlate the rendered music-bed segment with the planned music window.

    Args:
        plan: Parsed VCE edit plan.
        render_path: Rendered MP4 path.

    Returns:
        A tuple of the correlation and source-window details.
    """
    layer, music_path = _find_music_layer(plan)
    details: dict[str, Any] = {
        "music_layer": str(layer.get("id") or "") if layer else None,
        "music_path": music_path,
    }
    if layer is None or music_path is None:
        details["reason"] = "no_music_layer"
        return None, details
    source_range = _source_range(layer)
    source_in = source_range[0] if source_range else 0.0
    source_out = source_range[1] if source_range else None
    timeline_in = _number(layer.get("in")) or 0.0
    timeline_out = _number(layer.get("out"))
    speed = _layer_speed(layer)
    timeline_duration = (
        timeline_out - timeline_in
        if timeline_out is not None and timeline_out > timeline_in
        else None
    )
    source_duration = (
        source_out - source_in
        if source_out is not None and source_out > source_in
        else (timeline_duration * speed if timeline_duration is not None else None)
    )
    duration = (
        min(timeline_duration, source_duration)
        if timeline_duration is not None and source_duration is not None
        else timeline_duration or source_duration
    )
    details.update(
        {
            "source_in": round(source_in, 6),
            "source_out": round(source_out, 6) if source_out is not None else None,
            "timeline_in": round(timeline_in, 6),
            "duration_seconds": round(duration, 6) if duration is not None else None,
            "speed": speed,
        }
    )
    if duration is None or duration <= 0.0:
        details["reason"] = "no_music_duration"
        return None, details
    output_samples = _extract_audio(render_path, offset=timeline_in, duration=duration)
    music_samples = _extract_audio(music_path, offset=source_in, duration=source_duration)
    if output_samples.size == 0 or music_samples.size == 0:
        details["reason"] = "audio_decode_failed"
        return None, details
    correlation = _pearson(output_samples, music_samples)
    details["correlation"] = round(correlation, 6) if correlation is not None else None
    return correlation, details


def verify_render(
    plan_path: str | Path,
    render_path: str | Path,
    events: Any = None,
    beats: Any = None,
    arcs: Any = None,
    *,
    music_corr_threshold: float = DEFAULT_MUSIC_CORR_THRESHOLD,
    loudness_mean_db_threshold: float = DEFAULT_LOUDNESS_MEAN_DB,
    max_speed_on_impact: float = DEFAULT_MAX_SPEED_ON_IMPACT,
    impact_top_n: int = DEFAULT_IMPACT_TOP_N,
    impact_required: int | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Verify a rendered montage and write a deterministic JSON report.

    Args:
        plan_path: Plan JSON path used for the render.
        render_path: Rendered MP4 path.
        events: Optional impact event records or a mapping containing them.
        beats: Optional timeline-relative beat timestamps, mapping, or JSON path. When
            omitted the planner beats sidecar next to the plan is used if present.
        arcs: Optional deterministic arc records (or evidence containing ``arcs``).
            When supplied, protected-window checks are added to the report.
        music_corr_threshold: Minimum output-versus-music correlation.
        loudness_mean_db_threshold: Minimum mean volume in dBFS.
        max_speed_on_impact: Maximum allowed speed on impact-overlapping video layers.
        impact_top_n: Number of strongest kill events evaluated for coverage.
        impact_required: Required covered kills; defaults to ``min(2, top count)``.
        report_path: Optional report path; defaults to ``<render>.verify.json``.

    Returns:
        The verifier report dictionary.

    Raises:
        VerificationError: If the plan cannot be loaded.
    """
    plan = _load_json(plan_path)
    if not isinstance(plan, Mapping):
        raise VerificationError("VCE plan must be a JSON object")
    render = Path(render_path)
    event_records = _normalize_events(events)
    beat_values = _normalize_beats(beats) if beats is not None else _default_beats(plan_path)
    kills = _kill_events(event_records)
    output_section = plan.get("output")
    output = output_section if isinstance(output_section, Mapping) else {}
    fps = _number(output.get("fps")) or 30.0
    frame_ms = 1000.0 / fps if fps > 0.0 else 1000.0 / 30.0

    music_corr, music_details = _music_correlation(plan, render)
    loudness_mean_db = _mean_volume_db(render)

    cut_errors = [
        error
        for error in (
            _nearest_beat_error_ms(cut, beat_values) for cut in _cut_times(plan)
        )
        if error is not None
    ]
    cut_beat_err_ms = statistics.median(cut_errors) if cut_errors else None
    cut_beat_err_max_ms = max(cut_errors) if cut_errors else None

    max_speed_on_impact_value, kill_details = _impact_details(
        plan,
        event_records,
        beat_values,
    )
    kill_errors = [
        float(detail["beat_err_ms"])
        for detail in kill_details
        if detail.get("beat_err_ms") is not None
    ]
    kill_beat_err_ms = statistics.median(kill_errors) if kill_errors else None
    kill_beat_err_max_ms = max(kill_errors) if kill_errors else None

    coverage = _impact_coverage(plan, kills, impact_top_n)
    coverage_required = (
        int(impact_required)
        if impact_required is not None
        else min(DEFAULT_IMPACT_REQUIRED, coverage["total"])
    )
    arc_report = check_arcs(plan, arcs, frame_seconds=frame_ms / 1000.0)

    checks: dict[str, bool | None] = {
        "music_corr": music_corr is not None and music_corr > float(music_corr_threshold),
        "loudness_mean_db": (
            loudness_mean_db is not None
            and loudness_mean_db > float(loudness_mean_db_threshold)
        ),
        "cut_beat_err_ms": (
            cut_beat_err_ms is not None and cut_beat_err_ms <= frame_ms
            if cut_errors
            else None
        ),
        "kill_beat_err_ms": (
            kill_beat_err_ms is not None and kill_beat_err_ms <= frame_ms
            if kills
            else None
        ),
        "impact_coverage": (
            coverage["count"] >= coverage_required if coverage["total"] else None
        ),
        "max_speed_on_impact": (
            max_speed_on_impact_value <= float(max_speed_on_impact)
            if max_speed_on_impact_value is not None
            else None
        ),
        "arcs_complete": arc_report["arcs_complete"],
        "no_cuts_inside_arcs": arc_report["no_cuts_inside_arcs"],
        "engagement_start_shown": arc_report["setup_shown"],
        "setup_shown": arc_report["setup_shown"],
    }
    passed = all(value is not False for value in checks.values())

    metrics: dict[str, Any] = {
        "music_corr": round(music_corr, 6) if music_corr is not None else None,
        "loudness_mean_db": (
            round(loudness_mean_db, 3) if loudness_mean_db is not None else None
        ),
        "cut_beat_err_ms": round(cut_beat_err_ms, 3) if cut_beat_err_ms is not None else None,
        "cut_beat_err": round(cut_beat_err_ms, 3) if cut_beat_err_ms is not None else None,
        "cut_beat_err_max_ms": (
            round(cut_beat_err_max_ms, 3) if cut_beat_err_max_ms is not None else None
        ),
        "kill_beat_err_ms": round(kill_beat_err_ms, 3) if kill_beat_err_ms is not None else None,
        "kill_beat_err": round(kill_beat_err_ms, 3) if kill_beat_err_ms is not None else None,
        "kill_beat_err_max_ms": (
            round(kill_beat_err_max_ms, 3) if kill_beat_err_max_ms is not None else None
        ),
        "impact_coverage": coverage["count"],
        "impact_coverage_total": coverage["total"],
        "impact_coverage_ratio": (
            round(coverage["ratio"], 6) if coverage["ratio"] is not None else None
        ),
        "impact_coverage_required": coverage_required if coverage["total"] else None,
        "max_speed_on_impact": (
            round(max_speed_on_impact_value, 6)
            if max_speed_on_impact_value is not None
            else None
        ),
        "arc_count": arc_report["arc_count"],
        "arcs_complete": arc_report["arcs_complete"],
        "arcs_complete_count": arc_report["complete_count"],
        "no_cuts_inside_arcs": arc_report["no_cuts_inside_arcs"],
        "cuts_inside_arcs": arc_report["cuts_inside_count"],
        "setup_shown": arc_report["setup_shown"],
        "setup_shown_count": arc_report["setup_shown_count"],
    }
    thresholds = {
        "music_corr": float(music_corr_threshold),
        "loudness_mean_db": float(loudness_mean_db_threshold),
        "cut_beat_err_ms": round(frame_ms, 3),
        "kill_beat_err_ms": round(frame_ms, 3),
        "impact_coverage": coverage_required if coverage["total"] else None,
        "max_speed_on_impact": float(max_speed_on_impact),
        "arcs_complete": True if arc_report["arc_count"] else None,
        "no_cuts_inside_arcs": True if arc_report["arc_count"] else None,
        "setup_shown": True if arc_report["arc_count"] else None,
    }
    report_target = (
        Path(report_path)
        if report_path is not None
        else render.with_name(f"{render.stem}.verify.json")
    )
    report: dict[str, Any] = {
        "plan": str(Path(plan_path).resolve()),
        "render": str(render.resolve()),
        "report": str(report_target.resolve()),
        "fps": round(fps, 6),
        "frame_ms": round(frame_ms, 6),
        "passed": passed,
        "metrics": metrics,
        "thresholds": thresholds,
        "checks": checks,
        "details": {
            "music": music_details,
            "cuts": {
                "times": _cut_times(plan),
                "errors_ms": [round(error, 3) for error in cut_errors],
            },
            "kills": {
                "events": kill_details,
                "covered_times": coverage["covered_kill_times"],
                "top_kill_times": coverage["top_kill_times"],
            },
            "arcs": arc_report,
            "beats_used": beat_values,
        },
    }
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


__all__ = [
    "DEFAULT_IMPACT_REQUIRED",
    "DEFAULT_IMPACT_TOP_N",
    "DEFAULT_LOUDNESS_MEAN_DB",
    "DEFAULT_MAX_SPEED_ON_IMPACT",
    "DEFAULT_MUSIC_CORR_THRESHOLD",
    "KILL_EVENT_KINDS",
    "VerificationError",
    "verify_render",
]
