"""Shared helpers for generic moment/arc editing grammar.

The editor, planner and verifier all consume deterministic arc windows from the
measurement layer. These helpers normalize arc records, map source windows onto the
timeline through video layers, and report protected-window violations without
inventing or moving any deterministic timestamp.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

DEFAULT_PROTECTED_SPEED = 1.0
TIMELINE_EPSILON = 1e-6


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


def _payload(item: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the nested value payload of a measurement-like record.

    Args:
        item: Mapping that may carry a ``value`` mapping.

    Returns:
        The nested value mapping, or the original mapping.
    """
    value = item.get("value")
    return value if isinstance(value, Mapping) else item


def normalize_key_moments(raw: Any) -> list[dict[str, Any]]:
    """Normalize key-moment records from evidence, measurements or a plain list.

    Args:
        raw: Evidence mapping with ``key_moments``, an explicit sequence, or a
            single record.

    Returns:
        Key-moment dictionaries with ``setup_start``, ``payoff`` and
        ``reaction_end`` fields sorted by payoff.
    """
    items: Any = raw
    if isinstance(raw, Mapping):
        for key in ("key_moments", "moments", "arcs"):
            if key in raw:
                items = raw[key]
                break
        else:
            items = [raw]
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    records: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        payload = _payload(item)
        payoff = _number(payload.get("payoff", payload.get("t", item.get("payoff"))))
        setup = _number(
            payload.get("setup_start", payload.get("start", item.get("start")))
        )
        reaction = _number(
            payload.get("reaction_end", payload.get("end", item.get("end")))
        )
        if payoff is None and setup is None and reaction is None:
            continue
        payoff_value = payoff if payoff is not None else setup or 0.0
        setup_value = setup if setup is not None else payoff_value
        reaction_value = reaction if reaction is not None else payoff_value
        reaction_value = max(reaction_value, setup_value)
        records.append(
            {
                "setup_start": round(setup_value, 6),
                "payoff": round(payoff_value, 6),
                "reaction_end": round(reaction_value, 6),
                "score": float(_number(payload.get("score")) or 0.0),
            }
        )
    return sorted(records, key=lambda record: float(record["payoff"]))


def normalize_arcs(raw: Any) -> list[dict[str, Any]]:
    """Normalize arc records from evidence, measurements or a plain list.

    Args:
        raw: Evidence mapping with ``arcs``, an explicit sequence, or a single
            arc record.

    Returns:
        Arc dictionaries with protected windows, a primary payoff and all payoff
        times, sorted by setup start.
    """
    items: Any = raw
    if isinstance(raw, Mapping):
        for key in ("arcs", "key_moments", "moments"):
            if key in raw:
                items = raw[key]
                break
        else:
            items = [raw]
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    records: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        payload = _payload(item)
        setup = _number(
            payload.get("setup_start", payload.get("start", item.get("start")))
        )
        reaction = _number(
            payload.get("reaction_end", payload.get("end", item.get("end")))
        )
        payoff = _number(payload.get("payoff", payload.get("t", item.get("payoff"))))
        raw_payoffs = payload.get("payoffs")
        payoffs: list[float] = []
        if isinstance(raw_payoffs, Sequence) and not isinstance(
            raw_payoffs, (str, bytes)
        ):
            for value in raw_payoffs:
                number = _number(value)
                if number is not None:
                    payoffs.append(round(number, 6))
        if not payoffs and payoff is not None:
            payoffs = [round(payoff, 6)]
        if payoff is None and payoffs:
            payoff = max(payoffs)
        if setup is None:
            setup = min(payoffs) if payoffs else None
        if reaction is None:
            reaction = max(payoffs) if payoffs else None
        if setup is None or reaction is None:
            continue
        reaction = max(reaction, setup)
        records.append(
            {
                "setup_start": round(setup, 6),
                "payoff": round(float(payoff if payoff is not None else max(payoffs or [setup])), 6),
                "reaction_end": round(reaction, 6),
                "payoffs": sorted(set(payoffs)),
                "score": float(_number(payload.get("score")) or 0.0),
            }
        )
    return sorted(records, key=lambda record: float(record["setup_start"]))


def source_range(layer: Mapping[str, Any]) -> tuple[float, float] | None:
    """Return a layer's finite positive source range.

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


def layer_speed(layer: Mapping[str, Any]) -> float:
    """Return a layer's positive speed, defaulting to ``1.0``.

    Args:
        layer: VCE layer mapping.

    Returns:
        The layer speed.
    """
    speed = _number(layer.get("speed"))
    return speed if speed is not None and speed > 0.0 else 1.0


def plan_layers(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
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
    return (
        [layer for layer in tracks if isinstance(layer, Mapping)]
        if isinstance(tracks, list)
        else []
    )


def video_layers(plan: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return video layers with usable source ranges.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Video layer mappings with finite source ranges.
    """
    return [
        layer
        for layer in plan_layers(plan)
        if str(layer.get("type") or "").lower() == "video"
        and source_range(layer) is not None
    ]


def map_source_to_timeline(
    layer: Mapping[str, Any],
    timestamp: float,
) -> float | None:
    """Map a source timestamp through a video layer to timeline time.

    Args:
        layer: Video layer with source_in/source_out/speed/in fields.
        timestamp: Source timestamp in seconds.

    Returns:
        The timeline timestamp, or ``None`` when outside the layer.
    """
    source = source_range(layer)
    if source is None:
        return None
    source_in, source_out = source
    if timestamp < source_in - TIMELINE_EPSILON or timestamp > source_out + TIMELINE_EPSILON:
        return None
    timeline_in = _number(layer.get("in")) or 0.0
    return timeline_in + (float(timestamp) - source_in) / layer_speed(layer)


def timeline_windows_for_arc(
    arc: Mapping[str, Any],
    layers: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Map an arc's protected source window onto timeline windows.

    Args:
        arc: Normalized arc record.
        layers: Video layers that may fully contain the arc window.

    Returns:
        Timeline window dictionaries for every layer that fully covers the arc.
    """
    setup_start = float(arc["setup_start"])
    reaction_end = float(arc["reaction_end"])
    windows: list[dict[str, Any]] = []
    for layer in layers:
        source = source_range(layer)
        if source is None:
            continue
        if not (
            source[0] - TIMELINE_EPSILON <= setup_start
            and reaction_end <= source[1] + TIMELINE_EPSILON
        ):
            continue
        timeline_start = map_source_to_timeline(layer, setup_start)
        timeline_end = map_source_to_timeline(layer, reaction_end)
        if timeline_start is None or timeline_end is None:
            continue
        windows.append(
            {
                "layer_id": str(layer.get("id") or ""),
                "start": round(timeline_start, 6),
                "end": round(max(timeline_start, timeline_end), 6),
                "speed": layer_speed(layer),
            }
        )
    return windows


def timeline_boundaries(plan: Mapping[str, Any]) -> list[float]:
    """Return video layer in/out boundaries in timeline seconds.

    Args:
        plan: Parsed VCE edit plan.

    Returns:
        Sorted unique positive timeline boundaries.
    """
    boundaries: set[float] = set()
    for layer in video_layers(plan):
        for key in ("in", "out"):
            value = _number(layer.get(key))
            if value is not None and value > TIMELINE_EPSILON:
                boundaries.add(round(value, 6))
    return sorted(boundaries)


def _inside(value: float, start: float, end: float, tolerance: float) -> bool:
    """Return whether ``value`` is strictly inside a window.

    Args:
        value: Timeline timestamp.
        start: Window start.
        end: Window end.
        tolerance: Boundary tolerance in seconds.

    Returns:
        ``True`` when strictly inside the protected window.
    """
    return start + tolerance < value < end - tolerance


def check_arcs(
    plan: Mapping[str, Any],
    arcs: Any,
    *,
    frame_seconds: float = 1.0 / 30.0,
) -> dict[str, Any]:
    """Evaluate protected-arc completeness and cut-boundary violations.

    Args:
        plan: Parsed VCE edit plan.
        arcs: Arc records or evidence containing ``arcs``.
        frame_seconds: Frame duration used as the boundary tolerance.

    Returns:
        A report with per-arc details and aggregate pass/fail flags. Flags are
        ``None`` when no arcs were supplied.
    """
    records = normalize_arcs(arcs)
    layers = video_layers(plan)
    boundaries = timeline_boundaries(plan)
    details: list[dict[str, Any]] = []
    complete_count = 0
    setup_count = 0
    cuts_inside_count = 0
    for index, arc in enumerate(records, start=1):
        setup_start = float(arc["setup_start"])
        reaction_end = float(arc["reaction_end"])
        containing = [
            layer
            for layer in layers
            if (
                (source := source_range(layer)) is not None
                and source[0] - TIMELINE_EPSILON <= setup_start
                and reaction_end <= source[1] + TIMELINE_EPSILON
            )
        ]
        setup_shown = any(
            (
                (source := source_range(layer)) is not None
                and source[0] - TIMELINE_EPSILON <= setup_start <= source[1] + TIMELINE_EPSILON
            )
            for layer in layers
        )
        windows = timeline_windows_for_arc(arc, containing)
        cuts_inside: list[float] = []
        for window in windows:
            cuts_inside.extend(
                boundary
                for boundary in boundaries
                if _inside(
                    boundary,
                    float(window["start"]),
                    float(window["end"]),
                    frame_seconds,
                )
            )
        cuts_inside = sorted(set(cuts_inside))
        complete = bool(windows)
        complete_count += int(complete)
        setup_count += int(setup_shown)
        cuts_inside_count += len(cuts_inside)
        details.append(
            {
                "index": index,
                "setup_start": setup_start,
                "payoff": float(arc["payoff"]),
                "reaction_end": reaction_end,
                "payoffs": [float(value) for value in arc["payoffs"]],
                "complete": complete,
                "setup_shown": setup_shown,
                "timeline_windows": windows,
                "cuts_inside": cuts_inside,
            }
        )
    has_arcs = bool(records)
    no_cuts = None
    if has_arcs:
        no_cuts = cuts_inside_count == 0 if any(item["complete"] for item in details) else None
    return {
        "arcs": details,
        "arc_count": len(records),
        "complete_count": complete_count,
        "setup_shown_count": setup_count,
        "cuts_inside_count": cuts_inside_count,
        "arcs_complete": (complete_count == len(records)) if has_arcs else None,
        "setup_shown": (setup_count == len(records)) if has_arcs else None,
        "no_cuts_inside_arcs": no_cuts,
    }


__all__ = [
    "DEFAULT_PROTECTED_SPEED",
    "TIMELINE_EPSILON",
    "check_arcs",
    "layer_speed",
    "map_source_to_timeline",
    "normalize_arcs",
    "normalize_key_moments",
    "plan_layers",
    "source_range",
    "timeline_boundaries",
    "timeline_windows_for_arc",
    "video_layers",
]
