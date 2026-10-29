"""Strict JSON parsing helpers for AI vision and video-level interpretation payloads."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

VISUAL_PROMPT_VERSION = "1.0.0"
VIDEO_LEVEL_PROMPT_VERSION = "1.0.0"

VISUAL_REQUIRED_KEYS: tuple[str, ...] = (
    "actions",
    "people",
    "objects",
    "on_screen_text",
    "camera",
    "shot_summary",
    "confidence",
)
VIDEO_LEVEL_REQUIRED_KEYS: tuple[str, ...] = (
    "scene_summaries",
    "entities",
    "narrative_beats",
    "genre",
    "style_fingerprint",
    "confidence",
)
TRANSITION_HINT_KEYS: tuple[str, ...] = ("cut", "transition", "dissolve", "fade", "edit")


def strip_code_fences(text: str) -> str:
    """Remove markdown code fences and surrounding prose, returning raw JSON text.

    Args:
        text: Raw model completion text.

    Returns:
        The completion text with fence markers and prose stripped.
    """
    kept_lines = [line for line in text.splitlines() if line.strip() and not line.strip().startswith("```")]
    return "\n".join(kept_lines).strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first balanced JSON object from ``text``.

    Args:
        text: Raw model completion text.

    Returns:
        The parsed JSON object, or ``None`` when no valid JSON object is present.
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    end_index = -1
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end_index = index
                break
    if end_index < 0:
        return None
    try:
        parsed = json.loads(text[start : end_index + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _string_list(value: Any) -> list[str] | None:
    """Coerce ``value`` into a list of non-empty strings; ``None`` when invalid.

    Args:
        value: Candidate value; must be a list of strings.

    Returns:
        The normalized list of strings, or ``None`` when the value is not a valid string list.
    """
    if not isinstance(value, list):
        return None
    strings: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            return None
        strings.append(item.strip())
    return strings


def _float_in_unit_interval(value: Any) -> float | None:
    """Coerce ``value`` into a confidence float within ``[0.0, 1.0]``.

    Args:
        value: Candidate numeric value.

    Returns:
        The normalized float, or ``None`` when the value is missing or out of range.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if number < 0.0 or number > 1.0:
        return None
    return number


def parse_visual_content(text: str) -> dict[str, Any] | None:
    """Parse and strictly validate a shot visual interpretation JSON payload.

    Args:
        text: Raw model completion text for one frame.

    Returns:
        The normalized visual content dictionary, or ``None`` when the payload is not
        valid strict JSON or is missing required keys.
    """
    payload = extract_json_object(strip_code_fences(text))
    if payload is None:
        return None
    if any(key not in payload for key in VISUAL_REQUIRED_KEYS):
        return None
    actions = _string_list(payload.get("actions"))
    people = _string_list(payload.get("people"))
    objects = _string_list(payload.get("objects"))
    on_screen_text = _string_list(payload.get("on_screen_text"))
    if actions is None or people is None or objects is None or on_screen_text is None:
        return None
    camera = payload.get("camera")
    shot_summary = payload.get("shot_summary")
    if not isinstance(camera, str) or not isinstance(shot_summary, str):
        return None
    confidence = _float_in_unit_interval(payload.get("confidence"))
    if confidence is None:
        return None
    return {
        "actions": actions,
        "people": people,
        "objects": objects,
        "on_screen_text": on_screen_text,
        "camera": camera,
        "shot_summary": shot_summary,
        "confidence": confidence,
    }


def parse_video_level_content(text: str) -> dict[str, Any] | None:
    """Parse and strictly validate the video-level narrative JSON payload.

    Args:
        text: Raw model completion text for the concatenated shot summaries.

    Returns:
        The normalized video-level content dictionary, or ``None`` when the payload is
        not valid strict JSON or is missing required keys.
    """
    payload = extract_json_object(strip_code_fences(text))
    if payload is None:
        return None
    if any(key not in payload for key in VIDEO_LEVEL_REQUIRED_KEYS):
        return None
    scene_summaries = _string_list(payload.get("scene_summaries")) or []
    entities = _string_list(payload.get("entities")) or []
    raw_beats = payload.get("narrative_beats")
    beats: list[dict[str, Any]] = []
    if isinstance(raw_beats, list):
        for beat in raw_beats:
            if not isinstance(beat, dict):
                return None
            label = beat.get("label")
            description = beat.get("description")
            if not isinstance(label, str) or not isinstance(description, str):
                return None
            start = float(beat.get("start") or 0.0)
            end = float(beat.get("end") or 0.0)
            beats.append(
                {
                    "label": label,
                    "start": start,
                    "end": end,
                    "description": description,
                }
            )
    genre = payload.get("genre")
    style_raw = payload.get("style_fingerprint")
    if not isinstance(genre, str) or not isinstance(style_raw, dict):
        return None
    style = {
        "pacing": str(style_raw.get("pacing") or ""),
        "palette": str(style_raw.get("palette") or ""),
        "camera_style": str(style_raw.get("camera_style") or ""),
    }
    confidence = _float_in_unit_interval(payload.get("confidence"))
    if confidence is None:
        return None
    return {
        "scene_summaries": scene_summaries,
        "entities": entities,
        "narrative_beats": beats,
        "genre": genre,
        "style_fingerprint": style,
        "confidence": confidence,
    }


def visual_abstention_content() -> dict[str, Any]:
    """Return the low-confidence abstention content for an unparseable visual frame.

    Returns:
        A strict visual content dictionary with empty lists and zero confidence.
    """
    return {
        "actions": [],
        "people": [],
        "objects": [],
        "on_screen_text": [],
        "camera": "unknown",
        "shot_summary": "",
        "confidence": 0.0,
    }


def video_level_abstention_content() -> dict[str, Any]:
    """Return the low-confidence abstention content for an unparseable video-level pass.

    Returns:
        A strict video-level content dictionary with empty collections and zero confidence.
    """
    return {
        "scene_summaries": [],
        "entities": [],
        "narrative_beats": [],
        "genre": "",
        "style_fingerprint": {"pacing": "", "palette": "", "camera_style": ""},
        "confidence": 0.0,
    }


def content_claims_transition(content: Mapping[str, Any]) -> bool:
    """Return whether an interpretation content payload claims a cut/edit/dissolve.

    Args:
        content: Interpretation content dictionary.

    Returns:
        True when a transition hint key is present in the content mapping.
    """

    def _claims(value: Any) -> bool:
        if isinstance(value, str):
            lowered = value.lower()
            return any(hint in lowered for hint in TRANSITION_HINT_KEYS)
        if isinstance(value, (list, tuple)):
            return any(_claims(item) for item in value)
        if isinstance(value, dict):
            return any(_claims(item) for item in value.values())
        return False

    return any(_claims(value) for value in content.values())


def build_visual_prompt() -> str:
    """Build the strict visual interpretation prompt (task plus schema fields only).

    Returns:
        The prompt text; no source paths, filenames or content hints are included.
    """
    return (
        "Analyze the visual content of this frame from a video and return only JSON, "
        'with no markdown fences or prose, using exactly these fields: '
        '{"actions": ["..."], "people": ["..."], "objects": ["..."], '
        '"on_screen_text": ["..."], "camera": "...", "shot_summary": "...", "confidence": 0.0}. '
        "The top level object must contain all of actions, people, objects, on_screen_text, "
        "camera, shot_summary and confidence."
    )


def build_video_level_prompt(summaries: list[str]) -> str:
    """Build the strict video-level narrative prompt from concatenated shot summaries.

    Args:
        summaries: Ordered shot summary lines; the prompt must not include source paths.

    Returns:
        The prompt text carrying task plus the required JSON schema fields only.
    """
    lines = "\n".join(f"- {summary}" for summary in summaries)
    return (
        "You are analyzing a video using deterministic shot measurements. Return only JSON, "
        "with no markdown fences or prose, using exactly these fields: "
        '{"scene_summaries": ["..."], "entities": ["..."], "narrative_beats": [{"label": "...", "start": 0, "end": 0, "description": "..."}], '
        '"genre": "...", "style_fingerprint": {"pacing": "...", "palette": "...", "camera_style": "..."}, "confidence": 0.0}. '
        "Base the narrative beats strictly on the shot summaries below.\n"
        f"{lines}"
    )


__all__ = [
    "TRANSITION_HINT_KEYS",
    "VIDEO_LEVEL_PROMPT_VERSION",
    "VIDEO_LEVEL_REQUIRED_KEYS",
    "VISUAL_PROMPT_VERSION",
    "VISUAL_REQUIRED_KEYS",
    "build_visual_prompt",
    "build_video_level_prompt",
    "content_claims_transition",
    "extract_json_object",
    "parse_video_level_content",
    "parse_visual_content",
    "strip_code_fences",
    "video_abstention_content",
    "visual_abstention_content",
]
