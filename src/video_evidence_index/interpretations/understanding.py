"""Writer for the human-readable understanding timeline document."""

from __future__ import annotations

from pathlib import Path
from typing import Any

UNDERSTANDING_FILENAME = "understanding.md"


def render_understanding_markdown(document: dict[str, Any]) -> str:
    """Render the understanding timeline markdown from a context document.

    Args:
        document: Mapping with ``video_id``, ``source_uri``, ``duration_seconds``, ``stats``,
            ``shots``, ``transcript_segments`` and ``narrative_beats`` keys.

    Returns:
        The markdown representation of the understanding timeline.
    """
    lines: list[str] = [f"# Understanding — {document.get('video_id') or 'unknown'}", ""]
    lines.append(f"- Source: {document.get('source_uri') or 'unknown'}")
    lines.append(f"- Duration: {float(document.get('duration_seconds') or 0.0):.1f}s")
    stats = dict(document.get("stats") or {})
    lines.append(
        "- Grounding stats: "
        f"accepted={stats.get('accepted') or 0} downgraded={stats.get('downgraded') or 0} "
        f"rejected={stats.get('rejected') or 0} abstentions={stats.get('abstentions') or 0}"
    )
    lines.append("")
    lines.append("## Shot interpretations")
    lines.append("")
    shots = list(document.get("shots") or [])
    if not shots:
        lines.append("_No grounded shot interpretations available._")
        lines.append("")
    for shot in shots:
        lines.append(
            f"### Shot {shot.get('scene_id') or shot.get('shot_id') or '?'} "
            f"({float(shot.get('start') or 0.0):.1f}s – {float(shot.get('end') or 0.0):.1f}s)"
        )
        lines.append("")
        lines.append(f"- Summary: {shot.get('shot_summary') or shot.get('summary') or 'unavailable'}")
        lines.append(f"- Actions: {', '.join(str(value) for value in shot.get('actions') or []) or 'none'}")
        lines.append(f"- People: {', '.join(str(value) for value in shot.get('people') or []) or 'none'}")
        lines.append(f"- Objects: {', '.join(str(value) for value in shot.get('objects') or []) or 'none'}")
        lines.append(f"- On-screen text: {', '.join(str(value) for value in shot.get('on_screen_text') or []) or 'none'}")
        lines.append(f"- Camera: {shot.get('camera') or 'unknown'}")
        lines.append("")
    lines.append("## Transcript")
    lines.append("")
    segments = list(document.get("transcript_segments") or [])
    if not segments:
        lines.append("_No grounded transcript segments available._")
        lines.append("")
    for segment in segments:
        lines.append(
            f"- {float(segment.get('start') or 0.0):.1f}s–{float(segment.get('end') or 0.0):.1f}s "
            f"[{segment.get('speaker') or 'SPEAKER_00'}]: {segment.get('text') or ''}"
        )
    lines.append("")
    lines.append("## Narrative beats")
    lines.append("")
    beats = list(document.get("narrative_beats") or [])
    if not beats:
        lines.append("_No grounded narrative beats available._")
        lines.append("")
    for beat in beats:
        lines.append(
            f"- {beat.get('label') or 'beat'} ({float(beat.get('start') or 0.0):.1f}s – {float(beat.get('end') or 0.0):.1f}s): {beat.get('description') or ''}"
        )
    lines.append("")
    return "\n".join(lines)


def write_understanding_markdown(path: str | Path, document: dict[str, Any]) -> Path:
    """Write the understanding timeline markdown to ``path``.

    Args:
        path: Destination markdown file path.
        document: Rendering input mapping.

    Returns:
        The written file path.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_understanding_markdown(document), encoding="utf-8")
    return target


__all__ = [
    "UNDERSTANDING_FILENAME",
    "render_understanding_markdown",
    "write_understanding_markdown",
]
