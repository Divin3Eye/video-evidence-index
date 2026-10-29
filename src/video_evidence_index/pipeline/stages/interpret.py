"""Interpretation stage: run grounded AI interpretation passes over measurements."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from video_evidence_index.errors import InterpretationError
from video_evidence_index.interpretations import (
    GroundingStats,
    InterpretationEngine,
    write_understanding_markdown,
)
from video_evidence_index.models import Interpretation
from video_evidence_index.pipeline.context import FeatureResult, IngestResult, MeasurementResult
from video_evidence_index.pipeline.stages.base import Stage

INTERPRET_ENV_VAR = "VEI_INTERPRET"
INTERPRET_DEFAULT_ENABLED = True


def interpret_enabled(context: dict[str, Any]) -> bool:
    """Return whether the AI interpretation stage should run for this process.

    Args:
        context: Pipeline context that may carry an explicit override.

    Returns:
        True when interpretations are enabled; the ``VEI_INTERPRET`` env var or context
        override controls the process default, which is enabled.
    """
    raw: Any = context.get("interpret_enabled")
    if raw is None:
        raw = os.environ.get(INTERPRET_ENV_VAR)
    value = str(raw) if raw is not None else ""
    if not value.strip():
        value = "1" if INTERPRET_DEFAULT_ENABLED else "0"
    return value.strip().lower() not in {"0", "false", "no", "off"}


class InterpretStage(Stage):
    """Run the grounded AI interpretation layer over deterministic measurements."""

    def __init__(self, engine: InterpretationEngine | None = None) -> None:
        """Configure the interpretation stage.

        Args:
            engine: Optional interpretation engine override; defaults to the standard engine.
        """
        self.engine = engine

    def name(self) -> str:
        """Return the interpretation stage identifier."""
        return "interpret"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Generate grounded AI interpretations and persist the understanding timeline.

        Args:
            context: Pipeline context with ``ingest``, ``measurements`` and ``features``.

        Returns:
            The updated pipeline context with ``interpretations`` and grounding stats.

        Raises:
            InterpretationError: If no ingest result is available and interpretations run.
        """
        if not interpret_enabled(context):
            context["interpretations"] = []
            context["interpretation_stats"] = GroundingStats()
            context["interpretation_status"] = "skipped"
            self._write_understanding(context)
            return context
        ingest = context.get("ingest")
        if not isinstance(ingest, IngestResult):
            raise InterpretationError("InterpretStage requires a completed ingest result in context['ingest'].")
        measurements_result = context.get("measurements")
        measurements = list(measurements_result.measurements) if isinstance(measurements_result, MeasurementResult) else []
        features = context.get("features")
        engine = self.engine or InterpretationEngine()
        interpretations, stats = engine.interpret_video(str(ingest.path), ingest, measurements, features)
        index = context.get("index")
        if index is not None and hasattr(index, "videos") and list(getattr(index, "videos") or []):
            index.videos[0].interpretations = list(interpretations)
        context["interpretations"] = list(interpretations)
        context["interpretation_stats"] = stats
        context["interpretation_status"] = "complete" if interpretations else "abstain"
        self._write_understanding(context)
        return context

    def _write_understanding(self, context: dict[str, Any]) -> None:
        """Write the understanding timeline markdown next to the configured out dir.

        Args:
            context: Pipeline context carrying index, interpretations and stats.
        """
        index = context.get("index")
        video = index.videos[0] if index is not None and hasattr(index, "videos") and list(getattr(index, "videos") or []) else None
        ingest = context.get("ingest")
        shots: list[dict[str, Any]] = []
        for interpretation in list(context.get("interpretations") or []):
            if str(getattr(interpretation, "type", "")) != "visual":
                continue
            content = dict(getattr(interpretation, "content", None) or {})
            shots.append(
                {
                    "scene_id": str(getattr(interpretation, "interpretation_id", "") or "").replace("interp_visual_", ""),
                    "start": float(getattr(interpretation, "start", None) or 0.0),
                    "end": float(getattr(interpretation, "end", None) or 0.0),
                    "shot_summary": str(content.get("shot_summary") or ""),
                    "actions": list(content.get("actions") or []),
                    "people": list(content.get("people") or []),
                    "objects": list(content.get("objects") or []),
                    "on_screen_text": list(content.get("on_screen_text") or []),
                    "camera": str(content.get("camera") or "unknown"),
                }
            )
        transcript_segments: list[dict[str, Any]] = []
        for interpretation in list(context.get("interpretations") or []):
            if str(getattr(interpretation, "type", "")) != "transcript":
                continue
            content = dict(getattr(interpretation, "content", None) or {})
            text = str(content.get("text") or content.get("transcript") or "").strip()
            if not text:
                continue
            transcript_segments.append(
                {
                    "start": float(content.get("start") or getattr(interpretation, "start", 0.0) or 0.0),
                    "end": float(content.get("end") or getattr(interpretation, "end", 0.0) or 0.0),
                    "speaker": str(content.get("speaker") or "SPEAKER_00"),
                    "text": text,
                }
            )
        features = context.get("features")
        if not transcript_segments and features is not None and getattr(features, "transcript_segments", None):
            for segment in list(getattr(features, "transcript_segments") or []):
                transcript_segments.append(
                    {
                        "start": float(getattr(segment, "start", 0.0) or 0.0),
                        "end": float(getattr(segment, "end", 0.0) or 0.0),
                        "speaker": str(getattr(segment, "speaker", None) or "SPEAKER_00"),
                        "text": str(getattr(segment, "transcript", None) or ""),
                    }
                )
        narrative_beats: list[dict[str, Any]] = []
        for interpretation in list(context.get("interpretations") or []):
            if str(getattr(interpretation, "type", "")) != "narrative":
                continue
            content = dict(getattr(interpretation, "content", None) or {})
            for beat in list(content.get("narrative_beats") or []):
                narrative_beats.append(
                    {
                        "label": str(beat.get("label") or ""),
                        "start": float(beat.get("start") or 0.0),
                        "end": float(beat.get("end") or 0.0),
                        "description": str(beat.get("description") or ""),
                    }
                )
        out_dir = str(context.get("out_dir") or "indexes")
        understanding_path = Path(out_dir) / "understanding.md"
        understanding_path.parent.mkdir(parents=True, exist_ok=True)
        stats = context.get("interpretation_stats")
        document = {
            "video_id": str(getattr(video, "video_id", None) or getattr(ingest, "video_id", "") or ""),
            "source_uri": str(getattr(ingest, "path", None) or context.get("video_path") or ""),
            "duration_seconds": float(getattr(ingest, "duration_seconds", None) or getattr(video, "duration_seconds", None) or 0.0),
            "stats": {
                "accepted": int(getattr(stats, "accepted", 0) or 0),
                "downgraded": int(getattr(stats, "downgraded", 0) or 0),
                "rejected": int(getattr(stats, "rejected", 0) or 0),
                "abstentions": int(getattr(stats, "abstentions", 0) or 0),
            },
            "shots": shots,
            "transcript_segments": transcript_segments,
            "narrative_beats": narrative_beats,
        }
        write_understanding_markdown(understanding_path, document)
        context["understanding_path"] = str(understanding_path)
        return None
