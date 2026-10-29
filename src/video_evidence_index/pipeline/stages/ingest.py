"""Ingest stage: validate and normalize source video files via FFmpeg."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from video_evidence_index.errors import IngestError
from video_evidence_index.pipeline.context import IngestResult
from video_evidence_index.pipeline.stages.base import Stage
from video_evidence_index.utils import media


def _video_id_for(path: Path) -> str:
    """Derive a schema-compliant video identifier from a file stem.

    Args:
        path: Normalized source video path.

    Returns:
        A video id matching ``^[A-Za-z0-9][A-Za-z0-9._-]*$``.
    """
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", path.stem)
    if not stem or not stem[0].isalnum():
        stem = f"video_{stem}"
    return stem


class IngestStage(Stage):
    """Validate and normalize source video files before feature extraction."""

    def name(self) -> str:
        """Return the ingest stage identifier."""
        return "ingest"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Probe, hash and normalize the source video in ``context['video_path']``.

        Args:
            context: Pipeline context carrying ``video_path``.

        Returns:
            The updated pipeline context with an ``ingest`` result and artifacts dir.

        Raises:
            IngestError: If the input is missing, unreadable or has no measurable duration.
        """
        raw_path = context.get("video_path")
        if not raw_path:
            raise IngestError("IngestStage requires context['video_path'] to be set.")
        path = Path(str(raw_path)).expanduser().resolve()
        if not path.is_file():
            raise IngestError(f"Ingest input is not an existing file: {raw_path}")
        probe = media.probe_video(path)
        duration_seconds = float(probe.get("duration_seconds") or 0.0)
        if duration_seconds <= 0.0:
            raise IngestError(f"Video has no measurable duration: {path}")
        artifacts_dir = Path(str(context.get("artifacts_dir") or tempfile.mkdtemp(prefix="vei_artifacts_")))
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        audio_path: str | None = None
        if bool(probe.get("has_audio")) and probe.get("audio_codec"):
            audio_path = str(artifacts_dir / f"{path.stem}_audio.wav")
            media.extract_audio_wav(str(path), audio_path)
        context["artifacts_dir"] = str(artifacts_dir)
        context["ingest"] = IngestResult(
            video_id=_video_id_for(path),
            uri=str(path),
            path=str(path),
            duration_seconds=duration_seconds,
            width=int(probe.get("width") or 0),
            height=int(probe.get("height") or 0),
            fps=float(probe.get("fps") or 0.0),
            codec=str(probe.get("video_codec") or ""),
            audio_present=bool(probe.get("has_audio")),
            sha256=media.sha256_of(path),
            audio_path=audio_path,
            probe_confidence=1.0,
            tool_version=str(probe.get("tool_version") or "1.0"),
        )
        return context
