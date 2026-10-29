"""Typed pipeline context models shared by pipeline stages."""

from __future__ import annotations

from pydantic import BaseModel, Field

from video_evidence_index.models.base import (
    Confidence,
    FrameAnalysis,
    Measurement,
    Provenance,
    SpeechSegment,
)


class IngestResult(BaseModel):
    """Ingest stage output stored in the pipeline context."""

    video_id: str
    uri: str
    path: str
    duration_seconds: float
    width: int
    height: int
    fps: float
    codec: str
    audio_present: bool
    sha256: str | None = None
    audio_path: str | None = None
    probe_confidence: float = 1.0
    tool_version: str = "1.0"


class MeasurementResult(BaseModel):
    """Measurement stage output stored in the pipeline context."""

    measurements: list[Measurement] = Field(default_factory=list)


class SceneCandidate(BaseModel):
    """Scene segmentation candidate with provenance (detector or fallback)."""

    scene_id: str
    video_id: str
    start: float
    end: float
    summary: str
    keyframes: list[str] = Field(default_factory=list)
    confidence: Confidence
    provenance: Provenance


class FeatureResult(BaseModel):
    """Feature extraction stage output."""

    scenes: list[SceneCandidate] = Field(default_factory=list)
    transcript_segments: list[SpeechSegment] = Field(default_factory=list)
    vision_frames: list[FrameAnalysis] = Field(default_factory=list)
    audio_path: str | None = None
