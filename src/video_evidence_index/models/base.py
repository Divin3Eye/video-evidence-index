"""Pydantic data models for the video evidence index."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Provenance(BaseModel):
    """Model or tooling provenance for a piece of evidence."""

    model_config = ConfigDict(extra="forbid")

    model: str
    version: str
    provider: str | None = None
    stage: str | None = None


class Confidence(BaseModel):
    """Confidence score for a piece of evidence; must be between 0 and 1."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    rationale: str | None = None


class DeterministicProvenance(BaseModel):
    """Provenance for a deterministic, non-AI measurement algorithm."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["deterministic"]
    algorithm: str
    version: str
    params: dict[str, Any]


class WordTiming(BaseModel):
    """A single spoken word with its source-media timing."""

    model_config = ConfigDict(extra="forbid")

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class TranscriptSegment(BaseModel):
    """ASR transcript segment aligned to source media, optionally with word timings."""

    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    speaker: str
    text: str
    words: list[WordTiming] = Field(default_factory=list)


class VisualDescription(BaseModel):
    """Multimodal visual description of a moment: actions, people, objects, camera."""

    model_config = ConfigDict(extra="forbid")

    description: str
    actions: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    camera: str = "unknown"
    on_screen_text: list[str] = Field(default_factory=list)


class NarrativeBeat(BaseModel):
    """A higher-level narrative beat within a scene."""

    model_config = ConfigDict(extra="forbid")

    description: str
    start: float | None = None
    end: float | None = None


class StyleFingerprint(BaseModel):
    """Higher-level style fingerprint of a scene."""

    model_config = ConfigDict(extra="forbid")

    genre: str | None = None
    mood: str | None = None
    color_palette: list[str] = Field(default_factory=list)
    camera_movement: list[str] = Field(default_factory=list)


MeasurementType = Literal[
    "shots",
    "motion",
    "appearance",
    "saliency",
    "audio",
    "event",
    "moment",
    "arc",
    "metadata",
    "keyframe",
]
"""Deterministic measurement kinds produced by the foundational measurement layer."""


class Measurement(BaseModel):
    """A deterministic, non-AI measurement with exact source timestamps."""

    model_config = ConfigDict(extra="forbid")

    measurement_id: str
    video_id: str
    type: MeasurementType
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    value: dict[str, Any] = Field(default_factory=dict)
    scene_id: str | None = None
    shot_id: str | None = None
    moment_id: str | None = None
    confidence: Confidence
    provenance: DeterministicProvenance
    exact: bool = True


InterpretationType = Literal[
    "transcript",
    "visual",
    "summary",
    "entity",
    "narrative",
    "style",
    "other",
]
"""AI interpretation kinds grounded on deterministic measurements."""


class Interpretation(BaseModel):
    """An AI/semantic interpretation grounded on one or more deterministic measurements."""

    model_config = ConfigDict(extra="forbid")

    interpretation_id: str
    video_id: str
    type: InterpretationType
    moment_id: str | None = None
    measurement_ids: list[str] = Field(min_length=1)
    content: dict[str, Any] = Field(default_factory=dict)
    start: float | None = None
    end: float | None = None
    confidence: Confidence | None = None
    provenance: Provenance | None = None


class Moment(BaseModel):
    """A grounded evidence moment within a scene; must be timestamp-grounded."""

    model_config = ConfigDict(extra="forbid")

    moment_id: str
    video_id: str
    scene_id: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    transcript: TranscriptSegment
    visual: VisualDescription
    keyframes: list[str] = Field(min_length=1)
    embedding_ids: list[str] = Field(default_factory=list)
    measurement_ids: list[str] = Field(default_factory=list)
    interpretation_ids: list[str] = Field(default_factory=list)
    confidence: Confidence
    provenance: Provenance


class Scene(BaseModel):
    """A detected scene (shot) within a video and its derived content plus moments."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str
    video_id: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    summary: str
    moments: list[Moment] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    narrative_beats: list[NarrativeBeat] = Field(default_factory=list)
    style_fingerprint: StyleFingerprint | None = None
    confidence: Confidence
    provenance: Provenance


class Video(BaseModel):
    """A registered source video, its deterministic measurements, scenes and moments."""

    model_config = ConfigDict(extra="forbid")

    video_id: str = Field(pattern="^[A-Za-z0-9][A-Za-z0-9._-]*$")
    uri: str
    sha256: str | None = None
    duration_seconds: float | None = None
    confidence: Confidence
    provenance: Provenance
    scenes: list[Scene] = Field(default_factory=list)
    measurements: list[Measurement]
    interpretations: list[Interpretation] = Field(default_factory=list)


class GroundingStats(BaseModel):
    """Aggregated grounding outcomes for the AI interpretation layer.

    Counts accepted, downgraded and rejected interpretations plus abstentions so the
    pipeline can audit how often AI content was trusted, softened or discarded.
    """

    model_config = ConfigDict(extra="forbid")

    accepted: int = 0
    downgraded: int = 0
    rejected: int = 0
    abstentions: int = 0


class GroundingDecision(BaseModel):
    """Outcome of grounding a single AI interpretation on deterministic measurements."""

    model_config = ConfigDict(extra="forbid")

    status: str = "accepted"
    reason: str | None = None
    interpretation_id: str | None = None
    measurement_ids: list[str] = Field(default_factory=list)
    content: dict[str, Any] = Field(default_factory=dict)
    confidence: float | None = None
    start: float | None = None
    end: float | None = None


class VideoIndex(BaseModel):
    """Top-level timestamp-grounded video evidence index document."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0.0"] = "2.0.0"
    videos: list[Video] = Field(default_factory=list)


class VideoAsset(BaseModel):
    """A registered source video file."""

    video_id: str
    uri: str
    mime_type: str | None = None
    size_bytes: int | None = None
    sha256: str | None = None


class FrameAnalysis(BaseModel):
    """Multimodal description of a single extracted frame."""

    frame_ref: str
    description: str
    confidence: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance | None = None


class SpeechSegment(BaseModel):
    """Timestamped speech segment with optional speaker label and word timings."""

    start: float
    end: float
    speaker: str | None = None
    transcript: str = ""
    words: list[WordTiming] = Field(default_factory=list)


class Transcript(BaseModel):
    """Ordered ASR output."""

    segments: list[SpeechSegment] = Field(default_factory=list)


class EvidenceFact(BaseModel):
    """A claim extracted from video evidence, always timestamp-grounded."""

    fact_id: str
    claim: str
    start: float
    end: float
    confidence: float = 0.0
    source_ref: str = ""
