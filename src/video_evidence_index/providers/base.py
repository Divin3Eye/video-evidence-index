"""Swappable provider interfaces for vision, speech, and diarization."""

from __future__ import annotations

from abc import ABC, abstractmethod

from video_evidence_index.models.base import FrameAnalysis, SpeechSegment, Transcript


class ProviderUnavailableError(RuntimeError):
    """Raised when a provider backend is not installed or not configured."""


class VisionProvider(ABC):
    """Swappable multimodal vision provider interface.

    Implementations accept frame images and return structured frame analyses used
    by downstream fact extraction. The active provider is selected via configuration
    and must never be hard-coded to a single vendor.
    """

    @abstractmethod
    def analyze_frame(self, frame: bytes) -> FrameAnalysis:
        """Return a structured description of the visual content in ``frame``."""


class ASRProvider(ABC):
    """Speech-to-text provider interface."""

    @abstractmethod
    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """Transcribe ``audio_path`` into timestamped speech segments."""


class DiarizationProvider(ABC):
    """Speaker diarization provider interface."""

    @abstractmethod
    def diarize(self, audio_path: str) -> list[SpeechSegment]:
        """Return speaker-labelled speech segments for ``audio_path``."""
