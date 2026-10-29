"""Swappable provider interfaces for vision, speech, text and diarization."""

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
        """Return a structured description of the visual content in ``frame``.

        Args:
            frame: Encoded keyframe image bytes.

        Returns:
            The multimodal frame analysis.

        Raises:
            ProviderUnavailableError: If the provider backend is not configured or unreachable.
        """


class TextProvider(ABC):
    """Swappable text-generation provider interface for grounded narrative passes."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return the raw text completion for ``prompt``.

        Args:
            prompt: The grounded prompt carrying task plus required JSON schema fields only.

        Returns:
            The raw model completion text.

        Raises:
            ProviderUnavailableError: If the text backend is not configured or unreachable.
        """


class ASRProvider(ABC):
    """Speech-to-text provider interface."""

    @abstractmethod
    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """Transcribe ``audio_path`` into timestamped speech segments.

        Args:
            audio_path: Path to the audio file to transcribe.
            language: Optional spoken language code.

        Returns:
            The ordered ASR transcript.

        Raises:
            ProviderUnavailableError: If the ASR backend is unavailable.
        """


class DiarizationProvider(ABC):
    """Speaker diarization provider interface."""

    @abstractmethod
    def diarize(self, audio_path: str) -> list[SpeechSegment]:
        """Return speaker-labelled speech segments for ``audio_path``."""


__all__ = [
    "ASRProvider",
    "DiarizationProvider",
    "ProviderUnavailableError",
    "TextProvider",
    "VisionProvider",
]
