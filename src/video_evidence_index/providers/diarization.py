"""Speaker diarization provider implementations backed by ``pyannote`` and a stub."""

from __future__ import annotations

from video_evidence_index.models.base import SpeechSegment
from video_evidence_index.providers.base import (
    DiarizationProvider,
    ProviderUnavailableError,
)


class PyannoteDiarization(DiarizationProvider):
    """Speaker diarization provider backed by ``pyannote``."""

    def diarize(self, audio_path: str) -> list[SpeechSegment]:
        """Return speaker-labelled speech segments for ``audio_path``.

        Args:
            audio_path: Path to the audio file to diarize.

        Returns:
            Speaker-labelled speech segments.

        Raises:
            ProviderUnavailableError: If ``pyannote`` is not installed.
            NotImplementedError: If the backend is installed but not yet implemented.
        """
        try:
            import pyannote.audio  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise ProviderUnavailableError("pyannote is not installed; diarization is unavailable.") from exc
        raise NotImplementedError("PyannoteDiarization backend is not implemented yet.")


class StubDiarization(DiarizationProvider):
    """Honest diarization stub: returns no speaker labels without fabricating."""

    def diarize(self, audio_path: str) -> list[SpeechSegment]:
        """Return an empty speaker list for ``audio_path``.

        Args:
            audio_path: Path to the audio file that would have been diarized.

        Returns:
            An empty list of speaker-labelled segments.
        """
        return []


def create_diarization_provider(name: str | None = None) -> DiarizationProvider:
    """Create a diarization provider by name, degrading to the stub when offline.

    Args:
        name: Provider name; ``pyannote`` (default) or ``stub``.

    Returns:
        A configured diarization provider; the stub is returned when unavailable.
    """
    provider_name = name or "pyannote"
    if provider_name == "stub" or provider_name in {"none", "off", "local"}:
        return StubDiarization()
    if provider_name != "pyannote":
        return StubDiarization()
    try:
        import pyannote.audio  # noqa: F401
    except ImportError:
        return StubDiarization()
    return PyannoteDiarization()
