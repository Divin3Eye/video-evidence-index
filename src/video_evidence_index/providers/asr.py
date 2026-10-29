"""ASR provider implementations backed by ``faster-whisper`` and a stub fallback."""

from __future__ import annotations

from video_evidence_index.models.base import SpeechSegment, Transcript
from video_evidence_index.providers.base import ASRProvider, ProviderUnavailableError


class FasterWhisperASR(ASRProvider):
    """Speech-to-text provider backed by ``faster-whisper``."""

    DEFAULT_MODEL_SIZE = "base"

    def __init__(self, model_size: str = DEFAULT_MODEL_SIZE, device: str = "cpu") -> None:
        """Configure the ASR engine.

        Args:
            model_size: faster-whisper model size (e.g. ``base``, ``small``).
            device: Compute device for the model.
        """
        self.model_size = model_size
        self.device = device

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """Transcribe ``audio_path`` into timestamped speech segments.

        Args:
            audio_path: Path to the audio file to transcribe.
            language: Optional spoken language code.

        Returns:
            The ordered ASR transcript.

        Raises:
            ProviderUnavailableError: If the ``faster-whisper`` backend is not installed.
        """
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on optional install
            raise ProviderUnavailableError("faster-whisper is not installed; ASR is unavailable.") from exc

        model = WhisperModel(self.model_size, device=self.device)
        segments, _info = model.transcribe(audio_path)
        speech_segments = [
            SpeechSegment(
                start=float(segment.start),
                end=float(segment.start) + float(segment.duration),
                speaker="SPEAKER_00",
                transcript=str(getattr(segment, "text", "") or "").strip(),
            )
            for segment in segments
            if str(getattr(segment, "text", "") or "").strip()
        ]
        return Transcript(segments=speech_segments)


class StubASR(ASRProvider):
    """Honest ASR stub: returns an empty transcript without inventing speech."""

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """Return an empty transcript.

        Args:
            audio_path: Path to the audio file that would have been transcribed.
            language: Optional spoken language code.

        Returns:
            An empty transcript with no segments; no speech is fabricated.
        """
        return Transcript(segments=[])


def create_asr_provider(name: str | None = None, model_size: str | None = None) -> ASRProvider:
    """Create an ASR provider by name, degrading to the stub when offline.

    Args:
        name: Provider name; ``faster_whisper`` (default) or ``stub``.
        model_size: Optional faster-whisper model size override.

    Returns:
        A configured ASR provider; the stub is returned when the backend is missing.
    """
    provider_name = name or "faster_whisper"
    if provider_name == "stub" or provider_name in {"none", "off", "local"}:
        return StubASR()
    if provider_name != "faster_whisper":
        return StubASR()
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return StubASR()
    return FasterWhisperASR(model_size=model_size or FasterWhisperASR.DEFAULT_MODEL_SIZE)
