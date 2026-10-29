"""ASR provider implementations backed by ``faster-whisper`` and a stub fallback."""

from __future__ import annotations

from video_evidence_index.models.base import SpeechSegment, Transcript, WordTiming
from video_evidence_index.providers.base import ASRProvider, ProviderUnavailableError


class FasterWhisperASR(ASRProvider):
    """Speech-to-text provider backed by ``faster-whisper`` (small/int8 CPU default)."""

    DEFAULT_MODEL_SIZE = "small"
    DEFAULT_COMPUTE_TYPE = "int8"

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL_SIZE,
        device: str = "cpu",
        compute_type: str = DEFAULT_COMPUTE_TYPE,
    ) -> None:
        """Configure the ASR engine.

        Args:
            model_size: faster-whisper model size (default ``small``).
            device: Compute device for the model.
            compute_type: Quantization / compute type (default ``int8`` on CPU).
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    def transcribe(self, audio_path: str, language: str | None = None) -> Transcript:
        """Transcribe ``audio_path`` into timestamped speech segments with word timings.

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

        model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)
        kwargs: dict = {"word_timestamps": True}
        if language:
            kwargs["language"] = language
        segments, _info = model.transcribe(audio_path, **kwargs)
        speech_segments: list[SpeechSegment] = []
        for segment in segments:
            text = str(getattr(segment, "text", "") or "").strip()
            if not text:
                continue
            words: list[WordTiming] = []
            for word in list(getattr(segment, "words", None) or []):
                token = str(getattr(word, "word", "") or "").strip()
                if not token:
                    continue
                words.append(
                    WordTiming(
                        word=token,
                        start=float(getattr(word, "start", 0.0) or 0.0),
                        end=float(getattr(word, "end", 0.0) or 0.0),
                    )
                )
            speech_segments.append(
                SpeechSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    speaker="SPEAKER_00",
                    transcript=text,
                    words=words,
                )
            )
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
    if provider_name in {"stub", "none", "off", "local"}:
        return StubASR()
    if provider_name != "faster_whisper":
        return StubASR()
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return StubASR()
    return FasterWhisperASR(model_size=model_size or FasterWhisperASR.DEFAULT_MODEL_SIZE)
