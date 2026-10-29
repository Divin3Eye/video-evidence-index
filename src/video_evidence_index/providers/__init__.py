"""Swappable provider interfaces and stub implementations."""

from video_evidence_index.providers.asr import (
    ASRProvider,
    FasterWhisperASR,
    StubASR,
    create_asr_provider,
)
from video_evidence_index.providers.base import (
    DiarizationProvider,
    ProviderUnavailableError,
    TextProvider,
    VisionProvider,
)
from video_evidence_index.providers.diarization import (
    PyannoteDiarization,
    StubDiarization,
    create_diarization_provider,
)
from video_evidence_index.providers.text import (
    OpenCodeTextProvider,
    StubTextProvider,
    create_text_provider,
)
from video_evidence_index.providers.vision import (
    OpenCodeCliVisionProvider,
    OpenCodeVisionProvider,
    QwenVisionProvider,
    StubVisionProvider,
    create_vision_provider,
)

__all__ = [
    "ASRProvider",
    "DiarizationProvider",
    "FasterWhisperASR",
    "OpenCodeCliVisionProvider",
    "OpenCodeTextProvider",
    "OpenCodeVisionProvider",
    "ProviderUnavailableError",
    "PyannoteDiarization",
    "QwenVisionProvider",
    "StubASR",
    "StubDiarization",
    "StubTextProvider",
    "StubVisionProvider",
    "TextProvider",
    "VisionProvider",
    "create_asr_provider",
    "create_diarization_provider",
    "create_text_provider",
    "create_vision_provider",
]
