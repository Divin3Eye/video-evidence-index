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
    VisionProvider,
)
from video_evidence_index.providers.diarization import (
    PyannoteDiarization,
    StubDiarization,
    create_diarization_provider,
)
from video_evidence_index.providers.vision import (
    OpenCodeVisionProvider,
    QwenVisionProvider,
    StubVisionProvider,
    create_vision_provider,
)

__all__ = [
    "ASRProvider",
    "DiarizationProvider",
    "FasterWhisperASR",
    "OpenCodeVisionProvider",
    "ProviderUnavailableError",
    "PyannoteDiarization",
    "QwenVisionProvider",
    "StubASR",
    "StubDiarization",
    "StubVisionProvider",
    "VisionProvider",
    "create_asr_provider",
    "create_diarization_provider",
    "create_vision_provider",
]
