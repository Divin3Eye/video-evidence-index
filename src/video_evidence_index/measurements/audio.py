"""Deterministic audio measurement interface (non-ML heuristics)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from video_evidence_index.models.base import Measurement


class AudioMeasurer(ABC):
    """Interface for deterministic audio measurements.

    Uses loudness (EBU R128/RMS), silence segments, onsets/beats/tempo (librosa),
    and spectral speech-vs-music energy heuristics.
    """

    @abstractmethod
    def measure(self, video_path: str) -> list[Measurement]:
        """Return deterministic audio measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.

        Returns:
            A list of audio measurements with loudness, silence and onset payloads.

        Raises:
            NotImplementedError: Audio measurement algorithm is not implemented yet.
        """
        raise NotImplementedError("AudioMeasurer is not implemented yet")
