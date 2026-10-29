"""Deterministic keyframe measurement interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from video_evidence_index.models.base import Measurement


class KeyframeMeasurer(ABC):
    """Interface for deterministic keyframe measurements.

    Saves keyframe references per shot and per salient event so moments can be
    re-inspected from source media.
    """

    @abstractmethod
    def measure(self, video_path: str) -> list[Measurement]:
        """Return deterministic keyframe measurements with exact timestamps.

        Args:
            video_path: Local filesystem path to the source video.

        Returns:
            A list of keyframe measurements carrying saved keyframe references.

        Raises:
            NotImplementedError: Keyframe measurement algorithm is not implemented yet.
        """
        raise NotImplementedError("KeyframeMeasurer is not implemented yet")
