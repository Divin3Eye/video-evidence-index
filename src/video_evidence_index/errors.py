"""Shared exception types for the video evidence index pipeline."""

from __future__ import annotations


class PipelineError(RuntimeError):
    """Base error raised when a pipeline stage fails."""


class IngestError(PipelineError):
    """Raised when source video ingestion or probing fails."""


class FeatureError(PipelineError):
    """Raised when feature extraction fails."""


class MeasurementError(PipelineError):
    """Raised when the deterministic measurement layer fails."""


class FusionError(PipelineError):
    """Raised when evidence fusion fails."""


class IndexValidationError(PipelineError):
    """Raised when a produced index fails validation."""


class StorageError(PipelineError):
    """Raised when index persistence fails."""


class InterpretationError(PipelineError):
    """Raised when the AI interpretation layer fails or is misconfigured."""