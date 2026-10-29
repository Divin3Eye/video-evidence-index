"""Validation stage: validate the produced index against the strict JSON schema."""

from __future__ import annotations

from typing import Any

from video_evidence_index.errors import IndexValidationError
from video_evidence_index.models.base import VideoIndex
from video_evidence_index.pipeline.stages.base import Stage
from video_evidence_index.schema import validate_index


class ValidationStage(Stage):
    """Validate the produced index document and mark readiness."""

    def name(self) -> str:
        """Return the validation stage identifier."""
        return "validate"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Validate the fused index against ``schemas/video_evidence_index.json``.

        Args:
            context: Pipeline context carrying the produced ``index``.

        Returns:
            The updated pipeline context with validation flags and status.

        Raises:
            IndexValidationError: If no index document is available for validation.
        """
        index = context.get("index")
        if not isinstance(index, VideoIndex):
            raise IndexValidationError("ValidationStage requires a produced VideoIndex in context['index'].")
        document = index.model_dump(mode="json", exclude_none=True)
        errors = validate_index(document)
        context["index_document"] = document
        context["validation_errors"] = errors
        context["index_valid"] = len(errors) == 0
        context["status"] = "ready" if not errors else "invalid"
        return context
