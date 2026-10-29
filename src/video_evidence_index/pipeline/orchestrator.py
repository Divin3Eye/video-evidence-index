"""Pipeline orchestrator implementations for the video evidence index."""

from __future__ import annotations

import tempfile
from abc import abstractmethod
from typing import Any, ClassVar

from video_evidence_index.pipeline.stages.base import Stage
from video_evidence_index.pipeline.stages.features import FeatureExtractionStage
from video_evidence_index.pipeline.stages.fusion import FusionStage
from video_evidence_index.pipeline.stages.ingest import IngestStage
from video_evidence_index.pipeline.stages.measure import MeasurementStage
from video_evidence_index.pipeline.stages.interpret import InterpretStage
from video_evidence_index.pipeline.stages.store import StoreStage
from video_evidence_index.pipeline.stages.validate import ValidationStage


class PipelineOrchestrator:
    """Coordinates execution of the pipeline stages.

    The orchestrator owns stage ordering and context flow between stages.

    Concrete implementations should iterate :attr:`STAGE_ORDER` and delegate each
    stage to the matching stage implementation.
    """

    STAGE_ORDER: ClassVar[tuple[str, ...]] = (
        "ingest",
        "measure",
        "features",
        "fusion",
        "interpret",
        "validate",
        "store",
    )

    @abstractmethod
    def run(
        self,
        video_path: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all pipeline stages for the video at ``video_path``.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional initial context handed to the first stage.

        Returns:
            Final pipeline context produced by the last stage.

        Raises:
            NotImplementedError: If the concrete orchestrator is a stub.
        """
        raise NotImplementedError("PipelineOrchestrator base class must be subclassed.")


class EndToEndOrchestrator(PipelineOrchestrator):
    """Runs the full end-to-end stage sequence for a single source video."""

    def __init__(self) -> None:
        """Initialize the concrete stage registry."""
        self._stages: dict[str, Stage] = {
            "ingest": IngestStage(),
            "measure": MeasurementStage(),
            "features": FeatureExtractionStage(),
            "fusion": FusionStage(),
            "interpret": InterpretStage(),
            "validate": ValidationStage(),
            "store": StoreStage(),
        }

    def run(
        self,
        video_path: str,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run all pipeline stages for the video at ``video_path``.

        Args:
            video_path: Local filesystem path to the source video.
            context: Optional initial context handed to the first stage.

        Returns:
            Final pipeline context produced by the last stage, including the
            final ``status`` (``ready``, ``invalid`` or ``not_ready``).
        """
        ctx: dict[str, Any] = dict(context) if context is not None else {}
        ctx["video_path"] = video_path
        ctx.setdefault("artifacts_dir", tempfile.mkdtemp(prefix="vei_artifacts_"))
        ctx.setdefault("out_dir", "indexes")
        for stage_name in self.STAGE_ORDER:
            stage = self._stages[stage_name]
            ctx = stage.run(ctx)
        if ctx.get("index_valid") is True and ctx.get("stored_path") is not None:
            ctx["status"] = "ready"
        return ctx
