"""Store stage: persist validated video evidence indexes to local JSON."""

from __future__ import annotations

from typing import Any

from video_evidence_index.errors import StorageError
from video_evidence_index.models.base import VideoIndex
from video_evidence_index.pipeline.stages.base import Stage
from video_evidence_index.storage import LocalIndexStore


class StoreStage(Stage):
    """Persist the validated index to the local filesystem store."""

    def name(self) -> str:
        """Return the store stage identifier."""
        return "store"

    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Write the validated index document to ``<out_dir>/indexes/<video_id>.json``.

        Args:
            context: Pipeline context carrying the validated index and status.

        Returns:
            The updated pipeline context with the stored path and final status.

        Raises:
            StorageError: If the index is valid but persistence fails.
        """
        if context.get("status") != "ready" or context.get("index_valid") is not True:
            context["status"] = "not_ready"
            context["stored_path"] = None
            return context
        index = context.get("index")
        if not isinstance(index, VideoIndex):
            raise StorageError("StoreStage requires a validated VideoIndex in context['index'].")
        if not index.videos:
            raise StorageError("StoreStage refused to store an index without videos.")
        video_id = index.videos[0].video_id
        document = index.model_dump(mode="json", exclude_none=True)
        index_store = LocalIndexStore()
        stored_path = index_store.save_index(video_id, document, str(context.get("out_dir") or "indexes"))
        context["stored_path"] = str(stored_path)
        context["status"] = "ready"
        return context
