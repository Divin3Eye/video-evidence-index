"""Stage protocol shared by all pipeline stages."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Stage(ABC):
    """Contract implemented by every pipeline stage.

    Stages consume a pipeline context dictionary and return the updated context.
    """

    @abstractmethod
    def name(self) -> str:
        """Return the unique stage identifier."""

    @abstractmethod
    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """Execute the stage against ``context`` and return the updated context."""
