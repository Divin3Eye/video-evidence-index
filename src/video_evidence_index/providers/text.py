"""Text provider implementations for grounded narrative passes."""

from __future__ import annotations

from video_evidence_index.providers.base import ProviderUnavailableError, TextProvider
from video_evidence_index.providers.vision import (
    OPCODE_VISION_TIMEOUT_SECONDS,
    OPENCODE_TEXT_MODEL,
    _run_opencode_cli,
)

STUB_TEXT_MODEL = "stub"


class OpenCodeTextProvider(TextProvider):
    """Text provider backed by the ``opencode`` CLI reasoning model.

    Sends text-only prompts (task plus required JSON schema fields) and returns the
    raw model completion for strict JSON parsing by the interpretation layer.
    """

    DEFAULT_MODEL = OPENCODE_TEXT_MODEL

    def __init__(self, model: str | None = None, timeout_seconds: float = OPCODE_VISION_TIMEOUT_SECONDS) -> None:
        """Configure the OpenCode-backed text provider.

        Args:
            model: Text model identifier; defaults to ``opencode/deepseek-v4.1-flash-free``.
            timeout_seconds: Maximum seconds to wait for the opencode CLI call.
        """
        self.model = model or self.DEFAULT_MODEL
        self.timeout_seconds = float(timeout_seconds)

    def complete(self, prompt: str) -> str:
        """Return the raw text completion for ``prompt``.

        Args:
            prompt: The grounded text-only prompt.

        Returns:
            The raw model completion text.

        Raises:
            ProviderUnavailableError: If the opencode CLI is unavailable.
        """
        return _run_opencode_cli(self.model, prompt, None, timeout_seconds=self.timeout_seconds)


class StubTextProvider(TextProvider):
    """Offline text stub that abstains instead of hallucinating narrative content."""

    STUB_MODEL = STUB_TEXT_MODEL

    def __init__(self, model: str | None = None) -> None:
        """Configure the stub text model identifier.

        Args:
            model: Optional stub model override; defaults to ``stub``.
        """
        self.model = model or self.STUB_MODEL

    def complete(self, prompt: str) -> str:
        """Return an abstaining non-JSON completion for ``prompt``.

        Args:
            prompt: The grounded prompt that would have been sent.

        Returns:
            A placeholder completion that strict JSON parsing rejects.

        Raises:
            ProviderUnavailableError: Always, because no text backend is available.
        """
        raise ProviderUnavailableError("opencode text backend is not available; narrative interpretation abstains.")


def create_text_provider(name: str | None = None, model: str | None = None) -> TextProvider:
    """Create a text provider by name, degrading to the offline stub when needed.

    Args:
        name: Provider name; ``opencode`` (default) or ``stub``.
        model: Optional model override.

    Returns:
        A configured text provider; the stub is returned for offline/local use.
    """
    provider_name = name or "opencode"
    if provider_name in {"stub", "local", "none", "off"}:
        return StubTextProvider(model=model)
    return OpenCodeTextProvider(model=model)


__all__ = [
    "STUB_TEXT_MODEL",
    "OpenCodeTextProvider",
    "StubTextProvider",
    "create_text_provider",
]
