"""Vision provider implementations: default, fallback, and offline stub."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from typing import Any

from video_evidence_index.models.base import FrameAnalysis, Provenance
from video_evidence_index.providers.base import ProviderUnavailableError, VisionProvider

STUB_VISION_MODEL = "stub"
STUB_VISION_VERSION = "1.0"
STUB_VISION_DESCRIPTION = "visual analysis unavailable"


class OpenCodeVisionProvider(VisionProvider):
    """Default vision provider backed by ``opencode/nemotron-3.5-super-vl-free``."""

    DEFAULT_MODEL = "opencode/nemotron-3.5-super-vl-free"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None) -> None:
        """Configure the underlying multimodal endpoint.

        Args:
            model: Vision model identifier; defaults to the project default.
            base_url: Optional custom endpoint base URL.
            api_key: Optional API key for the multimodal endpoint.
        """
        self.model = model or self.DEFAULT_MODEL
        self.base_url = base_url or os.getenv("OPENCODE_BASE_URL")
        self.api_key = api_key or os.getenv("OPENCODE_API_KEY")

    def analyze_frame(self, frame: bytes) -> FrameAnalysis:
        """Return a structured description of the visual content in ``frame``.

        Args:
            frame: Encoded keyframe image bytes.

        Returns:
            The multimodal frame analysis.

        Raises:
            ProviderUnavailableError: If the endpoint is not configured or unreachable.
        """
        if not self.base_url or not self.api_key:
            raise ProviderUnavailableError(
                "OpenCode vision API is not configured (OPENCODE_BASE_URL/OPENCODE_API_KEY); "
                "cannot analyze frame."
            )
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64.b64encode(frame).decode('utf-8')}",
                            },
                        },
                        {"type": "text", "text": "Describe the visual content of this frame."},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise ProviderUnavailableError(
                f"OpenCode vision API call failed for model {self.model}: {exc}"
            ) from exc
        content = str((body.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        return FrameAnalysis(
            frame_ref=self.model,
            description=content or STUB_VISION_DESCRIPTION,
            confidence=0.5,
            metadata={"source": f"opencode/{self.model}", "response_id": str(body.get("id") or "")},
            provenance=Provenance(model=self.model, version=self.model, stage="vision"),
        )


class QwenVisionProvider(VisionProvider):
    """Fallback vision provider backed by ``Qwen2.5-VL`` (local or hosted)."""

    DEFAULT_MODEL = "Qwen2.5-VL"

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str | None = None, api_key: str | None = None) -> None:
        """Configure the fallback vision model.

        Args:
            model: Fallback vision model identifier.
            base_url: Optional custom endpoint base URL.
            api_key: Optional API key for the multimodal endpoint.
        """
        self.model = model
        self.base_url = base_url or os.getenv("QWEN_BASE_URL")
        self.api_key = api_key or os.getenv("QWEN_API_KEY")

    def analyze_frame(self, frame: bytes) -> FrameAnalysis:
        """Return a structured description of the visual content in ``frame``.

        Args:
            frame: Encoded keyframe image bytes.

        Returns:
            The multimodal frame analysis.

        Raises:
            ProviderUnavailableError: If the endpoint is not configured or unreachable.
        """
        if not self.base_url or not self.api_key:
            raise ProviderUnavailableError(
                "Qwen vision API is not configured (QWEN_BASE_URL/QWEN_API_KEY); cannot analyze frame."
            )
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64.b64encode(frame).decode('utf-8')}",
                            },
                        },
                        {"type": "text", "text": "Describe the visual content of this frame."},
                    ],
                }
            ],
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError) as exc:
            raise ProviderUnavailableError(f"Qwen vision API call failed for model {self.model}: {exc}") from exc
        content = str((body.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        return FrameAnalysis(
            frame_ref=self.model,
            description=content or STUB_VISION_DESCRIPTION,
            confidence=0.5,
            metadata={"source": f"qwen/{self.model}", "response_id": str(body.get("id") or "")},
            provenance=Provenance(model=self.model, version=self.model, stage="vision"),
        )


class StubVisionProvider(VisionProvider):
    """Offline vision stub that abstains instead of hallucinating visual content."""

    STUB_MODEL = STUB_VISION_MODEL
    STUB_VERSION = STUB_VISION_VERSION

    def __init__(self, model: str | None = None) -> None:
        """Configure the stub model identifier.

        Args:
            model: Optional stub model override; defaults to ``stub``.
        """
        self.model = model or self.STUB_MODEL

    def analyze_frame(self, frame: bytes) -> FrameAnalysis:
        """Return a low-confidence abstention for the provided frame.

        Args:
            frame: Encoded keyframe image bytes (unused; content is not analyzed).

        Returns:
            A stub frame analysis marked with low confidence and no invented content.
        """
        return FrameAnalysis(
            frame_ref=f"frame:{len(frame)}",
            description=STUB_VISION_DESCRIPTION,
            confidence=0.0,
            metadata={"reason": "stub_vision_provider"},
            provenance=Provenance(model=self.model, version=self.STUB_VERSION, stage="vision"),
        )


def create_vision_provider(
    name: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> VisionProvider:
    """Create a vision provider by name, degrading to the offline stub when needed.

    Args:
        name: Provider name; ``opencode`` (default), ``qwen``, or ``stub``.
        model: Optional model override.
        base_url: Optional endpoint base URL override.
        api_key: Optional API key override.

    Returns:
        A configured vision provider; the stub is returned for offline/local use.
    """
    provider_name = name or "opencode"
    if provider_name == "qwen":
        return QwenVisionProvider(model=model or QwenVisionProvider.DEFAULT_MODEL, base_url=base_url, api_key=api_key)
    if provider_name in {"stub", "local", "none", "off"}:
        return StubVisionProvider(model=model)
    return OpenCodeVisionProvider(model=model, base_url=base_url, api_key=api_key)
