"""Vision provider implementations: OpenCode CLI, Qwen fallback, and offline stub."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from video_evidence_index.models.base import FrameAnalysis, Provenance
from video_evidence_index.providers.base import ProviderUnavailableError, VisionProvider
from video_evidence_index.utils import jsonutil
from video_evidence_index.utils.jsonutil import VISUAL_PROMPT_VERSION, build_visual_prompt, parse_visual_content

STUB_VISION_MODEL = "stub"
STUB_VISION_VERSION = "1.0"
STUB_VISION_DESCRIPTION = "visual analysis unavailable"

OPENCODE_VISION_MODEL = "opencode/nemotron-3.5-super-vl-free"
OPENCODE_TEXT_MODEL = "opencode/flint-40b-free"
OPCODE_CLI_BIN = "opencode"
OPCODE_VISION_TIMEOUT_SECONDS = 180.0


def _run_opencode_cli(model: str, prompt: str, image_path: str | Path | None) -> str:
    """Run the ``opencode`` CLI for ``model`` and return its stdout text.

    Args:
        model: Model identifier in ``<provider>/<model>`` form.
        prompt: The grounded prompt text.
        image_path: Optional image file to attach; ``None`` sends a text-only prompt.

    Returns:
        The raw stdout completion text.

    Raises:
        ProviderUnavailableError: If the opencode CLI is missing, fails or times out.
    """
    command = ["opencode", "run", "--auto", "--format", "default", "-m", model]
    if image_path is not None:
        # --file attaches the image; -- separates the prompt so it is never parsed as a path.
        command.extend(["--file", str(image_path), "--", prompt])
    else:
        command.extend(["--", prompt])
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=OPCODE_VISION_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ProviderUnavailableError(f"opencode CLI call failed for model {model}: {exc}") from exc
    if completed.returncode != 0:
        raise ProviderUnavailableError(
            f"opencode CLI call failed for model {model}: {completed.stderr.strip() or completed.stdout.strip()}"
        )
    return completed.stdout


class OpenCodeCliVisionProvider(VisionProvider):
    """Default vision provider backed by the ``opencode`` CLI multimodal model.

    Frames are written to a temporary JPEG and analyzed via
    ``opencode run --auto -m opencode/nemotron-3.5-super-vl-free``. The prompt only
    describes the task plus the required strict JSON schema fields; source video
    filenames, paths or content hints are never forwarded.
    """

    DEFAULT_MODEL = OPENCODE_VISION_MODEL

    def __init__(
        self,
        model: str | None = None,
        prompt_version: str = VISUAL_PROMPT_VERSION,
        timeout_seconds: float = OPCODE_VISION_TIMEOUT_SECONDS,
    ) -> None:
        """Configure the OpenCode-backed multimodal vision provider.

        Args:
            model: Vision model identifier; defaults to ``opencode/nemotron-3.5-super-vl-free``.
            prompt_version: Version tag of the strict visual prompt, used for cache keys.
            timeout_seconds: Maximum seconds to wait for the opencode CLI call.
        """
        self.model = model or self.DEFAULT_MODEL
        self.prompt_version = prompt_version or VISUAL_PROMPT_VERSION
        self.timeout_seconds = float(timeout_seconds)

    @property
    def model_version(self) -> str:
        """Return the prompt version tag used for this provider."""
        return self.prompt_version

    def build_prompt(self) -> str:
        """Return the strict visual interpretation prompt.

        Returns:
            The task-only prompt with the required JSON schema fields.
        """
        return build_visual_prompt()

    def analyze_frame(self, frame: bytes) -> FrameAnalysis:
        """Return a structured visual interpretation for ``frame`` via the opencode CLI.

        Args:
            frame: Encoded keyframe image bytes.

        Returns:
            The parsed visual interpretation frame analysis, or a low-confidence abstention
            when the model output cannot be parsed after a single retry.
        """
        frame_hash = hashlib.sha256(frame).hexdigest()
        frame_ref = f"frame:{frame_hash[:12]}"
        content: dict[str, Any] | None = None
        for attempt in (0, 1):
            text = self._complete_frame(frame)
            candidate = parse_visual_content(text)
            if candidate is not None:
                content = candidate
                break
            if attempt == 0:
                time.sleep(2.0)
        if content is None:
            return FrameAnalysis(
                frame_ref=frame_ref,
                description="visual analysis unavailable",
                confidence=0.0,
                metadata={
                    "actions": [],
                    "people": [],
                    "objects": [],
                    "on_screen_text": [],
                    "camera": "unknown",
                    "shot_summary": "",
                    "confidence": 0.0,
                    "reason": "vision_json_invalid",
                },
                provenance=Provenance(model=self.model, version=self.prompt_version, stage="vision"),
            )
        return FrameAnalysis(
            frame_ref=frame_ref,
            description=str(content.get("shot_summary") or "visual analysis unavailable"),
            confidence=float(content.get("confidence") or 0.0),
            metadata={
                "actions": list(content.get("actions") or []),
                "people": list(content.get("people") or []),
                "objects": list(content.get("objects") or []),
                "on_screen_text": list(content.get("on_screen_text") or []),
                "camera": str(content.get("camera") or "unknown"),
                "shot_summary": str(content.get("shot_summary") or ""),
                "confidence": float(content.get("confidence") or 0.0),
                "prompt_version": self.prompt_version,
                "model": self.model,
            },
            provenance=Provenance(model=self.model, version=self.prompt_version, stage="vision"),
        )

    def _complete_frame(self, frame: bytes) -> str:
        """Write ``frame`` to a temporary JPEG and run the opencode CLI vision call.

        Args:
            frame: Encoded keyframe image bytes.

        Returns:
            The raw model completion text.

        Raises:
            ProviderUnavailableError: If the CLI call fails.
        """
        with tempfile.TemporaryDirectory(prefix="vei_frame_") as temp_dir:
            frame_path = Path(temp_dir) / "frame.jpg"
            frame_path.write_bytes(frame)
            return _run_opencode_cli(self.model, self.build_prompt(), frame_path)


class OpenCodeVisionProvider(OpenCodeCliVisionProvider):
    """Backwards-compatible alias for the OpenCode CLI-backed vision provider."""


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
    return OpenCodeCliVisionProvider(model=model)


# Backwards-compatible alias: the CLI-backed implementation replaces the retired HTTP client.
OpenCodeVisionProvider = OpenCodeCliVisionProvider


__all__ = [
    "OpenCodeCliVisionProvider",
    "OpenCodeVisionProvider",
    "OPCODE_CLI_BIN",
    "OPCODE_VISION_TIMEOUT_SECONDS",
    "QwenVisionProvider",
    "STUB_VISION_DESCRIPTION",
    "STUB_VISION_MODEL",
    "STUB_VISION_VERSION",
    "create_vision_provider",
]
