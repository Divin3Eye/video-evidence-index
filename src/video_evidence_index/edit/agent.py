"""Tool-calling AI editor agent for VCE montage plans.

The agent replaces one-shot plan generation with a bounded tool-calling loop. The host
executes deterministic tools (evidence queries and plan mutations), validates editing
grammar, and returns errors the model can repair. The model only chooses editing
actions; all timestamps come from the measurement/music layer.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from video_evidence_index.edit.planner import (
    build_planner_prompt,
)
from video_evidence_index.edit.tools import EditToolbox
from video_evidence_index.providers.base import TextProvider
from video_evidence_index.utils.jsonutil import extract_json_object, strip_code_fences

DEFAULT_MAX_AGENT_STEPS = 20

TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "get_arcs",
        "args": {"limit": "int (optional, default 50)"},
        "description": "Deterministic protected arcs: setup_start through reaction_end with payoff times. Primary cut anchors.",
    },
    {
        "name": "get_key_moments",
        "args": {"limit": "int (optional, default 50)"},
        "description": "Deterministic individual key-moment payoff peaks and protected windows.",
    },
    {
        "name": "get_kill_events",
        "args": {"limit": "int (optional, default 50)"},
        "description": "Deprecated back-compat wrapper; returns arc-derived key events, not game kill truth.",
    },
    {
        "name": "get_impact_events",
        "args": {"limit": "int (optional, default 50)"},
        "description": "Legacy impact events for back-compat only; not the editor source of truth.",
    },
    {
        "name": "get_beats",
        "args": {},
        "description": "Selected music window, tempo and timeline-relative beats.",
    },
    {
        "name": "next_beat",
        "args": {"t": "timeline seconds", "include_current": "bool (optional)"},
        "description": "Next timeline-relative beat at or after t.",
    },
    {
        "name": "get_motion",
        "args": {"t0": "source seconds", "t1": "source seconds"},
        "description": "Deterministic motion windows overlapping a source range; motion is supporting evidence only.",
    },
    {
        "name": "get_song_sections",
        "args": {},
        "description": "Deterministic song sections (intro/build/drop/breakdown/outro), plus window-relative boundaries.",
    },
    {
        "name": "next_kick_after",
        "args": {"t": "seconds", "relative": "bool (optional; true means timeline-relative)"},
        "description": "Next deterministic kick onset at or after t.",
    },
    {
        "name": "get_energy",
        "args": {"t0": "seconds", "t1": "seconds", "relative": "bool (optional)"},
        "description": "Deterministic RMS energy summary over a song time range.",
    },
    {
        "name": "add_cut",
        "args": {
            "src_in": "source seconds",
            "src_out": "source seconds",
            "at": "timeline seconds",
            "speed": "number (optional)",
            "name": "string (optional)",
        },
        "description": "Add a video cut. Include complete protected arcs; no cut inside an arc; speed <=1.0 inside arcs. Payoffs may shift clip placement to a beat but arcs are never trimmed. The opening clip must be <=1.0x.",
    },
    {
        "name": "add_speed_ramp",
        "args": {
            "t": "timeline payoff seconds",
            "layer_id": "string (optional)",
            "approach": "number (default 1.1)",
            "slow": "number (default 0.5)",
            "recover": "number (default 1.0)",
            "approach_seconds": "number (optional)",
            "slow_seconds": "number (optional)",
        },
        "description": "Add a speed ramp around a payoff. Max speed inside protected arcs is 1.0x; opening clips may not exceed 1.0x.",
    },
    {
        "name": "add_zoom_punch",
        "args": {
            "t": "timeline payoff seconds",
            "amount": "number 1.0-1.15 (optional)",
            "duration": "seconds (optional)",
            "layer_id": "string (optional)",
        },
        "description": "Add a scale pulse on a payoff only.",
    },
    {
        "name": "add_shake",
        "args": {
            "t": "timeline payoff seconds",
            "amplitude": "number (optional)",
            "duration": "seconds (optional)",
            "layer_id": "string (optional)",
        },
        "description": "Add a short transform shake on a payoff only.",
    },
    {
        "name": "add_flash",
        "args": {
            "t": "timeline payoff/drop seconds",
            "duration": "seconds (optional)",
            "opacity": "number <=0.7 (optional)",
        },
        "description": "Add a brief flash on a payoff/drop. A flash must never cover a payoff frame.",
    },
    {
        "name": "set_music_window",
        "args": {
            "start": "song seconds (optional; must equal the analysis window start)",
            "end": "song seconds (optional)",
            "volume": "number 0-1 (optional)",
        },
        "description": "Create/update the music bed using the deterministic analysis window as source_in.",
    },
    {
        "name": "render_preview",
        "args": {"render_path": "string (optional)"},
        "description": "Validate the current plan structure; real rendering is stubbed in this environment.",
    },
    {
        "name": "verify",
        "args": {"render_path": "string (optional)"},
        "description": "Run deterministic verifier metrics on the current plan, or full verify_render when a render path exists.",
    },
    {
        "name": "finalize",
        "args": {},
        "description": "Return the accumulated plan and finish the agent loop.",
    },
)


def build_agent_prompt(
    evidence: Mapping[str, Any],
    brief: str,
    music: Mapping[str, Any],
    schema_text: str,
    schema_mode: str,
    target_duration: float,
    vision_hints: str | None = None,
) -> str:
    """Build the tool-calling editor prompt from deterministic evidence.

    Args:
        evidence: Condensed VEI evidence.
        brief: Human style brief.
        music: Music analysis including optional song understanding.
        schema_text: VCE edit-plan schema text.
        schema_mode: Whether the schema is ``full`` or ``compact``.
        target_duration: Requested edit duration in seconds.
        vision_hints: Optional advisory keyframe hints.

    Returns:
        The full agent system prompt.
    """
    base = build_planner_prompt(
        evidence,
        brief,
        music,
        schema_text,
        schema_mode,
        target_duration,
        vision_hints,
    )
    song = music.get("song")
    sections: Sequence[Any] = []
    drums: Mapping[str, Any] = {}
    if isinstance(song, Mapping):
        raw_sections = song.get("sections")
        if isinstance(raw_sections, Sequence):
            sections = list(raw_sections)
        raw_drums = song.get("drums")
        if isinstance(raw_drums, Mapping):
            drums = raw_drums
    tool_lines = [
        "",
        "TOOL-CALLING EDITOR MODE (this overrides the single-shot instruction above):",
        "You are an AI editor agent. Respond with exactly one JSON object per turn.",
        'To call a tool, return {"tool": "<name>", "args": {...}}.',
        'To finish, return {"final": <full VCE edit plan object>} or call {"tool": "finalize", "args": {}}.',
        "The host returns a JSON result for every tool call. If a result contains an",
        '"error", fix that single action and try again; never ignore a tool error.',
        "Do not invent timestamps or measurement values. Query evidence and music tools, then",
        "use the returned deterministic values. Build the edit by calling add_cut and effect",
        "tools; finalize only after the strongest protected arcs are covered completely.",
        "",
        "AVAILABLE TOOLS (JSON):",
        json.dumps(list(TOOL_SPECS), indent=2, sort_keys=True),
        "",
        "EDITING GRAMMAR ENFORCED BY THE HOST:",
        "1. Align an arc payoff to a beat by shifting the music source_in or clip placement;",
        "   never trim or shorten an arc source range to force a beat.",
        "2. Prefer arcs/key_moments over legacy impact_events for cut decisions.",
        "3. Max speed inside a protected arc is 1.0x; never speed up through the action.",
        "3b. Never cut away mid-arc. Include setup_start through reaction_end in one layer.",
        "4. The first/opening video clip must have speed <= 1.0; prefer 0.85-1.0 and slow into",
        "   the first payoff.",
        "5. Flash must never cover a payoff frame and must be short (<=0.15s, opacity <=0.7).",
        "6. Zoom punch and shake only on payoffs.",
        "7. The music bed source_in starts from the music window; a small shift is allowed for payoff sync.",
        "",
        "SONG SECTIONS (deterministic, absolute song seconds):",
        json.dumps(sections, indent=2, sort_keys=True),
        "",
        "DRUM ONSET COUNTS (deterministic):",
        json.dumps(
            {name: len(values) for name, values in drums.items() if isinstance(values, Sequence)},
            sort_keys=True,
            indent=2,
        ),
        "",
        "Start by querying get_arcs and get_key_moments, then get_song_sections. Align arc",
        "payoffs to beats by shifting clip placement or music source_in; never trim an arc.",
        "Build the plan action by action. Return one JSON object now.",
    ]
    return "\n".join([base, *tool_lines])


class AgentEditPlanner:
    """Run a bounded tool-calling loop to produce an edit plan."""

    def __init__(
        self,
        *,
        evidence: Mapping[str, Any],
        music: Mapping[str, Any],
        video_path: str,
        music_path: str,
        duration: float,
        provider: TextProvider,
        schema_text: str,
        schema_mode: str,
        brief: str,
        vision_hints: str | None = None,
        max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    ) -> None:
        """Configure the tool-calling editor agent.

        Args:
            evidence: Condensed VEI evidence.
            music: Music analysis (including optional ``song`` understanding).
            video_path: Source video path.
            music_path: Music path.
            duration: Requested edit duration in seconds.
            provider: Text provider used for each agent turn.
            schema_text: Serialized VCE schema for the prompt.
            schema_mode: Schema serialization mode (``full``/``compact``).
            brief: Human style brief.
            vision_hints: Optional advisory keyframe hints.
            max_steps: Maximum tool-calling turns before finalizing the accumulated plan.
        """
        self.evidence = evidence
        self.music = music
        self.duration = float(duration)
        self.provider = provider
        self.brief = brief
        self.vision_hints = vision_hints
        self.max_steps = max(1, int(max_steps))
        self.prompt = build_agent_prompt(
            evidence,
            brief,
            music,
            schema_text,
            schema_mode,
            self.duration,
            vision_hints,
        )
        self.toolbox = EditToolbox(
            evidence,
            music,
            video_path=video_path,
            music_path=music_path,
            duration=self.duration,
        )

    def generate(self) -> dict[str, Any]:
        """Run the agent loop and return the final plan.

        Returns:
            A VCE edit-plan object assembled by host tools or supplied by the model.

        Raises:
            RuntimeError: If the model never emits a usable action or plan.
        """
        transcript: list[str] = []
        last_error = "agent produced no usable action"
        for _step in range(self.max_steps):
            request = self.prompt
            if transcript:
                request = "\n".join(
                    [
                        self.prompt,
                        "",
                        "AGENT TRANSCRIPT SO FAR:",
                        *transcript,
                        "",
                        "Return the next single JSON object.",
                    ]
                )
            response = self.provider.complete(request)
            payload = extract_json_object(strip_code_fences(response))
            if payload is None:
                last_error = "response did not contain a JSON object"
                transcript.append("HOST_ERROR: response did not contain a JSON object")
                continue
            final_plan = self._final_plan(payload)
            if final_plan is not None:
                return final_plan
            tool_name = payload.get("tool")
            if not isinstance(tool_name, str) or not tool_name.strip():
                last_error = "response must contain either 'tool' or 'final'"
                transcript.append(
                    "HOST_ERROR: return {'tool': name, 'args': {...}} or {'final': plan}"
                )
                continue
            args = payload.get("args")
            if args is not None and not isinstance(args, Mapping):
                last_error = "tool args must be a JSON object"
                transcript.append("HOST_ERROR: tool 'args' must be a JSON object")
                continue
            result = self.toolbox.dispatch(tool_name.strip(), args or {})
            transcript.append(f"ASSISTANT: {json.dumps(payload, sort_keys=True)}")
            transcript.append(f"TOOL_RESULT {tool_name}: {json.dumps(result, sort_keys=True)}")
            if tool_name.strip() == "finalize" and not result.get("error"):
                plan = result.get("plan")
                if isinstance(plan, Mapping):
                    return dict(plan)
                return self.toolbox.build_plan()
            if "error" in result:
                last_error = f"{tool_name}: {result['error']}"
        if self.toolbox.video_layers:
            return self.toolbox.build_plan()
        raise RuntimeError(f"agent did not produce a plan: {last_error}")

    @staticmethod
    def _final_plan(payload: Mapping[str, Any]) -> dict[str, Any] | None:
        """Return a final plan from a model payload when present.

        Args:
            payload: Parsed model JSON object.

        Returns:
            A plan dictionary, or ``None`` when the payload is an action.
        """
        final = payload.get("final")
        if isinstance(final, Mapping):
            return dict(final)
        plan = payload.get("plan")
        if isinstance(plan, Mapping):
            return dict(plan)
        if "layers" in payload or "schema_version" in payload:
            return dict(payload)
        return None


__all__ = [
    "DEFAULT_MAX_AGENT_STEPS",
    "TOOL_SPECS",
    "AgentEditPlanner",
    "build_agent_prompt",
]
