"""Tests for the tool-calling edit agent and host editing tools."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from video_evidence_index.edit.agent import AgentEditPlanner, build_agent_prompt
from video_evidence_index.edit.tools import EditToolbox, ToolError


class FakeTextProvider:
    """Deterministic text provider that records prompts and replays responses."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def _evidence() -> dict[str, Any]:
    return {
        "video_id": "clip01",
        "duration_seconds": 10.0,
        "fps": 30.0,
        "size": {"width": 640, "height": 360, "aspect_ratio": "16:9"},
        "impact_events": [
            {"t": 1.0, "kind": "gunshot_impact", "score": 0.95},
            {"t": 2.0, "kind": "kill_feed", "score": 0.9},
            {"t": 3.0, "kind": "ace_banner", "score": 0.4},
        ],
        "top_motion_windows": [
            {"start": 0.5, "end": 1.5, "motion_energy": 4.0},
        ],
    }


def _music() -> dict[str, Any]:
    return {
        "window": {"start": 0.0, "end": 4.0, "reason": "drop"},
        "tempo_bpm": 120.0,
        "beats": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        "subdivision_beats": [0.0, 0.25, 0.5, 0.75],
        "song": {
            "tempo_bpm": 120.0,
            "sections": [
                {"kind": "intro", "start": 0.0, "end": 2.5, "energy": 0.1},
                {"kind": "drop", "start": 2.5, "end": 4.0, "energy": 1.0},
            ],
            "drums": {"kick": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]},
            "energy_curve": [{"t": 0.0, "rms": 0.1}, {"t": 2.5, "rms": 0.8}],
        },
    }


def _toolbox(tmp_path: Path) -> EditToolbox:
    return EditToolbox(
        _evidence(),
        _music(),
        video_path=tmp_path / "clip.mp4",
        music_path=tmp_path / "song.wav",
        duration=4.0,
    )


def test_toolbox_builds_beat_synced_plan_and_rejects_fast_opening(tmp_path: Path) -> None:
    toolbox = _toolbox(tmp_path)
    rejected = toolbox.dispatch(
        "add_cut",
        {"src_in": 0.1, "src_out": 0.8, "at": 0.0, "speed": 1.2},
    )
    assert "opening clip speed" in rejected["error"]

    assert toolbox.dispatch(
        "add_cut",
        {"src_in": 0.1, "src_out": 0.8, "at": 0.0, "speed": 0.9},
    )["ok"]
    assert toolbox.dispatch(
        "add_cut",
        {"src_in": 0.8, "src_out": 1.2, "at": 0.8},
    )["ok"]
    assert toolbox.dispatch(
        "add_cut",
        {"src_in": 1.8, "src_out": 2.2, "at": 1.8},
    )["ok"]
    assert toolbox.dispatch("set_music_window", {"start": 0.0, "end": 4.0})["ok"]

    plan = toolbox.build_plan()
    assert plan["schema_version"] == "0.1.0"
    assert len(toolbox.video_layers) == 3
    assert plan["vei"]["video_id"] == "clip01"
    assert any(layer["id"] == "music_bed" for layer in plan["layers"])

    report = toolbox.dispatch("verify", {})
    assert report["passed"] is True
    assert report["metrics"]["max_speed_on_impact"] <= 1.3
    assert report["metrics"]["impact_coverage"] >= 2


def test_toolbox_flash_never_covers_a_kill_frame(tmp_path: Path) -> None:
    toolbox = _toolbox(tmp_path)
    assert toolbox.dispatch(
        "add_cut",
        {"src_in": 0.8, "src_out": 1.2, "at": 0.8},
    )["ok"]
    rejected = toolbox.dispatch("add_flash", {"t": 1.0})
    assert "cover a payoff frame" in rejected["error"]


def test_agent_executes_tools_and_finalizes_plan(tmp_path: Path) -> None:
    provider = FakeTextProvider(
        [
            json.dumps({"tool": "get_kill_events", "args": {"limit": 5}}),
            json.dumps(
                {
                    "tool": "add_cut",
                    "args": {"src_in": 0.1, "src_out": 0.8, "at": 0.0, "speed": 0.9},
                }
            ),
            json.dumps(
                {"tool": "add_cut", "args": {"src_in": 0.8, "src_out": 1.2, "at": 0.8}}
            ),
            json.dumps(
                {"tool": "add_cut", "args": {"src_in": 1.8, "src_out": 2.2, "at": 1.8}}
            ),
            json.dumps({"tool": "set_music_window", "args": {"start": 0.0}}),
            json.dumps({"tool": "finalize", "args": {}}),
        ]
    )
    agent = AgentEditPlanner(
        evidence=_evidence(),
        music=_music(),
        video_path=str(tmp_path / "clip.mp4"),
        music_path=str(tmp_path / "song.wav"),
        duration=4.0,
        provider=provider,
        schema_text="{}",
        schema_mode="compact",
        brief="Fast, aggressive montage.",
    )
    plan = agent.generate()

    assert len([layer for layer in plan["layers"] if layer["type"] == "video"]) == 3
    assert any(layer["id"] == "music_bed" for layer in plan["layers"])
    assert "TOOL-CALLING EDITOR MODE" in provider.prompts[0]
    assert "Fast, aggressive montage." in provider.prompts[0]
    assert "TOOL_RESULT get_kill_events" in provider.prompts[1]


def test_agent_surfaces_tool_errors_for_repair(tmp_path: Path) -> None:
    provider = FakeTextProvider(
        [
            json.dumps(
                {
                    "tool": "add_cut",
                    "args": {"src_in": 0.1, "src_out": 0.8, "at": 0.0, "speed": 1.2},
                }
            ),
            json.dumps({"final": {"schema_version": "0.1.0", "layers": []}}),
        ]
    )
    agent = AgentEditPlanner(
        evidence=_evidence(),
        music=_music(),
        video_path=str(tmp_path / "clip.mp4"),
        music_path=str(tmp_path / "song.wav"),
        duration=4.0,
        provider=provider,
        schema_text="{}",
        schema_mode="compact",
        brief="Brief.",
    )
    plan = agent.generate()

    assert plan == {"schema_version": "0.1.0", "layers": []}
    assert "opening clip speed" in provider.prompts[1]


def test_agent_prompt_contains_existing_planner_contract(tmp_path: Path) -> None:
    prompt = build_agent_prompt(
        _evidence(),
        "Fast, aggressive montage.",
        _music(),
        "{}",
        "compact",
        4.0,
    )
    assert '"schema_version"' in prompt
    assert 'Set "schema_version" to exactly "0.1.0"' in prompt
    assert "MUSIC WINDOW AND BEATS" in prompt
    assert "The first/opening video clip must have speed <= 1.0" in prompt
    assert "ace_banner" in prompt


def _arc_evidence() -> dict[str, Any]:
    evidence = _evidence()
    evidence["arcs"] = [
        {
            "setup_start": 2.0,
            "payoff": 3.0,
            "reaction_end": 3.4,
            "payoffs": [3.0],
            "score": 0.9,
        }
    ]
    evidence["key_moments"] = [
        {
            "setup_start": 2.0,
            "payoff": 3.0,
            "reaction_end": 3.4,
            "score": 0.9,
        }
    ]
    return evidence


def _arc_toolbox(tmp_path: Path) -> EditToolbox:
    return EditToolbox(
        _arc_evidence(),
        _music(),
        video_path=tmp_path / "clip.mp4",
        music_path=tmp_path / "song.wav",
        duration=4.0,
    )


def test_toolbox_exposes_arcs_and_rejects_cut_inside_arc(tmp_path: Path) -> None:
    toolbox = _arc_toolbox(tmp_path)
    arcs = toolbox.dispatch("get_arcs", {})
    assert arcs["count"] == 1
    assert arcs["arcs"][0]["payoff"] == 3.0
    assert toolbox.dispatch(
        "add_cut",
        {"src_in": 0.1, "src_out": 0.8, "at": 0.0},
    )["ok"]
    rejected = toolbox.dispatch(
        "add_cut",
        {"src_in": 2.5, "src_out": 3.5, "at": 0.7},
    )
    assert "split protected arc" in rejected["error"]


def test_toolbox_shifts_arc_payoff_to_beat_without_trimming(tmp_path: Path) -> None:
    toolbox = _arc_toolbox(tmp_path)
    result = toolbox.dispatch(
        "add_cut",
        {"src_in": 1.9, "src_out": 3.5, "at": 1.0, "speed": 1.0},
    )
    assert result["ok"]
    assert result["beat_sync"]["beat_sync"] == "shifted_clip"
    assert result["layer"]["source_in"] == 1.9
    assert result["layer"]["source_out"] == 3.5
    assert result["layer"]["in"] == 0.9
    report = toolbox.dispatch("verify", {})
    assert report["metrics"]["arcs_complete"] is True
    assert report["metrics"]["no_cuts_inside_arcs"] is True


def test_toolbox_refuses_coverage_hack_layers(tmp_path: Path) -> None:
    toolbox = _toolbox(tmp_path)
    toolbox.layers.append(
        {
            "id": "cov_all_arcs",
            "name": "Coverage hack all arcs",
            "type": "video",
            "asset_id": "clip01",
            "in": 60.0,
            "out": 200.0,
            "z_order": 10,
            "source_in": 0.1,
            "source_out": 0.8,
            "speed": 1.0,
        }
    )
    with pytest.raises(ToolError, match=r"/\^cov_/"):
        toolbox.build_plan()

    rejected = toolbox.dispatch(
        "add_cut",
        {"src_in": 0.1, "src_out": 0.8, "at": 0.0, "name": "coverage hack"},
    )
    assert "coverage hack" in rejected["error"]
