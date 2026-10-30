"""Unit tests for the AI-assisted VCE edit planner."""

from __future__ import annotations

import importlib
import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from video_evidence_index.edit import (
    DEFAULT_PLANNER_MODEL,
    analyze_music,
    condense_index,
    generate_edit_plan,
    rewrite_asset_paths,
    schema_for_prompt,
    select_music_window,
    validate_plan_structure,
)
from video_evidence_index.edit import planner as planner_module
from video_evidence_index.edit import verify as verify_module

LOCK_N_LOAD_PATH = Path("/workspace/vce-test/music/hxi_lock_n_load.mp3")

cli_main_module = importlib.import_module("video_evidence_index.cli.main")


class FakeTextProvider:
    """Deterministic text provider that records prompts and replays responses."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.responses.pop(0)


def _write_tone(path: Path, seconds: float = 30.0, sample_rate: int = 22050) -> Path:
    """Write a mono WAV file with a quiet first half and louder second half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        frames = bytearray()
        for index in range(int(seconds * sample_rate)):
            time_value = index / sample_rate
            amplitude = 0.5 if 15.0 <= time_value < 25.0 else 0.05
            sample = int(amplitude * 32767 * math.sin(2.0 * math.pi * 220.0 * time_value))
            frames.extend(struct.pack("<h", sample))
        handle.writeframes(bytes(frames))
    return path


def _synthetic_index() -> dict[str, Any]:
    """Return a compact synthetic VEI index with deterministic measurements."""
    return {
        "schema_version": "2.0.0",
        "videos": [
            {
                "video_id": "clip01",
                "duration_seconds": 30.0,
                "scenes": [
                    {"scene_id": "scn_000", "start": 0.0, "end": 8.0, "summary": "opening"},
                    {"scene_id": "scn_001", "start": 8.0, "end": 20.0, "summary": "action"},
                ],
                "measurements": [
                    {
                        "measurement_id": "meas_metadata_001",
                        "type": "metadata",
                        "start": 0.0,
                        "end": 30.0,
                        "value": {"width": 1920, "height": 1080, "fps": 30.0, "duration_seconds": 30.0},
                    },
                    {
                        "measurement_id": "meas_shots_001",
                        "type": "shots",
                        "start": 8.0,
                        "end": 8.0,
                        "value": {"kind": "cut", "cut_id": "cut_001", "start": 8.0, "end": 8.0},
                    },
                    {
                        "measurement_id": "meas_shots_002",
                        "type": "shots",
                        "start": 20.0,
                        "end": 21.0,
                        "value": {"kind": "dissolve", "start": 20.0, "end": 21.0},
                    },
                    {
                        "measurement_id": "meas_motion_001",
                        "type": "motion",
                        "start": 8.0,
                        "end": 9.0,
                        "value": {"motion_energy": 9.0, "camera_movement": ["pan"]},
                    },
                    {
                        "measurement_id": "meas_motion_002",
                        "type": "motion",
                        "start": 1.0,
                        "end": 2.0,
                        "value": {"motion_energy": 1.0, "camera_movement": ["static"]},
                    },
                    {
                        "measurement_id": "meas_event_001",
                        "type": "event",
                        "start": 9.0,
                        "end": 9.05,
                        "value": {
                            "kind": "gunshot_impact",
                            "score": 0.9,
                            "confidence": 1.0,
                            "evidence_ids": ["meas_audio_onset_009000"],
                            "sources": {"audio": True, "hud": False, "motion": True},
                        },
                    },
                    {
                        "measurement_id": "meas_event_002",
                        "type": "event",
                        "start": 9.5,
                        "end": 9.55,
                        "value": {
                            "kind": "ace_banner",
                            "score": 0.4,
                            "confidence": 1.0,
                            "evidence_ids": ["meas_hud_banner_009500"],
                            "sources": {"audio": False, "hud": True, "motion": False},
                        },
                    },
                ],
            }
        ],
    }


def test_condense_index_extracts_measurements_and_excerpt() -> None:
    evidence = condense_index(_synthetic_index(), "A" * 5000)
    assert evidence["duration_seconds"] == 30.0
    assert evidence["size"]["aspect_ratio"] == "16:9"
    assert evidence["hard_cuts"] == [8.0]
    assert evidence["transitions"][0]["kind"] == "dissolve"
    assert evidence["top_motion_windows"][0]["motion_energy"] == 9.0
    assert evidence["impact_events"][0] == {"t": 9.0, "kind": "gunshot_impact", "score": 0.9}
    assert evidence["counts"]["impact_events"] == 2
    assert evidence["shot_ranges"][0]["scene_id"] == "scn_000"
    assert len(evidence["understanding_excerpt"]) == 4000


def test_schema_for_prompt_compacts_large_schema() -> None:
    schema = {
        "type": "object",
        "description": "x" * 200,
        "properties": {"a": {"type": "string", "description": "y" * 200}},
    }
    full, full_mode = schema_for_prompt(schema, max_chars=10000)
    compact, compact_mode = schema_for_prompt(schema, max_chars=50)
    assert full_mode == "full"
    assert compact_mode == "compact"
    assert "x" * 200 in full
    assert "x" * 200 not in compact


def test_select_music_window_prefers_high_energy_after_fifteen_seconds() -> None:
    beats = [float(second) for second in range(31)]
    times = [float(second) for second in range(31)]
    energy = [1.0] * 31
    for second in range(17, 23):
        energy[second] = 10.0
    start, end = select_music_window(beats, times, energy, 30.0, 4.0)
    assert start >= 15.0
    assert 17.0 <= start <= 22.0
    assert end - start == pytest.approx(4.0)


@pytest.mark.skipif(not LOCK_N_LOAD_PATH.exists(), reason="Lock n Load fixture is unavailable")
def test_analyze_music_lock_n_load_resolves_half_time_and_prefers_drop() -> None:
    analysis = analyze_music(LOCK_N_LOAD_PATH, 8.0)

    assert analysis["tempo_bpm"] == pytest.approx(129.2, abs=15.0)
    assert analysis["alternate_tempo_bpm"] is not None
    assert max(analysis["tempo_bpm"], analysis["alternate_tempo_bpm"]) / min(
        analysis["tempo_bpm"], analysis["alternate_tempo_bpm"]
    ) == pytest.approx(2.0, abs=0.2)
    assert len(analysis["beats"]) >= 15
    assert len(analysis["subdivision_beats"]) >= len(analysis["beats"])
    assert analysis["beats"] == sorted(analysis["beats"])
    assert analysis["beats"][0] >= 0.0

    window = analysis["window"]
    start = float(window["start"])
    assert window["reason"]
    assert float(window["drop_score"]) > 0.0
    plateau_without_novelty = (
        84.0 <= start <= 88.0
        and float(window["rms_rise"]) < 0.2
        and float(window["onset_novelty"]) < 0.2
    )
    assert not plateau_without_novelty

    song = analysis["song"]
    assert song["tempo_bpm"] == pytest.approx(analysis["tempo_bpm"], abs=1.0)
    assert len(song["bars"]) >= 20
    assert any(section["kind"] == "drop" for section in song["sections"])
    assert song["drums"]["kick"]
    assert song["energy_curve"]


def _video_layer(
    layer_id: str,
    source_in: float,
    source_out: float,
    *,
    speed: float = 1.0,
) -> dict[str, Any]:
    """Build a minimal video layer for structural validation tests.

    Args:
        layer_id: Layer identifier.
        source_in: Source start in seconds.
        source_out: Source end in seconds.
        speed: Layer speed.

    Returns:
        A VCE video layer mapping.
    """
    return {
        "id": layer_id,
        "type": "video",
        "in": 0.0,
        "out": (source_out - source_in) / speed,
        "source_in": source_in,
        "source_out": source_out,
        "speed": speed,
        "z_order": 1,
    }


def _arc(setup_start: float, payoff: float, reaction_end: float) -> dict[str, Any]:
    """Build a minimal deterministic protected arc for structural tests."""
    return {
        "setup_start": setup_start,
        "payoff": payoff,
        "reaction_end": reaction_end,
        "score": 0.9,
    }


def test_validate_plan_structure_rejects_fast_arc_and_missing_arc_coverage() -> None:
    evidence = {
        "arcs": [
            _arc(4.2, 4.9, 5.3),
            _arc(5.7, 6.0, 6.3),
        ]
    }
    plan = {
        "layers": [_video_layer("bad", 4.0, 5.5, speed=2.6)],
    }
    errors = validate_plan_structure(plan, evidence)
    assert any("speed" in error for error in errors)
    assert any("not fully covered" in error for error in errors)


def test_validate_plan_structure_accepts_complete_arcs_with_capped_speed() -> None:
    evidence = {
        "arcs": [
            _arc(4.2, 4.9, 5.3),
            _arc(5.7, 6.0, 6.3),
        ]
    }
    plan = {
        "layers": [
            _video_layer("moment_one", 4.1, 5.4),
            _video_layer("moment_two", 5.6, 6.4),
        ]
    }
    plan["layers"][1]["in"] = 1.3
    plan["layers"][1]["out"] = 2.1
    assert validate_plan_structure(plan, evidence) == []


def test_validate_plan_structure_rejects_fast_opening_clip() -> None:
    evidence = {"arcs": [_arc(4.2, 4.9, 5.3)]}
    plan = {
        "layers": [
            _video_layer("opening", 0.0, 2.0, speed=1.2),
            _video_layer("moment_one", 4.1, 5.4),
        ]
    }
    errors = validate_plan_structure(plan, evidence)
    assert any("opening clip" in error and "<=1.0x" in error for error in errors)


def test_validate_plan_structure_rejects_coverage_hack_layers_outside_duration() -> None:
    evidence = {"arcs": [_arc(4.2, 4.9, 5.3)]}
    hack = _video_layer("cov_all_arcs", 4.1, 5.4)
    hack["name"] = "Coverage hack all arcs"
    hack["in"] = 60.0
    hack["out"] = 200.0
    plan = {"output": {"duration_seconds": 60.0}, "layers": [hack]}

    errors = validate_plan_structure(plan, evidence)
    assert any("/^cov_/" in error for error in errors)
    assert any("coverage hack" in error.lower() for error in errors)
    assert any("outside the edit" in error for error in errors)

    normal = {
        "output": {"duration_seconds": 60.0},
        "layers": [_video_layer("moment_one", 4.1, 5.4)],
    }
    assert validate_plan_structure(normal, evidence) == []


def test_planner_prompt_includes_arcs_and_editing_grammar() -> None:
    prompt = planner_module.build_planner_prompt(
        {
            "size": {"aspect_ratio": "16:9"},
            "arcs": [_arc(3.8, 4.899, 5.4)],
            "key_moments": [
                {
                    "setup_start": 3.8,
                    "payoff": 4.899,
                    "reaction_end": 5.4,
                    "score": 0.9,
                }
            ],
            "impact_events": [{"t": 4.899, "kind": "gunshot_impact", "score": 0.9}],
        },
        "Brief.",
        {
            "window": {"start": 55.0, "end": 63.0, "reason": "rms_rise", "drop_score": 0.7},
            "tempo_bpm": 129.2,
            "alternate_tempo_bpm": 64.6,
            "beats": [0.0, 0.464, 0.929],
            "subdivision_beats": [0.0, 0.232, 0.464],
        },
        "{}",
        "compact",
        8.0,
    )
    assert "PROTECTED ARCS" in prompt
    assert "KEY MOMENTS" in prompt
    assert '"payoff": 4.899' in prompt
    assert "NEVER shorten or trim an arc" in prompt
    assert "Prefer arcs/key_moments over legacy impact_events" in prompt
    assert "never exceed 1.0x inside a protected arc" in prompt
    assert "music layer source_in" in prompt
    assert '"alternate_tempo_bpm": 64.6' in prompt
    assert '"subdivision_beats"' in prompt


def test_rewrite_asset_paths_makes_video_and_music_absolute(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    music = tmp_path / "song.mp3"
    plan = {
        "assets": {"video": "clip.mp4", "music": "song.mp3"},
        "layers": [
            {"type": "video", "id": "base", "path": "../clip.mp4"},
            {"type": "audio", "id": "music", "source": {"path": "song.mp3"}},
        ],
    }
    rewritten = rewrite_asset_paths(plan, video, music)
    assert rewritten["assets"]["video"] == str(video.resolve())
    assert rewritten["assets"]["music"] == str(music.resolve())
    assert rewritten["layers"][0]["path"] == str(video.resolve())
    assert rewritten["layers"][0]["id"] == "base"
    assert rewritten["layers"][1]["source"]["path"] == str(music.resolve())
    assert rewritten["layers"][1]["id"] == "music"


def test_rewrite_asset_paths_maps_path_asset_ids_to_declared_ids(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    music = tmp_path / "song.mp3"
    plan = {
        "assets": [
            {"id": "clip01", "path": "clip.mp4", "kind": "video"},
            {"id": "music01", "path": "song.mp3", "kind": "audio"},
            {"id": "still01", "path": "still.png", "kind": "image"},
        ],
        "layers": [
            {"type": "video", "id": "a", "asset_id": "clip.mp4"},
            {"type": "audio", "id": "b", "asset_id": str(music.resolve())},
            {"type": "image", "id": "c", "asset_id": "still.png"},
            {"type": "video", "id": "d", "asset_id": str(video.resolve())},
        ],
    }
    rewritten = rewrite_asset_paths(plan, video, music)
    assert [asset["path"] for asset in rewritten["assets"]] == [
        str(video.resolve()),
        str(music.resolve()),
        "still.png",
    ]
    assert [layer["asset_id"] for layer in rewritten["layers"]] == [
        "clip01",
        "music01",
        "still01",
        "clip01",
    ]


def test_run_vce_validation_uses_render_plan_path_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan_path = tmp_path / "plan.json"
    captured: dict[str, Any] = {}

    def _fake_run(command: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["command"] = command
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr(planner_module.subprocess, "run", _fake_run)
    ok, output = planner_module._run_vce_validation("/usr/bin/vce", plan_path)
    assert ok is True
    assert output == "ok"
    assert captured["command"] == ["/usr/bin/vce", "render", str(plan_path), "--validate-only"]


def test_planner_prompt_requires_effect_params_and_asset_ids() -> None:
    prompt = planner_module.build_planner_prompt(
        {"size": {"aspect_ratio": "16:9"}},
        "Brief.",
        {"window": {}, "tempo_bpm": 120.0, "beats": []},
        "{}",
        "compact",
        8.0,
    )
    assert 'asset_id" MUST be the exact id string' in prompt
    assert '"exposure", "contrast" and "saturation"' in prompt
    assert '"chromatic_aberration" effect params MUST include numeric "amount"' in prompt


def test_generate_edit_plan_writes_plan_and_beats_sidecar(tmp_path: Path) -> None:
    audio = _write_tone(tmp_path / "song.wav")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake video")
    index_path = tmp_path / "clip.json"
    index_path.write_text(json.dumps(_synthetic_index()), encoding="utf-8")
    brief_path = tmp_path / "brief.md"
    brief_path.write_text("Fast, aggressive montage.", encoding="utf-8")
    schema_path = tmp_path / "edit_plan.schema.json"
    schema_path.write_text(json.dumps({"type": "object", "required": ["schema_version"]}), encoding="utf-8")
    beats_path = tmp_path / "beats.json"
    beats_path.write_text(json.dumps({"beats": [float(second) for second in range(31)]}), encoding="utf-8")
    out_path = tmp_path / "plan.json"
    provider = FakeTextProvider(
        [
            "```json\n"
            + json.dumps(
                {
                    "schema_version": "0.1.0",
                    "assets": {"video": "clip.mp4", "music": "song.wav"},
                    "layers": [{"id": "base", "video": "clip.mp4"}, {"id": "music", "music": "song.wav"}],
                }
            )
            + "\n```"
        ]
    )

    summary = generate_edit_plan(
        index_path=index_path,
        video_path=video,
        music_path=audio,
        brief_path=brief_path,
        schema_path=schema_path,
        out_path=out_path,
        duration=4.0,
        beats_path=beats_path,
        provider=provider,
    )

    assert summary["out"] == str(out_path)
    assert summary["duration"] == 4.0
    assert summary["n_layers"] == 2
    assert summary["model"] == DEFAULT_PLANNER_MODEL
    assert summary["music_window"]["start"] >= 15.0
    assert out_path.exists()
    assert out_path.with_name("plan.beats.json").exists()
    plan = json.loads(out_path.read_text(encoding="utf-8"))
    assert plan["assets"]["video"] == str(video.resolve())
    assert plan["assets"]["music"] == str(audio.resolve())
    prompt = provider.prompts[0]
    assert "Fast, aggressive montage." in prompt
    assert '"schema_version"' in prompt
    assert 'Set "schema_version" to exactly "0.1.0"' in prompt
    assert "MUSIC WINDOW AND BEATS" in prompt
    assert "RETURN ONLY" not in prompt
    assert "Return ONLY one JSON object" in prompt


def test_generate_edit_plan_repairs_once_after_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _write_tone(tmp_path / "song.wav")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake video")
    index_path = tmp_path / "clip.json"
    index_path.write_text(json.dumps(_synthetic_index()), encoding="utf-8")
    brief_path = tmp_path / "brief.md"
    brief_path.write_text("Brief.", encoding="utf-8")
    schema_path = tmp_path / "edit_plan.schema.json"
    schema_path.write_text(json.dumps({"type": "object"}), encoding="utf-8")
    beats_path = tmp_path / "beats.json"
    beats_path.write_text(json.dumps({"beats": [float(second) for second in range(31)]}), encoding="utf-8")
    out_path = tmp_path / "plan.json"
    provider = FakeTextProvider(
        [
            json.dumps({"schema_version": "0.1.0", "layers": []}),
            json.dumps({"schema_version": "0.1.0", "layers": [{"id": "fixed"}]}),
        ]
    )
    results = iter([(False, "missing field"), (True, "")])
    calls: list[Path] = []

    def _fake_validate(_binary: str | Path, plan_path: str | Path) -> tuple[bool, str]:
        calls.append(Path(plan_path))
        return next(results)

    monkeypatch.setattr(planner_module, "_run_vce_validation", _fake_validate)
    summary = generate_edit_plan(
        index_path=index_path,
        video_path=video,
        music_path=audio,
        brief_path=brief_path,
        schema_path=schema_path,
        out_path=out_path,
        duration=4.0,
        beats_path=beats_path,
        validate_vce="vce",
        provider=provider,
    )

    assert summary["n_layers"] == 1
    assert len(calls) == 2
    assert "failed VCE validation" in provider.prompts[1]
    assert json.loads(out_path.read_text(encoding="utf-8"))["layers"][0]["id"] == "fixed"


def test_generate_edit_plan_repairs_once_after_verifier_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio = _write_tone(tmp_path / "song.wav")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"fake video")
    index_path = tmp_path / "clip.json"
    index_path.write_text(json.dumps(_synthetic_index()), encoding="utf-8")
    brief_path = tmp_path / "brief.md"
    brief_path.write_text("Brief.", encoding="utf-8")
    schema_path = tmp_path / "edit_plan.schema.json"
    schema_path.write_text(json.dumps({"type": "object"}), encoding="utf-8")
    beats_path = tmp_path / "beats.json"
    beats_path.write_text(json.dumps({"beats": [float(second) for second in range(31)]}), encoding="utf-8")
    out_path = tmp_path / "plan.json"
    render_path = tmp_path / "render.mp4"
    base_layer = {
        "id": "hit",
        "type": "video",
        "in": 0.0,
        "out": 4.0,
        "source_in": 4.5,
        "source_out": 9.0,
        "speed": 1.0,
        "z_order": 1,
    }
    provider = FakeTextProvider(
        [
            json.dumps({"schema_version": "0.1.0", "layers": [base_layer]}),
            json.dumps({"schema_version": "0.1.0", "layers": [{**base_layer, "speed": 0.9}]}),
        ]
    )
    verify_calls: list[tuple[Path, Path]] = []
    reports = iter(
        [
            {"passed": False, "report": str(tmp_path / "render.verify.json"), "metrics": {}},
            {"passed": True, "report": str(tmp_path / "render.verify.json"), "metrics": {}},
        ]
    )

    def _fake_validate(_binary: str | Path, _plan_path: str | Path) -> tuple[bool, str]:
        return True, ""

    def _fake_render(
        _binary: str | Path, _plan_path: str | Path, output_path: str | Path
    ) -> tuple[bool, str]:
        Path(output_path).write_bytes(b"fake render")
        return True, ""

    def _fake_verify(
        plan_path: str | Path,
        render: str | Path,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        verify_calls.append((Path(plan_path), Path(render)))
        return next(reports)

    monkeypatch.setattr(planner_module, "_run_vce_validation", _fake_validate)
    monkeypatch.setattr(planner_module, "_run_vce_render", _fake_render)
    monkeypatch.setattr(verify_module, "verify_render", _fake_verify)
    summary = generate_edit_plan(
        index_path=index_path,
        video_path=video,
        music_path=audio,
        brief_path=brief_path,
        schema_path=schema_path,
        out_path=out_path,
        duration=4.0,
        beats_path=beats_path,
        validate_vce="vce",
        verify_render=True,
        render_out=render_path,
        provider=provider,
    )

    assert len(verify_calls) == 2
    assert "failed post-render verification" in provider.prompts[1]
    assert summary["render"] == str(render_path)
    assert summary["verification"]["passed"] is True


def test_cli_edit_uses_default_planner_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_generate(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"out": "x", "duration": 1.0, "n_layers": 0, "music_window": {}, "model": kwargs["model"]}

    monkeypatch.setattr(cli_main_module, "generate_edit_plan", _fake_generate)
    code = cli_main_module.main(
        [
            "edit",
            "--index",
            str(tmp_path / "i.json"),
            "--video",
            str(tmp_path / "v.mp4"),
            "--music",
            str(tmp_path / "m.mp3"),
            "--brief",
            str(tmp_path / "b.md"),
            "--schema",
            str(tmp_path / "s.json"),
            "--out",
            str(tmp_path / "p.json"),
            "--duration",
            "8",
        ]
    )
    assert code == 0
    assert captured["model"] == DEFAULT_PLANNER_MODEL
    assert captured["duration"] == 8.0
    assert captured["use_agent"] is True


def test_cli_edit_no_agent_uses_one_shot_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    def _fake_generate(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"out": "x", "duration": 1.0, "n_layers": 0, "music_window": {}, "model": kwargs["model"]}

    monkeypatch.setattr(cli_main_module, "generate_edit_plan", _fake_generate)
    code = cli_main_module.main(
        [
            "edit",
            "--index",
            str(tmp_path / "i.json"),
            "--video",
            str(tmp_path / "v.mp4"),
            "--music",
            str(tmp_path / "m.mp3"),
            "--brief",
            str(tmp_path / "b.md"),
            "--schema",
            str(tmp_path / "s.json"),
            "--out",
            str(tmp_path / "p.json"),
            "--duration",
            "8",
            "--no-agent",
        ]
    )
    assert code == 0
    assert captured["use_agent"] is False
