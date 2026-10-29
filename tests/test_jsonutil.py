"""Unit tests for interpretation JSON parse helpers."""

from video_evidence_index.utils.jsonutil import (
    extract_json_object,
    parse_visual_content,
    strip_code_fences,
    visual_abstention_content,
)


def test_strip_code_fences() -> None:
    assert strip_code_fences("```json\n{\"a\": 1}\n```").strip().startswith("{")


def test_extract_json_object() -> None:
    assert extract_json_object('noise {"actions": []} trailing') is not None


def test_parse_visual_content_valid() -> None:
    raw = (
        '{"actions":["walk"],"people":[],"objects":["box"],'
        '"on_screen_text":[],"camera":"static","shot_summary":"a person walks","confidence":0.7}'
    )
    parsed = parse_visual_content(raw)
    assert parsed is not None
    assert parsed["shot_summary"]


def test_parse_visual_content_invalid() -> None:
    assert parse_visual_content("not json") is None
    assert parse_visual_content('{"actions":[]}') is None


def test_visual_abstention() -> None:
    content = visual_abstention_content()
    assert float(content["confidence"]) == 0.0
