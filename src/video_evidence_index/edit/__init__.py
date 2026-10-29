"""AI-assisted VCE edit-plan generation built on the VEI measurement layer."""

from video_evidence_index.edit.planner import (
    DEFAULT_PLANNER_MODEL,
    MAX_SPEED_ON_IMPACT,
    EditPlanError,
    EditPlanParseError,
    EditPlanValidationError,
    analyze_music,
    build_planner_prompt,
    condense_index,
    generate_edit_plan,
    load_beats,
    parse_plan_text,
    rewrite_asset_paths,
    schema_for_prompt,
    select_music_window,
    select_music_window_details,
    validate_plan_structure,
    write_beats_sidecar,
)
from video_evidence_index.edit.verify import VerificationError, verify_render

__all__ = [
    "DEFAULT_PLANNER_MODEL",
    "MAX_SPEED_ON_IMPACT",
    "EditPlanError",
    "EditPlanParseError",
    "EditPlanValidationError",
    "VerificationError",
    "analyze_music",
    "build_planner_prompt",
    "condense_index",
    "generate_edit_plan",
    "load_beats",
    "parse_plan_text",
    "rewrite_asset_paths",
    "schema_for_prompt",
    "select_music_window",
    "select_music_window_details",
    "validate_plan_structure",
    "verify_render",
    "write_beats_sidecar",
]
