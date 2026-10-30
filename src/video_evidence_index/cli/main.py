"""Command line interface for the video evidence index."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from video_evidence_index.edit import (
    DEFAULT_PLANNER_MODEL,
    EditPlanError,
    generate_edit_plan,
)
from video_evidence_index.pipeline.orchestrator import EndToEndOrchestrator


def _jsonable(value: Any) -> Any:
    """Convert pydantic models and nested structures into JSON-serializable data."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def process_video(
    video_path: str,
    out_dir: str = "indexes",
    interpret_enabled: bool | None = None,
) -> dict[str, Any]:
    """Run the end-to-end pipeline for ``video_path`` and persist the index.

    Args:
        video_path: Local filesystem path to the source video.
        out_dir: Root directory for persisted index documents.
        interpret_enabled: Optional explicit override for the interpretation stage; when
            ``None`` the stage reads the ``VEI_INTERPRET`` environment variable (default on).

    Returns:
        A summary containing the final ``status``, the produced ``index`` document,
            the ``stored_path``, the grounding ``interpretation_stats`` and the
            ``understanding_path`` when written.
    """
    context = EndToEndOrchestrator().run(
        video_path,
        context={"out_dir": out_dir, "interpret_enabled": interpret_enabled},
    )
    return {
        "status": str(context.get("status") or "not_ready"),
        "index": context.get("index_document") or {},
        "stored_path": context.get("stored_path"),
        "validation_errors": context.get("validation_errors") or [],
        "interpretations": _jsonable(context.get("interpretations") or []),
        "interpretation_stats": _jsonable(context.get("interpretation_stats") or {}),
        "understanding_path": context.get("understanding_path"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for the video evidence index.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code; ``0`` when the pipeline marked the index ready, ``1`` otherwise.
    """
    parser = argparse.ArgumentParser(
        prog="video-evidence-index",
        description="Timestamp-grounded video evidence indexing pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    process_parser = subparsers.add_parser("process", help="Run the pipeline on a video and store the index.")
    process_parser.add_argument("video_path", help="Path to the source video.")
    process_parser.add_argument("--out", default="indexes", help="Root output directory for index documents.")
    process_parser.add_argument(
        "--no-interpret",
        action="store_true",
        help="Skip the AI interpretation stage (writes empty interpretations for speed benchmarks).",
    )
    edit_parser = subparsers.add_parser("edit", help="Generate a VCE edit plan from a VEI index and music.")
    edit_parser.add_argument("--index", required=True, help="Path to the VEI index JSON.")
    edit_parser.add_argument("--video", required=True, help="Path to the source video.")
    edit_parser.add_argument("--music", required=True, help="Path to the music track.")
    edit_parser.add_argument("--brief", required=True, help="Path to the style brief.")
    edit_parser.add_argument("--schema", required=True, help="Path to the VCE edit-plan JSON schema.")
    edit_parser.add_argument("--out", required=True, help="Destination plan JSON path.")
    edit_parser.add_argument("--duration", required=True, type=float, help="Target edit duration in seconds.")
    edit_parser.add_argument("--beats", default=None, help="Optional precomputed beats JSON sidecar.")
    edit_parser.add_argument("--understanding", default=None, help="Optional understanding markdown path.")
    edit_parser.add_argument("--keyframes-sheet", default=None, help="Optional keyframe contact-sheet image.")
    edit_parser.add_argument(
        "--validate-vce",
        "--vce",
        dest="validate_vce",
        default=None,
        help="Optional path to the vce executable.",
    )
    edit_parser.add_argument(
        "--verify-render",
        action="store_true",
        help="Render with --validate-vce and run the post-render verifier (requires --validate-vce).",
    )
    edit_parser.add_argument(
        "--render-out",
        default=None,
        help="Optional rendered MP4 path (default: plan stem + .mp4).",
    )
    edit_parser.add_argument(
        "--max-repair",
        default=2,
        type=int,
        help="Maximum verifier-driven repair retries (default: 2, capped at 2).",
    )
    edit_parser.add_argument(
        "--model",
        default=DEFAULT_PLANNER_MODEL,
        help=f"Planner model (default: {DEFAULT_PLANNER_MODEL}).",
    )
    edit_parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Use the legacy one-shot plan generator instead of the tool-calling editor agent.",
    )
    args = parser.parse_args(argv)
    if args.command == "edit" and args.verify_render and not args.validate_vce:
        print("edit failed: --verify-render requires --validate-vce", file=sys.stderr)
        return 2
    if args.command == "process":
        result = process_video(args.video_path, out_dir=str(args.out), interpret_enabled=not args.no_interpret)
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "stored_path": result["stored_path"],
                    "index": result["index"],
                    "interpretations": result["interpretations"],
                    "interpretation_stats": result["interpretation_stats"],
                    "understanding_path": result["understanding_path"],
                },
                indent=2,
            )
        )
        return 0 if result["status"] == "ready" else 1
    if args.command == "edit":
        try:
            summary = generate_edit_plan(
                index_path=args.index,
                video_path=args.video,
                music_path=args.music,
                brief_path=args.brief,
                schema_path=args.schema,
                out_path=args.out,
                duration=args.duration,
                beats_path=args.beats,
                understanding_path=args.understanding,
                keyframes_sheet=args.keyframes_sheet,
                validate_vce=args.validate_vce,
                verify_render=args.verify_render,
                render_out=args.render_out,
                max_repair=args.max_repair,
                model=args.model,
                use_agent=not args.no_agent,
            )
        except EditPlanError as exc:
            print(f"edit failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
