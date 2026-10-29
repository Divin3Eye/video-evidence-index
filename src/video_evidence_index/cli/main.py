"""Command line interface for the video evidence index."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from typing import Any

from video_evidence_index.pipeline.orchestrator import EndToEndOrchestrator


def process_video(video_path: str, out_dir: str = "indexes") -> dict[str, Any]:
    """Run the end-to-end pipeline for ``video_path`` and persist the index.

    Args:
        video_path: Local filesystem path to the source video.
        out_dir: Root directory for persisted index documents.

    Returns:
        A summary containing the final ``status``, the produced ``index`` document
        and the ``stored_path`` when an index was written.
    """
    orchestrator = EndToEndOrchestrator()
    context = orchestrator.run(video_path, context={"out_dir": out_dir})
    return {
        "status": str(context.get("status") or "not_ready"),
        "index": context.get("index_document") or {},
        "stored_path": context.get("stored_path"),
        "validation_errors": context.get("validation_errors") or [],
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
    args = parser.parse_args(argv)
    if args.command == "process":
        result = process_video(args.video_path, out_dir=str(args.out))
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "stored_path": result["stored_path"],
                    "index": result["index"],
                },
                indent=2,
            )
        )
        return 0 if result["status"] == "ready" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
