"""Module entrypoint so the CLI can be run via ``python -m video_evidence_index.cli``."""

from video_evidence_index.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
