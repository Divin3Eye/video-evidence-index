"""Strict JSON schema loading and validation for the video evidence index."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "video_evidence_index.json"
EXAMPLE_PATH = Path(__file__).resolve().parents[2] / "schemas" / "examples" / "minimal_index.json"


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON document from ``path``.

    Args:
        path: File path of the JSON document.

    Returns:
        The parsed JSON document.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        json.JSONDecodeError: If ``path`` does not contain valid JSON.
    """
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_schema() -> dict[str, Any]:
    """Load the strict video evidence index JSON schema.

    Returns:
        The parsed JSON schema document.

    Raises:
        jsonschema.exceptions.SchemaError: If the schema is not a valid draft 2020-12 schema.
    """
    schema = _load_json(SCHEMA_PATH)
    Draft202012Validator.check_schema(schema)
    return schema


def load_example() -> dict[str, Any]:
    """Load the minimal example fixture for the video evidence index.

    Returns:
        The parsed example index document.
    """
    return _load_json(EXAMPLE_PATH)


def validate_document(
    document: dict[str, Any],
    schema: dict[str, Any],
) -> list[ValidationError]:
    """Validate ``document`` against ``schema``.

    Args:
        document: The video evidence index document to validate.
        schema: The JSON schema to validate against.

    Returns:
        A sorted list of validation errors; empty when the document is valid.

    Raises:
        jsonschema.exceptions.SchemaError: If ``schema`` is not a valid draft 2020-12 schema.
    """
    validator = Draft202012Validator(schema)
    errors = list(validator.iter_errors(document))
    return sorted(errors, key=lambda error: list(error.absolute_path))


def validate_index(
    document: dict[str, Any],
    schema: dict[str, Any] | None = None,
) -> list[ValidationError]:
    """Validate a video evidence index document against the strict schema.

    Args:
        document: The video evidence index document to validate.
        schema: Optional schema override; defaults to the project strict schema.

    Returns:
        A sorted list of validation errors; empty when the document is valid.
    """
    return validate_document(document, schema if schema is not None else load_schema())
