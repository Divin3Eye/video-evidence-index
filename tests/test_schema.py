"""Schema validation tests for the video evidence index."""

from video_evidence_index.schema import load_example, load_schema, validate_document


def test_schema_example_valid() -> None:
    """The committed minimal example fixture must validate against the strict schema."""
    schema = load_schema()
    example = load_example()
    errors = validate_document(example, schema)
    assert errors == []
