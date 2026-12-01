"""R42-T031: Schema validator for the Kuzushiji-MNIST synthetic smoke contract.

Validates records containing (record_id, group_id, pixels, label) and reports
every failure with (record_id, field, reason) without silently dropping records.
Uses Python standard library only; CPU-only and offline.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SEED = 42
REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
ALLOWED_LABELS = (0, 1)


@dataclass(frozen=True)
class ValidationFailure:
    """Single field-level schema violation for a specific record."""

    record_index: int
    record_id: str
    field: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_index": self.record_index,
            "record_id": self.record_id,
            "field": self.field,
            "reason": self.reason,
        }


class SchemaValidationError(ValueError):
    """Raised when strict validation fails for one or more records."""

    def __init__(self, failures: Sequence[ValidationFailure]) -> None:
        self.failures = list(failures)
        summary = "; ".join(
            f"[{f.record_id}] {f.field}: {f.reason}" for f in self.failures
        )
        super().__init__(f"Schema validation failed ({len(self.failures)} issue(s)): {summary}")


def _is_non_bool_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_pixel_value(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return 0 <= value <= 255
    if isinstance(value, float):
        return math.isfinite(value) and 0.0 <= value <= 255.0
    return False


def _extract_record_id_label(record: Any, index: int) -> str:
    if isinstance(record, Mapping):
        raw = record.get("record_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return f"<missing_id@{index}>"


def _validate_non_empty_id(
    record: Mapping[str, Any],
    field: str,
    index: int,
    record_label: str,
    failures: list[ValidationFailure],
) -> str | None:
    if field not in record:
        failures.append(
            ValidationFailure(index, record_label, field, f"Missing required field '{field}'.")
        )
        return None
    val = record[field]
    if not isinstance(val, str) or not val.strip():
        failures.append(
            ValidationFailure(
                index,
                record_label,
                field,
                f"Field '{field}' must be a non-empty string, got {type(val).__name__}.",
            )
        )
        return None
    return val.strip()


def _validate_pixels(
    record: Mapping[str, Any],
    index: int,
    record_label: str,
    failures: list[ValidationFailure],
) -> None:
    if "pixels" not in record:
        failures.append(
            ValidationFailure(index, record_label, "pixels", "Missing required field 'pixels'.")
        )
        return
    pixels = record["pixels"]
    if not isinstance(pixels, list) or len(pixels) != IMAGE_HEIGHT:
        actual = len(pixels) if isinstance(pixels, list) else type(pixels).__name__
        failures.append(
            ValidationFailure(
                index,
                record_label,
                "pixels",
                f"Expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} 2D list, got rows={actual}.",
            )
        )
        return
    for row_idx, row in enumerate(pixels):
        if not isinstance(row, list) or len(row) != IMAGE_WIDTH:
            actual_cols = len(row) if isinstance(row, list) else type(row).__name__
            failures.append(
                ValidationFailure(
                    index,
                    record_label,
                    "pixels",
                    f"Row {row_idx} must have length {IMAGE_WIDTH}, got {actual_cols}.",
                )
            )
            return
        for col_idx, cell in enumerate(row):
            if not _is_valid_pixel_value(cell):
                failures.append(
                    ValidationFailure(
                        index,
                        record_label,
                        "pixels",
                        f"Invalid pixel at ({row_idx}, {col_idx}): {cell!r}; expected numeric value in [0, 255].",
                    )
                )
                return


def _validate_label(
    record: Mapping[str, Any],
    index: int,
    record_label: str,
    failures: list[ValidationFailure],
) -> None:
    if "label" not in record:
        failures.append(
            ValidationFailure(index, record_label, "label", "Missing required field 'label'.")
        )
        return
    label = record["label"]
    if not _is_non_bool_int(label) or label not in ALLOWED_LABELS:
        failures.append(
            ValidationFailure(
                index,
                record_label,
                "label",
                f"Label must be integer in {ALLOWED_LABELS}, got {label!r} ({type(label).__name__}).",
            )
        )


def validate_records(records: Sequence[Any], *, raise_on_error: bool = False) -> list[ValidationFailure]:
    """Validate all records without silently dropping any record.

    Returns a list of ValidationFailure objects across every record and field.
    If raise_on_error=True and failures exist, raises SchemaValidationError.
    """
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of mapping objects.")

    failures: list[ValidationFailure] = []
    seen_ids: dict[str, int] = {}

    for index, record in enumerate(records):
        record_label = _extract_record_id_label(record, index)
        if not isinstance(record, Mapping):
            failures.append(
                ValidationFailure(
                    index,
                    record_label,
                    "<record>",
                    f"Expected mapping record, got {type(record).__name__}.",
                )
            )
            continue

        rid = _validate_non_empty_id(record, "record_id", index, record_label, failures)
        if rid is not None:
            if rid in seen_ids:
                failures.append(
                    ValidationFailure(
                        index,
                        rid,
                        "record_id",
                        f"Duplicate record_id '{rid}' (first seen at index {seen_ids[rid]}).",
                    )
                )
            else:
                seen_ids[rid] = index

        _validate_non_empty_id(record, "group_id", index, record_label, failures)
        _validate_pixels(record, index, record_label, failures)
        _validate_label(record, index, record_label, failures)

    if raise_on_error and failures:
        raise SchemaValidationError(failures)
    return failures


def load_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic JSON fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def split_records_explicit(
    records: Sequence[Mapping[str, Any]],
    split_ids: Mapping[str, Sequence[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Partition validated records into explicit train/validation/test splits.

    Verifies that every split has disjoint record_ids and disjoint group_ids.
    """
    validate_records(records, raise_on_error=True)
    by_id = {r["record_id"]: dict(r) for r in records}

    splits: dict[str, list[dict[str, Any]]] = {}
    seen_record_ids: set[str] = set()
    group_owner: dict[str, str] = {}

    for split_name in ("train", "validation", "test"):
        ids = list(split_ids.get(split_name, ()))
        bucket: list[dict[str, Any]] = []
        for rid in ids:
            if rid not in by_id:
                raise ValueError(f"Split '{split_name}' references unknown record_id '{rid}'.")
            if rid in seen_record_ids:
                raise ValueError(f"Record '{rid}' assigned to multiple splits.")
            rec = by_id[rid]
            gid = rec["group_id"]
            if gid in group_owner and group_owner[gid] != split_name:
                raise ValueError(
                    f"Group '{gid}' spans splits '{group_owner[gid]}' and '{split_name}'."
                )
            group_owner[gid] = split_name
            seen_record_ids.add(rid)
            bucket.append(rec)
        splits[split_name] = bucket

    if len(seen_record_ids) != len(by_id):
        missing = sorted(set(by_id) - seen_record_ids)
        raise ValueError(f"Unassigned records in split manifest: {missing}")
    return splits


def summarize_validation(records: Sequence[Any]) -> dict[str, Any]:
    """Return a structured, deterministic validation summary for pipeline reporting."""
    failures = validate_records(records, raise_on_error=False)
    return {
        "seed": SEED,
        "synthetic_fixture": True,
        "total_records_inspected": len(records),
        "failure_count": len(failures),
        "is_valid": len(failures) == 0,
        "failures": [f.to_dict() for f in failures],
    }
