"""Schema validator for the image input fields: record_id, group_id, pixels, label.

Scope: bounded teaching component (R42-T031) for a Kuzushiji-MNIST-style CNN
input contract. It validates SYNTHETIC 4x4 grayscale records only. Standard
library only; CPU only; offline.

Design rule: the validator NEVER drops or filters records. Every record is
counted in ``Report.n_records`` and every problem is returned as a
``Failure(record_id, field, reason)``.
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
IMAGE_SHAPE = (4, 4)          # (rows, cols) for the synthetic smoke fixture
PIXEL_MIN, PIXEL_MAX = 0, 255
ALLOWED_LABELS = (0, 1)
SPLIT_NAMES = ("train", "validation", "test")

FIXTURE_PATH = Path(__file__).with_name("fixture.json")


@dataclass(frozen=True)
class Failure:
    record_id: str
    field: str
    reason: str

    def as_tuple(self):
        return (self.record_id, self.field, self.reason)


@dataclass
class Report:
    n_records: int
    failures: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.failures

    @property
    def failed_record_ids(self):
        return sorted({f.record_id for f in self.failures})

    def to_dict(self):
        return {
            "n_records": self.n_records,
            "n_failures": len(self.failures),
            "failures": [list(f.as_tuple()) for f in self.failures],
        }


def _is_int(value):
    """True for real ints only (bool is rejected; so are floats like 1.0)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _short(value):
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _check_pixels(rid, pixels, out):
    rows, cols = IMAGE_SHAPE
    if not isinstance(pixels, list):
        out.append(Failure(rid, "pixels",
                           f"must be a list of {rows} rows (got {type(pixels).__name__})"))
        return
    if len(pixels) != rows:
        out.append(Failure(rid, "pixels", f"has {len(pixels)} rows, expected {rows}"))
        return
    for r, row in enumerate(pixels):
        if not isinstance(row, list):
            out.append(Failure(rid, "pixels", f"row {r} is not a list (got {type(row).__name__})"))
            continue
        if len(row) != cols:
            out.append(Failure(rid, "pixels", f"row {r} has {len(row)} columns, expected {cols}"))
            continue
        for c, v in enumerate(row):
            if not _is_int(v):
                out.append(Failure(rid, "pixels",
                                   f"pixels[{r}][{c}] is not an integer (got {type(v).__name__}: {_short(v)})"))
            elif not PIXEL_MIN <= v <= PIXEL_MAX:
                out.append(Failure(rid, "pixels",
                                   f"pixels[{r}][{c}]={v} outside {PIXEL_MIN}..{PIXEL_MAX}"))


def _check_text_id(rid, record, name, out):
    """record_id / group_id must be non-empty strings. Returns the value or None."""
    if name not in record:
        out.append(Failure(rid, name, "missing required field"))
        return None
    value = record[name]
    if not isinstance(value, str):
        out.append(Failure(rid, name, f"must be a string (got {type(value).__name__}: {_short(value)})"))
        return None
    if not value.strip():
        out.append(Failure(rid, name, "must not be empty or whitespace"))
        return None
    return value


def validate_records(records):
    """Validate every record; return a Report. Never drops a record.

    Duplicate record_id: the first occurrence is kept as the reference; each
    later occurrence is reported with the index of the first one.
    """
    failures = []
    first_seen = {}
    for i, record in enumerate(records):
        placeholder = f"<index {i}>"
        if not isinstance(record, dict):
            failures.append(Failure(placeholder, "record",
                                    f"record is not a mapping (got {type(record).__name__})"))
            continue

        rid = placeholder
        raw_id = record.get("record_id")
        if isinstance(raw_id, str) and raw_id.strip():
            rid = raw_id

        id_value = _check_text_id(rid, record, "record_id", failures)
        if id_value is not None:
            if id_value in first_seen:
                failures.append(Failure(rid, "record_id",
                                        f"duplicate record_id (first seen at index {first_seen[id_value]})"))
            else:
                first_seen[id_value] = i

        _check_text_id(rid, record, "group_id", failures)

        if "pixels" not in record:
            failures.append(Failure(rid, "pixels", "missing required field"))
        else:
            _check_pixels(rid, record["pixels"], failures)

        if "label" not in record:
            failures.append(Failure(rid, "label", "missing required field"))
        else:
            label = record["label"]
            if not _is_int(label):
                failures.append(Failure(rid, "label",
                                        f"must be an integer (got {type(label).__name__}: {_short(label)})"))
            elif label not in ALLOWED_LABELS:
                failures.append(Failure(rid, "label", f"{label} not in allowed labels {list(ALLOWED_LABELS)}"))

        for key in record:
            if key not in REQUIRED_FIELDS:
                failures.append(Failure(rid, key, "unexpected field"))
    return Report(n_records=len(records), failures=failures)


def validate_splits(records, splits):
    """Check explicit group-level train/validation/test separation.

    ``splits`` maps split name -> list of group_ids. A group may appear in
    exactly one split, so no group leaks across train/validation/test.
    Returns a list of Failure.
    """
    failures = []
    if set(splits) != set(SPLIT_NAMES):
        failures.append(Failure("<splits>", "splits",
                                f"split names must be exactly {list(SPLIT_NAMES)} (got {sorted(splits)})"))
        return failures
    owner = {}
    for name in SPLIT_NAMES:
        for g in splits[name]:
            if g in owner and owner[g] != name:
                failures.append(Failure("<splits>", "group_id",
                                        f"group {g!r} appears in both {owner[g]} and {name} (leakage)"))
            owner.setdefault(g, name)
    groups_with_records = set()
    for i, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        g, rid = record.get("group_id"), record.get("record_id", f"<index {i}>")
        if not isinstance(g, str):
            continue
        groups_with_records.add(g)
        if g not in owner:
            failures.append(Failure(str(rid), "group_id", f"group {g!r} is not assigned to any split"))
    for name in SPLIT_NAMES:
        if not any(g in groups_with_records for g in splits[name]):
            failures.append(Failure("<splits>", "splits", f"split {name!r} contains no records"))
    return failures


def load_fixture(path=FIXTURE_PATH):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main(argv=None):
    data = load_fixture()
    report = validate_records(data["records"])
    split_failures = validate_splits(data["records"], data["splits"])
    print("SYNTHETIC smoke fixture (pipeline verification only; not Kuzushiji-MNIST)")
    print(f"records: {report.n_records}  schema failures: {len(report.failures)}  split failures: {len(split_failures)}")
    for f in list(report.failures) + split_failures:
        print(f"  FAIL record={f.record_id} field={f.field} reason={f.reason}")
    return 0 if report.ok and not split_failures else 1


if __name__ == "__main__":
    sys.exit(main())
