"""R42-T032: Leakage-free deterministic split manifest for CIFAR-10 ablation fixture.

Generates and validates deterministic train/validation/test manifests while
preserving group/user/time isolation and rejecting overlapping IDs or groups.
Uses Python standard library only; CPU-only and offline.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

SEED = 42
SPLIT_NAMES = ("train", "validation", "test")
REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")


class LeakageError(ValueError):
    """Raised when record IDs, group IDs, or chronological order leak across splits."""


def load_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic JSON fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_input_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    if not records:
        raise ValueError("records must be non-empty.")
    by_id: dict[str, Mapping[str, Any]] = {}
    for idx, rec in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise ValueError(f"Record at index {idx} is missing required field '{field}'.")
        rid = rec["record_id"]
        gid = rec["group_id"]
        if not isinstance(rid, str) or not rid.strip():
            raise ValueError(f"Record at index {idx} has invalid record_id {rid!r}.")
        if not isinstance(gid, str) or not gid.strip():
            raise ValueError(f"Record '{rid}' has invalid group_id {gid!r}.")
        if rid in by_id:
            raise LeakageError(f"Duplicate record_id '{rid}' detected in input records.")
        pixels = rec["pixels"]
        if (
            not isinstance(pixels, list)
            or len(pixels) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in pixels)
        ):
            raise ValueError(f"Record '{rid}' must contain 4x4 pixels.")
        label = rec["label"]
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Record '{rid}' has invalid label {label!r}; expected 0 or 1.")
        by_id[rid] = rec
    return by_id


def _build_manifest_payload(
    splits: Mapping[str, Sequence[str]],
    records_by_id: Mapping[str, Mapping[str, Any]],
    *,
    seed: int,
    strategy: str,
) -> dict[str, Any]:
    split_groups = {
        name: sorted({records_by_id[rid]["group_id"] for rid in splits[name]})
        for name in SPLIT_NAMES
    }
    manifest = {
        "seed": seed,
        "strategy": strategy,
        "synthetic_fixture": True,
        "splits": {name: list(splits[name]) for name in SPLIT_NAMES},
        "groups": split_groups,
    }
    validate_manifest(manifest, list(records_by_id.values()), check_chronological=(strategy == "chronological"))
    return manifest


def build_split_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build a deterministic group-isolated train/validation/test split manifest."""
    by_id = _validate_input_records(records)

    grouped: dict[str, list[str]] = {}
    for rid in sorted(by_id):
        gid = by_id[rid]["group_id"]
        grouped.setdefault(gid, []).append(rid)

    group_ids = sorted(grouped)
    if len(group_ids) < 3:
        raise ValueError("Need at least 3 distinct group_ids to populate train/validation/test splits.")

    rng = random.Random(seed)
    rng.shuffle(group_ids)

    # Distribute groups evenly across train, validation, test while keeping each group intact.
    buckets: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for idx, gid in enumerate(group_ids):
        target_split = SPLIT_NAMES[idx % len(SPLIT_NAMES)]
        buckets[target_split].extend(grouped[gid])

    for name in SPLIT_NAMES:
        buckets[name].sort()

    return _build_manifest_payload(buckets, by_id, seed=seed, strategy="group_isolated")


def build_chronological_manifest(
    records: Sequence[Mapping[str, Any]],
    *,
    train_count: int = 2,
    validation_count: int = 2,
    test_count: int = 2,
) -> dict[str, Any]:
    """Build a chronological split manifest when records include numeric/ISO timestamps."""
    by_id = _validate_input_records(records)
    for rid, rec in by_id.items():
        if "timestamp" not in rec:
            raise ValueError(f"Record '{rid}' is missing 'timestamp' required for chronological split.")
    if train_count <= 0 or validation_count <= 0 or test_count <= 0:
        raise ValueError("All split counts must be positive.")
    if train_count + validation_count + test_count != len(records):
        raise ValueError("Split counts must sum to total number of records.")

    ordered = sorted(records, key=lambda r: (r["timestamp"], r["record_id"]))
    train_recs = ordered[:train_count]
    val_recs = ordered[train_count : train_count + validation_count]
    test_recs = ordered[train_count + validation_count :]

    # Reject timestamp ties across split boundaries to keep ordering strictly chronological.
    if train_recs[-1]["timestamp"] >= val_recs[0]["timestamp"]:
        raise LeakageError("Chronological boundary violation between train and validation timestamps.")
    if val_recs[-1]["timestamp"] >= test_recs[0]["timestamp"]:
        raise LeakageError("Chronological boundary violation between validation and test timestamps.")

    buckets = {
        "train": [r["record_id"] for r in train_recs],
        "validation": [r["record_id"] for r in val_recs],
        "test": [r["record_id"] for r in test_recs],
    }
    return _build_manifest_payload(buckets, by_id, seed=SEED, strategy="chronological")


def validate_manifest(
    manifest: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    check_chronological: bool = False,
) -> None:
    """Validate that a split manifest has zero record, group, or chronological leakage."""
    by_id = _validate_input_records(records)
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping):
        raise ValueError("Manifest must contain a 'splits' mapping.")

    seen_records: dict[str, str] = {}
    seen_groups: dict[str, str] = {}

    for split_name in SPLIT_NAMES:
        ids = splits.get(split_name)
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)) or not ids:
            raise ValueError(f"Split '{split_name}' must be a non-empty sequence of record_ids.")
        for rid in ids:
            if rid not in by_id:
                raise ValueError(f"Manifest references unknown record_id '{rid}' in '{split_name}'.")
            if rid in seen_records:
                raise LeakageError(
                    f"Record '{rid}' appears in both '{seen_records[rid]}' and '{split_name}'."
                )
            seen_records[rid] = split_name

            gid = by_id[rid]["group_id"]
            if gid in seen_groups and seen_groups[gid] != split_name:
                raise LeakageError(
                    f"Group '{gid}' leaks across splits '{seen_groups[gid]}' and '{split_name}'."
                )
            seen_groups[gid] = split_name

    if len(seen_records) != len(by_id):
        missing = sorted(set(by_id) - set(seen_records))
        raise ValueError(f"Manifest omitted records: {missing}")

    if check_chronological:
        train_ts = [by_id[rid]["timestamp"] for rid in splits["train"]]
        val_ts = [by_id[rid]["timestamp"] for rid in splits["validation"]]
        test_ts = [by_id[rid]["timestamp"] for rid in splits["test"]]
        if max(train_ts) >= min(val_ts) or max(val_ts) >= min(test_ts):
            raise LeakageError("Time-series split is not strictly chronological.")


def write_manifest(manifest: Mapping[str, Any], output_path: Path) -> None:
    """Persist the split manifest deterministically as JSON."""
    output_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
