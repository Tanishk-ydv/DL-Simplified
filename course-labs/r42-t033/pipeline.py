"""R42-T033: Minimal majority-class baseline for Fashion-MNIST image contract.

Fits strictly on training records and evaluates on disjoint validation/test
records without making real-dataset accuracy claims.
Uses Python standard library only; CPU-only and offline.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

SEED = 42
REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")


class BaselineContractError(ValueError):
    """Raised on invalid input contracts, unfitted use, or split contamination."""


def load_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic JSON fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_records(records: Sequence[Mapping[str, Any]], *, require_label: bool = True) -> None:
    if not records:
        raise BaselineContractError("records must be non-empty.")
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        for field in ("record_id", "group_id", "pixels"):
            if field not in rec:
                raise BaselineContractError(f"Record at index {idx} missing '{field}'.")
        rid = rec["record_id"]
        gid = rec["group_id"]
        if not isinstance(rid, str) or not rid.strip():
            raise BaselineContractError(f"Invalid record_id at index {idx}: {rid!r}.")
        if not isinstance(gid, str) or not gid.strip():
            raise BaselineContractError(f"Invalid group_id for '{rid}': {gid!r}.")
        if rid in seen_ids:
            raise BaselineContractError(f"Duplicate record_id '{rid}'.")
        seen_ids.add(rid)

        pixels = rec["pixels"]
        if (
            not isinstance(pixels, list)
            or len(pixels) != 4
            or any(not isinstance(row, list) or len(row) != 4 for row in pixels)
        ):
            raise BaselineContractError(f"Record '{rid}' pixels must be 4x4.")

        if require_label:
            if "label" not in rec:
                raise BaselineContractError(f"Record '{rid}' missing 'label'.")
            label = rec["label"]
            if isinstance(label, bool) or label not in (0, 1):
                raise BaselineContractError(f"Record '{rid}' has invalid label {label!r}.")


def split_fixture_records(fixture: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Extract explicit, disjoint train/validation/test record lists from the fixture."""
    records = fixture["records"]
    _validate_records(records, require_label=True)
    by_id = {r["record_id"]: dict(r) for r in records}
    split_map = fixture["splits"]

    splits: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    seen_groups: dict[str, str] = {}
    for split_name in ("train", "validation", "test"):
        bucket: list[dict[str, Any]] = []
        for rid in split_map[split_name]:
            if rid in seen_ids:
                raise BaselineContractError(f"Record '{rid}' duplicated across splits.")
            rec = by_id[rid]
            gid = rec["group_id"]
            if gid in seen_groups and seen_groups[gid] != split_name:
                raise BaselineContractError(f"Group '{gid}' leaks across splits.")
            seen_ids.add(rid)
            seen_groups[gid] = split_name
            bucket.append(rec)
        splits[split_name] = bucket
    return splits


class MajorityClassBaseline:
    """Simplest honest baseline for binary image classification: training majority class."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed
        self._majority_class: int | None = None
        self._class_counts: dict[int, int] = {}
        self._train_record_ids: frozenset[str] = frozenset()
        self._train_group_ids: frozenset[str] = frozenset()

    @property
    def is_fitted(self) -> bool:
        return self._majority_class is not None

    @property
    def majority_class(self) -> int:
        if self._majority_class is None:
            raise BaselineContractError("Baseline must be fitted before accessing majority_class.")
        return self._majority_class

    def fit(self, train_records: Sequence[Mapping[str, Any]]) -> "MajorityClassBaseline":
        """Compute majority class exclusively from training records."""
        _validate_records(train_records, require_label=True)
        counts = Counter(int(r["label"]) for r in train_records)
        # Deterministic tie-break: highest count, then smallest label value.
        best_label = min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
        self._majority_class = best_label
        self._class_counts = dict(sorted(counts.items()))
        self._train_record_ids = frozenset(r["record_id"] for r in train_records)
        self._train_group_ids = frozenset(r["group_id"] for r in train_records)
        return self

    def _guard_heldout(self, records: Sequence[Mapping[str, Any]]) -> None:
        if not self.is_fitted:
            raise BaselineContractError("Baseline must be fitted on train data before predict/evaluate.")
        for rec in records:
            if rec["record_id"] in self._train_record_ids:
                raise BaselineContractError(
                    f"Contamination detected: held-out record_id '{rec['record_id']}' was in training set."
                )
            if rec["group_id"] in self._train_group_ids:
                raise BaselineContractError(
                    f"Contamination detected: held-out group_id '{rec['group_id']}' was in training set."
                )

    def predict(self, heldout_records: Sequence[Mapping[str, Any]]) -> list[int]:
        """Predict the training majority class for each held-out record."""
        _validate_records(heldout_records, require_label=False)
        self._guard_heldout(heldout_records)
        pred = self.majority_class
        return [pred for _ in heldout_records]

    def evaluate(self, heldout_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Evaluate accuracy on a fixed held-out split without touching training state."""
        _validate_records(heldout_records, require_label=True)
        predictions = self.predict(heldout_records)
        truth = [int(r["label"]) for r in heldout_records]
        correct = sum(int(p == y) for p, y in zip(predictions, truth))
        accuracy = correct / len(truth)
        return {
            "seed": self.seed,
            "model": "majority_class_baseline",
            "synthetic_fixture": True,
            "real_dataset_claim": False,
            "majority_class": self.majority_class,
            "train_class_counts": dict(self._class_counts),
            "heldout_count": len(truth),
            "record_ids": [r["record_id"] for r in heldout_records],
            "truth": truth,
            "predictions": predictions,
            "correct": correct,
            "accuracy": accuracy,
        }
