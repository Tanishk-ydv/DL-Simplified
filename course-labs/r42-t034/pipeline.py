"""R42-T034: Metric verification for Speech Commands audio CNN synthetic fixture.

Implements and independently cross-checks binary/macro precision, recall, F1,
and accuracy with explicit averaging and zero-denominator behavior.
Uses Python standard library only; CPU-only and offline.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

SEED = 42
EXPECTED_SAMPLE_RATE = 8000
EXPECTED_NUM_SAMPLES = 8
REQUIRED_FIELDS = ("record_id", "group_id", "sample_rate", "samples", "label")


class MetricContractError(ValueError):
    """Raised when audio records or metric inputs violate the contract."""


def load_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic JSON fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_audio_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate audio fixture records against (record_id, group_id, sample_rate, samples, label)."""
    if not records:
        raise MetricContractError("records must be non-empty.")
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise MetricContractError(f"Record at index {idx} missing required field '{field}'.")
        rid = rec["record_id"]
        gid = rec["group_id"]
        if not isinstance(rid, str) or not rid.strip():
            raise MetricContractError(f"Invalid record_id at index {idx}: {rid!r}.")
        if not isinstance(gid, str) or not gid.strip():
            raise MetricContractError(f"Invalid group_id for '{rid}': {gid!r}.")
        if rid in seen_ids:
            raise MetricContractError(f"Duplicate record_id '{rid}'.")
        seen_ids.add(rid)

        sr = rec["sample_rate"]
        if isinstance(sr, bool) or sr != EXPECTED_SAMPLE_RATE:
            raise MetricContractError(
                f"Record '{rid}' sample_rate must be {EXPECTED_SAMPLE_RATE}, got {sr!r}."
            )

        samples = rec["samples"]
        if not isinstance(samples, list) or len(samples) != EXPECTED_NUM_SAMPLES:
            raise MetricContractError(
                f"Record '{rid}' must have {EXPECTED_NUM_SAMPLES} samples."
            )
        for sample in samples:
            if isinstance(sample, bool) or not isinstance(sample, (int, float)) or not math.isfinite(sample):
                raise MetricContractError(f"Record '{rid}' contains non-finite or invalid sample {sample!r}.")

        label = rec["label"]
        if isinstance(label, bool) or label not in (0, 1):
            raise MetricContractError(f"Record '{rid}' has invalid label {label!r}; expected 0 or 1.")


def split_audio_fixture(fixture: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return explicit disjoint train/validation/test audio splits."""
    records = fixture["records"]
    validate_audio_records(records)
    by_id = {r["record_id"]: dict(r) for r in records}
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    seen_groups: dict[str, str] = {}
    for split_name in ("train", "validation", "test"):
        bucket: list[dict[str, Any]] = []
        for rid in fixture["splits"][split_name]:
            if rid in seen_ids:
                raise MetricContractError(f"Record '{rid}' duplicated across splits.")
            rec = by_id[rid]
            gid = rec["group_id"]
            if gid in seen_groups and seen_groups[gid] != split_name:
                raise MetricContractError(f"Group '{gid}' leaks across splits.")
            seen_ids.add(rid)
            seen_groups[gid] = split_name
            bucket.append(rec)
        splits[split_name] = bucket
    return splits


def _safe_divide(numerator: int | float, denominator: int | float, *, zero_division: float | str, metric_name: str) -> float:
    if denominator == 0:
        if zero_division == "raise":
            raise ZeroDivisionError(f"Zero denominator encountered while computing {metric_name}.")
        return float(zero_division)
    return float(numerator) / float(denominator)


def _validate_labels_pair(truth: Sequence[int], prediction: Sequence[int]) -> tuple[list[int], list[int]]:
    if not truth or len(truth) != len(prediction):
        raise MetricContractError(
            f"truth and prediction must be non-empty and equal length (got {len(truth)} vs {len(prediction)})."
        )
    cleaned_t: list[int] = []
    cleaned_p: list[int] = []
    for i, (t, p) in enumerate(zip(truth, prediction)):
        if isinstance(t, bool) or t not in (0, 1):
            raise MetricContractError(f"Invalid truth label at index {i}: {t!r}.")
        if isinstance(p, bool) or p not in (0, 1):
            raise MetricContractError(f"Invalid prediction label at index {i}: {p!r}.")
        cleaned_t.append(int(t))
        cleaned_p.append(int(p))
    return cleaned_t, cleaned_p


def compute_classification_metrics(
    truth: Sequence[int],
    prediction: Sequence[int],
    *,
    average: str = "binary",
    zero_division: float | str = 0.0,
) -> dict[str, Any]:
    """Compute precision, recall, F1, and accuracy with explicit averaging and zero-division policy.

    Supported average modes:
    - "binary": positive class (1) precision, recall, and F1.
    - "macro": unweighted arithmetic mean of class-0 and class-1 metrics.
    """
    if average not in ("binary", "macro"):
        raise MetricContractError(f"Unsupported average mode '{average}'; expected 'binary' or 'macro'.")
    if zero_division != "raise" and not isinstance(zero_division, (int, float)):
        raise MetricContractError("zero_division must be a float/int (e.g. 0.0) or 'raise'.")

    y_true, y_pred = _validate_labels_pair(truth, prediction)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)

    accuracy = (tp + tn) / len(y_true)

    if average == "binary":
        precision = _safe_divide(tp, tp + fp, zero_division=zero_division, metric_name="binary_precision")
        recall = _safe_divide(tp, tp + fn, zero_division=zero_division, metric_name="binary_recall")
        f1 = _safe_divide(2 * precision * recall, precision + recall, zero_division=zero_division, metric_name="binary_f1")
    else:
        p1 = _safe_divide(tp, tp + fp, zero_division=zero_division, metric_name="class1_precision")
        r1 = _safe_divide(tp, tp + fn, zero_division=zero_division, metric_name="class1_recall")
        f1_1 = _safe_divide(2 * p1 * r1, p1 + r1, zero_division=zero_division, metric_name="class1_f1")

        p0 = _safe_divide(tn, tn + fn, zero_division=zero_division, metric_name="class0_precision")
        r0 = _safe_divide(tn, tn + fp, zero_division=zero_division, metric_name="class0_recall")
        f1_0 = _safe_divide(2 * p0 * r0, p0 + r0, zero_division=zero_division, metric_name="class0_f1")

        precision = 0.5 * (p0 + p1)
        recall = 0.5 * (r0 + r1)
        f1 = 0.5 * (f1_0 + f1_1)

    return {
        "average": average,
        "zero_division": zero_division,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def cross_check_metrics_independent(
    truth: Sequence[int],
    prediction: Sequence[int],
    *,
    average: str = "binary",
    zero_division: float | str = 0.0,
) -> dict[str, float]:
    """Independent index-set reference implementation for cross-checking metrics."""
    y_true, y_pred = _validate_labels_pair(truth, prediction)
    n = len(y_true)
    accuracy = sum(y_true[i] == y_pred[i] for i in range(n)) / n

    def class_stats(cls: int) -> tuple[float, float, float]:
        true_indices = {i for i, y in enumerate(y_true) if y == cls}
        pred_indices = {i for i, p in enumerate(y_pred) if p == cls}
        hits = len(true_indices & pred_indices)
        p = _safe_divide(hits, len(pred_indices), zero_division=zero_division, metric_name=f"cls{cls}_precision")
        r = _safe_divide(hits, len(true_indices), zero_division=zero_division, metric_name=f"cls{cls}_recall")
        f1_val = _safe_divide(2 * p * r, p + r, zero_division=zero_division, metric_name=f"cls{cls}_f1")
        return p, r, f1_val

    if average == "binary":
        p, r, f1_val = class_stats(1)
    elif average == "macro":
        p0, r0, f0 = class_stats(0)
        p1, r1, f1_1 = class_stats(1)
        p = 0.5 * (p0 + p1)
        r = 0.5 * (r0 + r1)
        f1_val = 0.5 * (f0 + f1_1)
    else:
        raise MetricContractError(f"Unsupported average mode '{average}'.")

    return {"accuracy": accuracy, "precision": p, "recall": r, "f1": f1_val}


def predict_energy_smoke_rule(records: Sequence[Mapping[str, Any]]) -> list[int]:
    """Deterministic shape/processing smoke predictor: 1 if any sample is non-zero else 0."""
    validate_audio_records(records)
    return [1 if any(abs(x) > 0 for x in rec["samples"]) else 0 for rec in records]
