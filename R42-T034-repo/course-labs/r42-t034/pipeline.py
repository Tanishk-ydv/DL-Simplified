"""R42-T034 - metric correctness for a SYNTHETIC audio fixture (standard library only).

Results on this fixture verify the pipeline only; they say nothing about real
speech-command performance.

Metric definitions
------------------
Classification (precision, recall, F1):
  * average="binary": one positive label (default 1); ratios from its TP/FP/FN.
  * average="macro":  unweighted mean of per-class ratios over all labels
                      present in truth or prediction (sorted).
  * average="micro":  TP/FP/FN summed over classes, then one ratio.
  Zero-denominator rule: precision = TP/(TP+FP), recall = TP/(TP+FN),
  F1 = 2PR/(P+R). If a denominator is 0 the value is `zero_division`
  (default 0.0; may be any float, or "raise" to raise ZeroDivisionError).
  In macro averaging the substitute is used per class before averaging.
Regression: MAE = mean(|truth - prediction|); empty input raises ValueError.
"""
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE_PATH = os.path.join(HERE, "fixture.json")
SCHEMA = ("record_id", "group_id", "sample_rate", "samples", "label")
SEED = 42


# ---------- data ----------
def load_fixture(path=FIXTURE_PATH):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate_records(data["records"], data["splits"])
    return data


def validate_records(records, splits=None, n_samples=8):
    if not records:
        raise ValueError("no records")
    ids = set()
    for r in records:
        if tuple(r.keys()) != SCHEMA:
            raise ValueError("bad schema: %s" % (list(r.keys()),))
        if r["record_id"] in ids:
            raise ValueError("duplicate record_id: %s" % r["record_id"])
        ids.add(r["record_id"])
        if len(r["samples"]) != n_samples:
            raise ValueError("%s: expected %d samples" % (r["record_id"], n_samples))
        if r["label"] not in (0, 1):
            raise ValueError("%s: label must be 0 or 1" % r["record_id"])
        if not isinstance(r["sample_rate"], int) or r["sample_rate"] <= 0:
            raise ValueError("%s: bad sample_rate" % r["record_id"])
    if splits is not None:
        seen = {}
        for name, groups in splits.items():
            for g in groups:
                if g in seen:
                    raise ValueError("group %s in both %s and %s" % (g, seen[g], name))
                seen[g] = name
        for r in records:
            if r["group_id"] not in seen:
                raise ValueError("group %s not assigned to a split" % r["group_id"])


def split_records(data):
    out = {}
    for name, groups in data["splits"].items():
        out[name] = [r for r in data["records"] if r["group_id"] in groups]
    return out


def shuffled(records, seed=SEED):
    recs = list(records)
    random.Random(seed).shuffle(recs)
    return recs


# ---------- toy processing + baseline ----------
def rms(samples):
    return (sum(s * s for s in samples) / len(samples)) ** 0.5


def predict(record, threshold=0.5):
    """Trivial energy rule (RMS > threshold -> 1). Pipeline check, not a CNN."""
    return 1 if rms(record["samples"]) > threshold else 0


# ---------- metrics ----------
def _check(truth, pred):
    if len(truth) != len(pred):
        raise ValueError("length mismatch: %d vs %d" % (len(truth), len(pred)))
    if len(truth) == 0:
        raise ValueError("empty input")


def _ratio(num, den, zero_division):
    if den == 0:
        if zero_division == "raise":
            raise ZeroDivisionError("zero denominator")
        return float(zero_division)
    return num / den


def _counts(truth, pred, label):
    tp = sum(1 for t, p in zip(truth, pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(truth, pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(truth, pred) if t == label and p != label)
    return tp, fp, fn


def _prf(tp, fp, fn, zd):
    p = _ratio(tp, tp + fp, zd)
    r = _ratio(tp, tp + fn, zd)
    f = _ratio(2 * tp, 2 * tp + fp + fn, zd)  # == 2PR/(P+R) when defined
    return p, r, f


def precision_recall_f1(truth, pred, average="binary", positive=1, zero_division=0.0):
    _check(truth, pred)
    if average == "binary":
        return _prf(*_counts(truth, pred, positive), zero_division)
    labels = sorted(set(truth) | set(pred))
    if average == "macro":
        rows = [_prf(*_counts(truth, pred, l), zero_division) for l in labels]
        return tuple(sum(c) / len(rows) for c in zip(*rows))
    if average == "micro":
        tp = fp = fn = 0
        for l in labels:
            a, b, c = _counts(truth, pred, l)
            tp, fp, fn = tp + a, fp + b, fn + c
        return _prf(tp, fp, fn, zero_division)
    raise ValueError("unknown average: %r" % average)


def mae(truth, pred):
    _check(truth, pred)
    return sum(abs(t - p) for t, p in zip(truth, pred)) / len(truth)
