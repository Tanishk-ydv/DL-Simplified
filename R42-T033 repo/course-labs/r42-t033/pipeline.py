"""R42-T033: majority-class baseline on a synthetic 4x4 grayscale fixture.

SYNTHETIC SMOKE FIXTURE - not Fashion-MNIST. Results verify the pipeline only
and say nothing about real-world performance.
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
SEED = 42
N_PIXELS = 16
LABELS = (0, 1)


def load_fixture(path=HERE / "fixture.csv"):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    records = [{"record_id": r["record_id"], "group_id": r["group_id"],
                "pixels": [int(p) for p in r["pixels"].split()],
                "label": int(r["label"])} for r in rows]
    validate(records)
    return records


def validate(records):
    ids = [r["record_id"] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate record_id")
    for r in records:
        if not r["group_id"]:
            raise ValueError("missing group_id")
        if len(r["pixels"]) != N_PIXELS or not all(0 <= p <= 255 for p in r["pixels"]):
            raise ValueError(f"bad pixels in {r['record_id']}")
        if r["label"] not in LABELS:
            raise ValueError(f"bad label in {r['record_id']}")


def load_splits(path=HERE / "splits.json"):
    with open(path) as f:
        return json.load(f)


def split_records(records, splits):
    """Split by group_id; a group may appear in exactly one split."""
    owner = {}
    for name, groups in splits.items():
        for g in groups:
            if g in owner:
                raise ValueError(f"group {g} assigned to two splits")
            owner[g] = name
    out = {name: [] for name in splits}
    for r in records:
        if r["group_id"] not in owner:
            raise ValueError(f"group {r['group_id']} has no split")
        out[owner[r["group_id"]]].append(r)
    return out


def fit_majority(train):
    """Uses training labels only. Ties break to the smallest label."""
    if not train:
        raise ValueError("empty training split")
    counts = Counter(r["label"] for r in train)
    top = max(counts.values())
    return min(l for l, c in counts.items() if c == top)


def predict(majority, records):
    return [majority for _ in records]


def accuracy(y_true, y_pred):
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("empty or mismatched inputs")
    return sum(a == b for a, b in zip(y_true, y_pred)) / len(y_true)


def run():
    random.seed(SEED)  # fixed seed; the baseline itself is deterministic
    parts = split_records(load_fixture(), load_splits())
    majority = fit_majority(parts["train"])
    result = {"data": "SYNTHETIC 4x4 smoke fixture (pipeline verification only)",
              "majority_label": majority}
    for name in ("validation", "test"):
        y = [r["label"] for r in parts[name]]
        result[f"{name}_accuracy"] = accuracy(y, predict(majority, parts[name]))
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
