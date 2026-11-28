"""R42-T032: deterministic, group-isolated split manifest for a SYNTHETIC 4x4 image fixture.

This is a CPU smoke fixture for pipeline verification only. It is NOT CIFAR-10 and
supports no claim about real-world model performance. Standard library only.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURE_PATH = HERE / "fixture.json"
SPLITS = ("train", "validation", "test")
SCHEMA = ("record_id", "group_id", "pixels", "label")
LABEL_NOTE = ("SYNTHETIC fixture: pipeline verification only, not evidence of "
              "real-world performance and not CIFAR-10.")


class SplitError(ValueError):
    """Raised for invalid fixtures or leaky manifests."""


def load_fixture(path=FIXTURE_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    records = data["records"]
    validate_records(records)
    return records


def validate_records(records):
    if not records:
        raise SplitError("no records")
    seen = set()
    for rec in records:
        if tuple(rec.keys()) != SCHEMA and set(rec.keys()) != set(SCHEMA):
            raise SplitError(f"bad schema: {sorted(rec.keys())}")
        rid = rec["record_id"]
        if not isinstance(rid, str) or not rid:
            raise SplitError("record_id must be a non-empty string")
        if rid in seen:
            raise SplitError(f"duplicate record_id: {rid}")
        seen.add(rid)
        if not isinstance(rec["group_id"], str) or not rec["group_id"]:
            raise SplitError(f"{rid}: group_id must be a non-empty string")
        if rec["label"] not in (0, 1):
            raise SplitError(f"{rid}: label must be 0 or 1")
        px = rec["pixels"]
        if len(px) != 4 or any(len(row) != 4 for row in px):
            raise SplitError(f"{rid}: pixels must be 4x4")
        if any(not isinstance(v, int) or not 0 <= v <= 255 for row in px for v in row):
            raise SplitError(f"{rid}: pixel values must be ints in 0..255")


def _group_key(seed, group_id):
    # Hash-based ordering: stable across Python versions (no RNG state involved).
    return hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest()


def build_manifest(records, seed=42, n_val_groups=1, n_test_groups=1):
    """Assign whole groups to splits so no group spans two splits."""
    validate_records(records)
    group_ids = sorted({r["group_id"] for r in records})
    if n_val_groups < 1 or n_test_groups < 1 or n_val_groups + n_test_groups >= len(group_ids):
        raise SplitError("need at least one group in each of train/validation/test")
    ordered = sorted(group_ids, key=lambda g: (_group_key(seed, g), g))
    test_g = ordered[:n_test_groups]
    val_g = ordered[n_test_groups:n_test_groups + n_val_groups]
    train_g = ordered[n_test_groups + n_val_groups:]
    assignment = {"train": train_g, "validation": val_g, "test": test_g}
    manifest = {"note": LABEL_NOTE, "seed": seed, "splits": {}}
    for name in SPLITS:
        gs = set(assignment[name])
        manifest["splits"][name] = {
            "groups": sorted(gs),
            "record_ids": sorted(r["record_id"] for r in records if r["group_id"] in gs),
        }
    validate_manifest(manifest, records)
    return manifest


def validate_manifest(manifest, records):
    """Reject overlapping IDs/groups, unknown IDs, or records missing from every split."""
    by_id = {r["record_id"]: r["group_id"] for r in records}
    splits = manifest["splits"]
    if set(splits) != set(SPLITS):
        raise SplitError("manifest must contain exactly train/validation/test")
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1:]:
            if set(splits[a]["record_ids"]) & set(splits[b]["record_ids"]):
                raise SplitError(f"record_id overlap between {a} and {b}")
            if set(splits[a]["groups"]) & set(splits[b]["groups"]):
                raise SplitError(f"group overlap between {a} and {b}")
    listed = [rid for s in SPLITS for rid in splits[s]["record_ids"]]
    if len(listed) != len(set(listed)):
        raise SplitError("record_id listed more than once")
    if set(listed) != set(by_id):
        raise SplitError("manifest does not cover exactly the fixture records")
    for s in SPLITS:
        for rid in splits[s]["record_ids"]:
            if by_id[rid] not in splits[s]["groups"]:
                raise SplitError(f"{rid} group not declared in split {s}")


def dump_manifest(manifest):
    return json.dumps(manifest, indent=2, sort_keys=True) + "\n"


def main(out=None):
    manifest = build_manifest(load_fixture())
    text = dump_manifest(manifest)
    if out:
        Path(out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return manifest


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
