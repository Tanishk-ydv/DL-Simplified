# R42-T032 · Leakage-free splitting (Dropout vs batch-norm ablation – CIFAR-10)

A bounded teaching component, **not** a reproduction of the DL-Simplified project.

> **SYNTHETIC DATA.** `fixture.json` holds six synthetic 4×4 grayscale images (three
> all-zero, label 0; three with a 255 main diagonal, label 1). It is a CPU smoke
> fixture, **not CIFAR-10**. Results verify the pipeline only and are not evidence of
> real-world model performance.

## Data contract
Record fields: `record_id` (unique non-empty string), `group_id` (non-empty string),
`pixels` (4×4 ints 0..255), `label` (0 or 1). Groups: `g_a`, `g_b`, `g_c`, each holding
one all-zero and one diagonal image.

## Split design
Whole groups are assigned to a split, so no group spans two splits. Groups are ordered
by `sha256("<seed>:<group_id>")` (no RNG state, stable across Python versions); the first
go to test, the next to validation, the rest to train (default seed 42, 1 group each).
Manifest = exact `record_ids` and `groups` per split.

Seed 42 result: train `r002, r005`; validation `r003, r006`; test `r001, r004`.

## Validation rules
`validate_manifest` rejects: overlapping record IDs, overlapping groups, a record
listed twice, records missing from or unknown to the manifest, and a record whose
group is not declared in its split.

## Limits
- Tiny fixture: one group per split, so any metric would be meaningless.
- No time or user field exists, so chronological splitting is not applicable here;
  any time-series extension must split chronologically and be tested separately.
- A real-data (CIFAR-10) extension must separately record source, licence, access
  requirements and split design.

## Run
```
python3 pipeline.py                 # print manifest
python3 -m unittest discover -s course-labs/r42-t032 -p "test_*.py"
```
Python 3 standard library only (no NumPy/scikit-learn needed).
