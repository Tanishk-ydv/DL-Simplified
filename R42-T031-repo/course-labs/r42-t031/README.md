# R42-T031 — Image input schema validator (Kuzushiji-MNIST – CNN, dataset contract)

> **SYNTHETIC DATA.** The fixture is six 4×4 grayscale images for a CPU smoke test.
> It is **not** Kuzushiji-MNIST. Passing tests verify the validator pipeline only and
> are **not evidence of real-world or model performance**.

Bounded teaching component for the DL-Simplified Kuzushiji-MNIST CNN project
(pinned source: `abhisheks008/DL-Simplified@07669a9`, README.md). It is not a reproduction of the full project.

## Files
| File | Purpose |
|---|---|
| `pipeline.py` | `validate_records`, `validate_splits`, `main` (stdlib only) |
| `fixture.json` | Literal synthetic fixture + declared group splits |
| `expected_results.json` | Hand-written expected results (valid fixture + 10-record bad batch) |
| `test_pipeline.py` | 15 unit tests, fixed seed `20260101` |

## Data contract
Each record is a mapping with exactly these fields:

| Field | Rule |
|---|---|
| `record_id` | non-empty `str`, unique across the batch |
| `group_id` | non-empty `str` |
| `pixels` | list of 4 rows × 4 columns of `int` in 0..255 (floats, bools, strings, NaN rejected) |
| `label` | `int` in {0, 1} (`"1"`, `1.0`, `True` rejected) |

Any other key is reported as `unexpected field`.

**Reporting:** every problem is a `Failure(record_id, field, reason)`. Records are never dropped:
`Report.n_records` always equals the input length. A record with no usable ID is reported as `<index N>`.
For duplicates, the first occurrence is the reference; each later one fails with the index of the first.

**Splits:** separation is by `group_id`, declared in `fixture.json` — `train: grp-A`, `validation: grp-B`,
`test: grp-C`. A group may be in only one split; leakage, unassigned groups, wrong split names and empty splits are reported.

## Fixture
3 all-zero images (label 0) and 3 images with a 255 main diagonal (label 1); IDs `syn-000`…`syn-005`; groups A/B/C (one of each class per group).

## Run
```
python3 -m unittest discover -s course-labs/r42-t031 -p "test_*.py"
python3 course-labs/r42-t031/pipeline.py      # prints SYNTHETIC banner, exit 1 on any failure
```
Python 3 only; no third-party packages; offline; CPU; runs in milliseconds.

## Limits
- Shape is fixed at 4×4; real Kuzushiji-MNIST is 28×28 (change `IMAGE_SHAPE` and it needs 10 labels).
- Label set is {0, 1}, matching the fixture.
- No model is trained; nothing here measures accuracy.

## Optional real-data extension (not done)
If added later, record separately: source (KMNIST, CODH), licence (CC BY-SA 4.0 — verify at the source), access (public download, offline copy needed), and split design (group- or writer-aware; the official train/test split alone does not define validation).
