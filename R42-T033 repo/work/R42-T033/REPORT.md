# Verification report - R42-T033 (3 of 5)

Student: Tanishk Yadav (2601010362)
Project/section: Variational autoencoder - Fashion-MNIST
Task type: Baseline comparison (majority-class, image contract)

> **SYNTHETIC SMOKE FIXTURE, NOT Fashion-MNIST.** Everything below is
> pipeline verification. No real-dataset, real-world or clinical performance
> claim is made.

## Done-when checklist
| Criterion | Status | Evidence |
|---|---|---|
| Baseline parameters use only training data; metric computed on held-out fixture; no real-data claim | Met | `fit_majority(parts["train"])` in `pipeline.py`; `test_majority_from_train_only`; README |
| Fixture: 6 synthetic 4x4 images (3 all-zero label 0, 3 diagonal 255 label 1), unique record IDs, group IDs | Met | `fixture.csv`; `test_fixture_contract` |
| Offline, CPU-only, bounded; non-zero test count; fails when expectation changed | Met | 11 tests in ~0.002 s (`test_output_verbose.txt`); negative check exit code 1 (`negative_check_output.txt`) |
| Results labelled pipeline verification | Met | README, `data` field of result, this report |

## Data and splits
| split | groups | records | labels |
|---|---|---|---|
| train | G1, G2 | 001, 002, 003 | 0, 0, 1 |
| validation | G3 | 004 | 1 |
| test | G4 | 005, 006 | 1, 0 |

Splits are by group; a group never appears in two splits (enforced by
`split_records`, tested by `test_group_leakage_fails`).

## Result
Majority label from training data = 0 (2 of 3 train labels).

| split | expected accuracy | actual accuracy |
|---|---|---|
| validation | 0.0 | 0.0 |
| test | 0.5 | 0.5 |

Full table: `expected_vs_actual.txt`. The low scores are expected: the
baseline ignores pixels. With 1 and 2 held-out images the values are coarse
and have no statistical weight.

## Checks
- Command: `python3 -m unittest discover -s course-labs/r42-t033 -p "test_*.py"`
- Result: Ran 11 tests, OK, exit code 0 (`test_output_verbose.txt`)
- Negative check: expected `test_accuracy` changed 0.5 -> 0.9, check FAILED
  with exit code 1 (`negative_check_output.txt`); test file then restored.
- Failure cases tested: empty train set, duplicate record_id, wrong pixel
  count, out-of-range pixel, group leakage, unassigned group, mismatched
  accuracy inputs, tie-break.

## Tool versions
See `tool_versions.txt` (Python 3.12.3, standard library only, seed 42).

## Limits
No VAE is trained; this is only the baseline for the image contract. A
Fashion-MNIST extension would need its own source, licence, access
requirements and split design recorded separately.
