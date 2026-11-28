# R42-T031: schema validator for image input fields (synthetic 4x4 fixture)

**Base:** the S-AI-Projects organisation fork (not upstream). **Branch:** `R42-T031`.

## Result
`course-labs/r42-t031/` adds a stdlib-only validator for `record_id`, `group_id`, `pixels`, `label`.
It reports `(record ID, field, reason)` per failure and never drops records.
- Valid synthetic fixture (3 all-zero label 0, 3 white-diagonal label 1): 0 failures.
- Missing ID, malformed label/pixels (text, float, NaN, bool, range, shape) and duplicate record ID each fail with a specific reason.
- Group-level train/validation/test separation is explicit and checked for leakage.

## Checks
`python3 -m unittest discover -s course-labs/r42-t031 -p "test_*.py"` -> 15 tests, OK.
`python3 work/R42-T031/run_checks.py` -> also verifies non-zero test count and that a deliberately changed expected result makes the suite fail.
Evidence: `work/R42-T031/` (inputs, expected_vs_actual.json, test_output.txt, mutation_output.txt, versions.txt).

## Limits
SYNTHETIC pipeline verification only. Not Kuzushiji-MNIST, no model trained, no performance claim.
Fixed to 4x4 and labels {0,1}. No real-data extension included.

## Upstream note
`work/R42-T031/` must be removed from any later upstream branch; keep only `course-labs/`.
