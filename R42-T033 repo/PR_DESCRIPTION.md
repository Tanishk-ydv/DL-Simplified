## R42-T033 - Majority-class baseline (VAE / Fashion-MNIST) - 3 of 5

**Student:** Tanishk Yadav (2601010362)
**Base repository:** s-and-ai-ru-2/DL-Simplified (organisation fork, NOT upstream)
**Head branch:** R42-T033 (pushed as `student/2601010362`)

### What this adds
`course-labs/r42-t033/`: `pipeline.py`, `test_pipeline.py`, `fixture.csv`,
`splits.json`, `README.md`. A majority-class baseline fitted on training
labels only, on a 6-image synthetic 4x4 fixture split by group.

### Result (pipeline verification only)
Train majority = 0. Validation accuracy 0.0, test accuracy 0.5.
**Synthetic fixture - not Fashion-MNIST; no real-data performance claim.**

### Checks
`python3 -m unittest discover -s course-labs/r42-t033 -p "test_*.py"`
-> 11 tests, OK. Changing an expected value makes it exit non-zero.
Evidence: `work/R42-T033/REPORT.md` (and files beside it).

### Notes
- Standard library only; offline, CPU-only.
- `work/R42-T033/` is course evidence; remove it from any later upstream branch.

Closes #<issue-number>
