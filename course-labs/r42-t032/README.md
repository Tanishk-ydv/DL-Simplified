# R42-T032: Leakage-Free Split Manifest — Dropout vs Batch-Norm Ablation (CIFAR-10)

> **Synthetic Fixture Notice:** `fixture.json` contains **6 synthetic 4×4 grayscale images** (3 all-zero images labelled `0` and 3 white-diagonal `255` images labelled `1`) with unique `record_id`s and declared `group_id`s. It is a **CPU smoke fixture for pipeline verification only**, not the real CIFAR-10 dataset, and provides no evidence of real-world or clinical performance.

## Splitting Contract
- **Group Isolation (`build_split_manifest`):** Shuffles unique `group_id`s with `random.Random(seed=42)` and keeps all records sharing a `group_id` within a single split (`train`, `validation`, or `test`), recording exact `record_id`s and `group_id`s.
- **Chronological Isolation (`build_chronological_manifest`):** Orders records by `(timestamp, record_id)` and enforces `max(train.timestamp) < min(validation.timestamp)` and `max(validation.timestamp) < min(test.timestamp)`.
- **Leakage Guard (`validate_manifest`):** Rejects duplicate `record_id`s, overlapping `record_id`s across splits, `group_id`s spanning multiple splits, omitted records, and out-of-order time-series splits (`LeakageError`).

## Limits
- Verifies deterministic split manifest generation and leakage rejection on CPU only.
- Does not train dropout or batch-normalization models.

## Optional Real-Data Extension
- **Dataset:** CIFAR-10 (Krizhevsky, 2009, University of Toronto)
- **Source:** https://www.cs.toronto.edu/~kriz/cifar.html (or `torchvision.datasets.CIFAR10`)
- **Licence:** MIT / public academic benchmark release
- **Access Requirements:** Publicly downloadable without credentials (~170 MB).
- **Split Design:** Official 50,000 train / 10,000 test 32×32 RGB images across 10 classes; create a deterministic near-duplicate-aware stratified validation split from the 50,000 training images only, keeping the 10,000 test images strictly held out.

## Environment & Automated Check
- **Python:** `3.14.6` (standard library only; no external packages required)
- **Run checks:**
```bash
python3 -m unittest discover -s course-labs/r42-t032 -p "test_*.py"
```
