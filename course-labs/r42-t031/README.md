# R42-T031: Data Contract Validator — Kuzushiji-MNIST – CNN

> **Synthetic Fixture Notice:** `fixture.json` contains **6 synthetic 4×4 grayscale images** (3 all-zero images labelled `0` and 3 white-diagonal `255` images labelled `1`). It is a **CPU smoke fixture for pipeline verification only**, not the real Kuzushiji-MNIST dataset, and provides no evidence of real-world or clinical performance.

## Data Contract
Each record in a dataset batch must be a mapping with:
- `record_id` (`str`, non-empty, unique across the batch)
- `group_id` (`str`, non-empty, preserved within a single split)
- `pixels` (`list[list[int | float]]` with exact shape `4×4` and finite values in `[0, 255]`; booleans rejected)
- `label` (`int` in `{0, 1}`; strings and booleans rejected)

`validate_records` inspects **every** record and field without silently dropping invalid rows, returning `(record_index, record_id, field, reason)` tuples (using `<missing_id@index>` if `record_id` is absent or empty).

## Train / Validation / Test Separation
`split_records_explicit` partitions the 6 fixture records into disjoint splits (`train`: `kmnist_01`, `kmnist_04`; `validation`: `kmnist_02`, `kmnist_05`; `test`: `kmnist_03`, `kmnist_06`) and rejects overlapping `record_id`s or `group_id`s across splits. Fixed seed: `42`.

## Limits
- Verifies input structure, types, ranges, and uniqueness on CPU only.
- Does not train a CNN or evaluate character recognition accuracy.

## Optional Real-Data Extension
- **Dataset:** Kuzushiji-MNIST (CODH / Clanuwat et al., 2018)
- **Source:** https://github.com/rois-codh/kmnist (also available via `torchvision.datasets.KMNIST`)
- **Licence:** CC BY-SA 4.0
- **Access Requirements:** Publicly downloadable without credentials (~30 MB).
- **Split Design:** Official 60,000 train / 10,000 test 28×28 grayscale images across 10 Hiragana classes; carve a deterministic stratified validation set from the 60,000 training images only, keeping the official 10,000 test set strictly held out.

## Environment & Automated Check
- **Python:** `3.14.6` (standard library only; no external packages required)
- **Run checks:**
```bash
python3 -m unittest discover -s course-labs/r42-t031 -p "test_*.py"
```
