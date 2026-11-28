# R42-T033 - Majority-class baseline (VAE / Fashion-MNIST context)

**SYNTHETIC SMOKE FIXTURE, NOT Fashion-MNIST.** Results verify the pipeline
only. No real-dataset, real-world or clinical performance claim is made.

## Data contract
`fixture.csv`, columns `record_id, group_id, pixels, label`:
- `pixels`: 16 space-separated ints (row-major 4x4, 0-255)
- `label`: 0 = all-zero image, 1 = white (255) main diagonal
- 6 images: 3 label 0, 3 label 1; unique `record_id`; `group_id` declared.

`splits.json` assigns whole groups to splits (no group in two splits):

| split      | groups | records | labels |
|------------|--------|---------|--------|
| train      | G1, G2 | 3       | 0,0,1  |
| validation | G3     | 1       | 1      |
| test       | G4     | 2       | 1,0    |

## Baseline
Majority class, fitted on **training labels only** (ties -> smallest label).
Train majority = 0. Metric: accuracy.

| split      | accuracy |
|------------|----------|
| validation | 0.0      |
| test       | 0.5      |

Low scores are expected: a baseline ignores the pixels. Any later model
should be compared against it.

## Limits
Six images; accuracy values are coarse and carry no statistical weight.
No VAE is trained here. A real-data extension (Fashion-MNIST) must separately
record source, licence, access requirements and split design.

## Run
```
python3 -m unittest discover -s course-labs/r42-t033 -p "test_*.py"
python3 course-labs/r42-t033/pipeline.py
```
Standard library only (Python 3.12.3 used); offline, CPU-only, <1 s.
