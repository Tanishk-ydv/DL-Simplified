# R42-T034 - Speech commands (audio CNN): metric correctness on a synthetic fixture

Bounded teaching component, **not** a reproduction of the upstream project.
Standard library only (Python 3); no NumPy/scikit-learn, no real data, no network.

## Data contract (`fixture.json`)
**SYNTHETIC** shape/processing fixture; not the Speech Commands dataset and not meaningful sound classes.

| field | type | meaning |
|---|---|---|
| record_id | str | unique (`r42t034-000..005`) |
| group_id | str | split unit (`g0`,`g1`,`g2`) |
| sample_rate | int | 8000 |
| samples | list[8] | all-zero (label 0) or `[-1,1,-1,1,-1,1,-1,1]` (label 1) |
| label | int | 0 or 1 |

Splits are by group: train=g0, validation=g1, test=g2 (disjoint; validated).

## Metric definitions (`pipeline.py`)
- Precision = TP/(TP+FP); recall = TP/(TP+FN); F1 = 2TP/(2TP+FP+FN).
- Averaging: `binary` (positive label 1), `macro` (unweighted mean over labels), `micro` (pooled counts).
- Zero denominator: returns `zero_division` (default 0.0), or raises `ZeroDivisionError` with `"raise"`.
- MAE = mean(|truth - prediction|); empty input or length mismatch raises `ValueError`.

Worked examples: truth [1,1,0,0] / pred [1,0,1,0] -> precision = recall = 0.5; truth [1,2,3] / pred [1,3,2] -> MAE = 2/3.

## Run
    python3 -m unittest discover -s course-labs/r42-t034 -p "test_*.py"

## Limits
The RMS-threshold baseline gets perfect scores because the two classes are trivially separable.
That is **pipeline verification only**, not evidence of real-world speech-recognition performance.
Any real-data extension must separately record source, licence, access requirements and split design.
