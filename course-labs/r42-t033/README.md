# R42-T033: Minimal Majority-Class Baseline — Variational Autoencoder (Fashion-MNIST)

> **Synthetic Fixture Notice:** `fixture.json` contains **6 synthetic 4×4 grayscale images** (3 all-zero images labelled `0` and 3 white-diagonal `255` images labelled `1`) with unique `record_id`s and declared `group_id`s. It is a **CPU smoke fixture for pipeline verification only**, not the real Fashion-MNIST dataset, and makes no claim of real-world or clinical performance.

## Baseline & Split Contract
- **Training Split (`train`):** `fmnist_01` (label `0`), `fmnist_02` (label `0`), `fmnist_04` (label `1`). `MajorityClassBaseline.fit()` uses only training data and selects `majority_class = 0` (`{0: 2, 1: 1}`).
- **Held-Out Splits:**
  - `validation`: `fmnist_05` (label `1`) -> predictions `[0]`, accuracy `0.0`.
  - `test`: `fmnist_03` (label `0`), `fmnist_06` (label `1`) -> predictions `[0, 0]`, accuracy `0.5`.
- **Contamination Guard:** `predict()` and `evaluate()` reject any held-out record whose `record_id` or `group_id` overlaps with training records. Fixed seed: `42`.

## Limits
- Verifies an honest training-only majority-class reference baseline on CPU only.
- Does not train a Variational Autoencoder or evaluate Fashion-MNIST reconstruction/classification quality.

## Optional Real-Data Extension
- **Dataset:** Fashion-MNIST (Xiao, Rasul & Vollgraf / Zalando Research, 2017)
- **Source:** https://github.com/zalandoresearch/fashion-mnist (or `torchvision.datasets.FashionMNIST`)
- **Licence:** MIT License
- **Access Requirements:** Publicly downloadable without credentials (~30 MB).
- **Split Design:** Official 60,000 train / 10,000 test 28×28 grayscale images across 10 apparel categories; hold out a deterministic stratified validation split from the 60,000 training images only, keeping the 10,000 test images untouched until final evaluation.

## Environment & Automated Check
- **Python:** `3.14.6` (standard library only; no external packages required)
- **Run checks:**
```bash
python3 -m unittest discover -s course-labs/r42-t033 -p "test_*.py"
```
