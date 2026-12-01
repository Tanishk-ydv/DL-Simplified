# R42-T034: Evaluation Metric Verification — Speech Commands (Audio CNN)

> **Synthetic Fixture Notice:** `fixture.json` contains **6 synthetic 8-sample waveforms at `sample_rate=8000`** (3 all-zero waveforms labelled `0` and 3 alternating `[-1, 1, -1, 1, -1, 1, -1, 1]` waveforms labelled `1`). These are **shape/processing fixtures only**, not meaningful sound classes or the real Speech Commands dataset, and provide no evidence of real-world or clinical performance.

## Metric Contract
- **Metrics:** `precision`, `recall`, `f1`, and `accuracy` implemented in `compute_classification_metrics` and independently cross-checked via set-based `cross_check_metrics_independent`.
- **Averaging Modes:**
  - `average="binary"` (default): evaluates the positive class (`1`).
  - `average="macro"`: unweighted arithmetic mean across classes `0` and `1`.
- **Zero-Denominator Behavior:** Controlled explicitly via `zero_division`:
  - `zero_division=0.0` (default): returns `0.0` when `TP + FP == 0`, `TP + FN == 0`, or `precision + recall == 0`.
  - `zero_division="raise"`: raises `ZeroDivisionError`.
- **Verified Concrete Example:** For `truth=[1, 1, 0, 0]` and `prediction=[1, 0, 1, 0]`, both implementations produce `precision=0.5`, `recall=0.5`, `f1=0.5`, and `accuracy=0.5`.

## Train / Validation / Test Separation
Disjoint speaker-grouped splits: `train` (`audio_01`, `audio_04`), `validation` (`audio_02`, `audio_05`), and `test` (`audio_03`, `audio_06`). Fixed seed: `42`.

## Limits
- Verifies evaluation metric definitions, zero-denominator guards, and 8-sample audio fixture contracts on CPU only.
- Does not train an audio CNN or benchmark spoken-word accuracy.

## Optional Real-Data Extension
- **Dataset:** Google Speech Commands v0.02 (Warden, 2018)
- **Source:** https://arxiv.org/abs/1804.03209 / `tensorflow_datasets` (`speech_commands`)
- **Licence:** CC BY 4.0
- **Access Requirements:** Publicly downloadable without credentials (~2.4 GB).
- **Split Design:** 1-second 16 kHz WAV clips across 35 command classes; split strictly by speaker ID hash (`validation_list.txt` / `testing_list.txt`) so the same speaker never appears in both training and evaluation splits.

## Environment & Automated Check
- **Python:** `3.14.6` (standard library only; no external packages required)
- **Run checks:**
```bash
python3 -m unittest discover -s course-labs/r42-t034 -p "test_*.py"
```
