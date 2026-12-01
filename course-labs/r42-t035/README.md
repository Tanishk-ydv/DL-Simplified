# R42-T035: Explicit Preprocessing Contract — SMS Spam (LSTM)

> **Synthetic Fixture Notice:** `fixture.json` contains **6 fictional records** (`t1..t6`: `"red apple"`, `"green apple"`, `"blue sky"`, `"dark sky"`, `"red fruit"`, `"blue cloud"` with labels `[1, 1, 0, 0, 1, 0]`). Treat this strictly as a **pipeline verification fixture**, not a real SMS corpus, and not evidence of real-world or clinical performance.

## Preprocessing Contract
- **Tokenization:** Deterministic whitespace splitting (`str.split()`).
- **Training-Only Vocabulary:** `fit()` builds `{<PAD>: 0, <UNK>: 1, ...}` exclusively from `train` (`t1..t4`). Any unseen token in `validation` (`t5`) or `test` (`t6`) maps to `<UNK> = 1`.
- **Immutable Public Vocabulary:** `proc.vocab` returns a read-only `MappingProxyType`. `transform()` cannot fit or mutate the vocabulary and rejects unfitted calls.
- **Contamination Guard:** `transform()` raises `ContaminationError` if any held-out record shares a `record_id` with the training set.
- **Output Contract:** Returns `(X, y)` as `Int64Array` (`dtype="int64"`, `X.shape == (N, max_len)`, `y.shape == (N,)`). Fixed seed: `42`.

## Limits
- Verifies deterministic whitespace tokenization, training-only vocabulary isolation, and `int64` shapes/dtypes on CPU only.
- Does not train an LSTM or evaluate SMS spam detection accuracy.

## Optional Real-Data Extension
- **Dataset:** UCI SMS Spam Collection (Almeida & Hidalgo, 2012)
- **Source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Licence:** CC BY 4.0
- **Access Requirements:** Publicly downloadable without credentials (~200 KB).
- **Split Design:** 5,574 English SMS messages labelled ham/spam; deduplicate identical texts first, then apply a stratified train/validation/test split so duplicate spam templates cannot leak across splits.

## Environment & Automated Check
- **Python:** `3.14.6` (standard library only using `array('q')`; no external packages required)
- **Run checks:**
```bash
python3 -m unittest discover -s course-labs/r42-t035 -p "test_*.py"
```
