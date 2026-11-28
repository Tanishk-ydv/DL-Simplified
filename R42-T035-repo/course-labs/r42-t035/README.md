# R42-T035 - SMS spam (LSTM): preprocessing contract

Student: Tanishk Yadav (2601010362) - Project/section: SMS spam - LSTM (DL-Simplified).
Pinned source: https://github.com/abhisheks008/DL-Simplified/blob/07669a925723fa91b29b4544214cf94290cbc402/README.md#L1

> **SYNTHETIC DATA.** The fixture is six fictional records. Everything here is *pipeline
> verification*. It says nothing about real SMS spam, model accuracy or any real-world
> or clinical performance, and it does not stand in for the SMS Spam Collection dataset.

This is one bounded component (tokenise -> training-only vocabulary -> padded int IDs),
not a reproduction of the full LSTM project. No model is trained.

## Files
| File | Purpose |
|---|---|
| `pipeline.py` | `Record`, `Splits`, `TextPipeline`, loaders, error types |
| `test_pipeline.py` | unit tests (offline, CPU-only, fixed seed) |
| `fixture/records.csv` | the literal fixture, schema `record_id,text,label` |
| `fixture/splits.csv` | explicit split assignment |
| `fixture/contaminated_splits.csv` | deliberate leak (`t3` in train and test); must be rejected |
| `fixture/expected.json` | expected IDs, dtype, shape, labels |

## Data contract
- **Schema:** `record_id` (non-empty, unique str), `text` (>=1 whitespace token), `label` (int 0 or 1).
- **Fixture:** t1..t6 = `red apple`, `green apple`, `blue sky`, `dark sky`, `red fruit`, `blue cloud`; labels `1,1,0,0,1,0`.
- **Splits:** train = t1-t4, validation = t5, test = t6. No ID or (whitespace-normalised) text may appear
  in two splits, otherwise `ContaminationError`.
- **Tokens:** `text.split()`; case-sensitive; no stemming/lowercasing.
- **Vocabulary:** train split only, first-appearance order. `<pad>`=0, `<unk>`=1, then
  red=2, apple=3, green=4, blue=5, sky=6, dark=7 (size 8). Texts containing `<pad>`/`<unk>` are rejected at fit.
- **Encoding:** `input_ids` int64 `(n, max_len)`, `max_len` = longest train text (2) unless given; shorter rows padded with 0,
  longer truncated. `labels`, `lengths` int64 `(n,)`. Arrays are read-only.
- **Leakage guard:** `fit()` accepts only a validated `Splits` object and reads its train part; `transform()` is read-only
  and the vocabulary is an immutable mapping, so held-out data cannot be fitted through the public interface.

## Result (pipeline verification only)
| split | ids | input_ids | unk count |
|---|---|---|---|
| train | t1-t4 | `[[2,3],[4,3],[5,6],[7,6]]` | 0 |
| validation | t5 | `[[2,1]]` ("fruit" unseen) | 1 |
| test | t6 | `[[5,1]]` ("cloud" unseen) | 1 |

## Run
```bash
python3 -m venv .venv && . .venv/bin/activate
pip install numpy==2.5.4          # version used when this was written; see work/R42-T035/versions.txt
python3 -m unittest discover -s course-labs/r42-t035 -p "test_*.py"
```

## Limits
- Six records: no statistical meaning, no real vocabulary coverage, no LSTM training.
- Case-sensitive, whitespace-only tokenisation; punctuation stays attached to tokens.
- Text-overlap check is exact match after whitespace normalisation, not near-duplicate detection.

## Optional real-data extension (NOT done here)
Before using the real SMS Spam Collection, record separately: source URL, licence (verify on the dataset page),
access requirements, and the split design (e.g. seeded stratified split, de-duplication before splitting).
