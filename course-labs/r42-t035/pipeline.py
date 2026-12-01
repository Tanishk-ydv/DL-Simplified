"""R42-T035: Explicit preprocessing contract for SMS spam – LSTM.

Whitespace tokenization with a training-only vocabulary where unseen tokens
map to an explicit unknown ID (<UNK>=1) and padding uses <PAD>=0.
Uses Python standard library only (with array('q') for int64 storage); CPU-only.
"""
from __future__ import annotations

import array
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

SEED = 42
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1
REQUIRED_FIELDS = ("record_id", "text", "label")


class PreprocessingContractError(ValueError):
    """Base error for preprocessing schema or contract violations."""


class ContaminationError(PreprocessingContractError):
    """Raised when held-out inputs overlap with training record IDs."""


@dataclass(frozen=True)
class Int64Array:
    """Lightweight deterministic int64 tensor container backed by array.array('q')."""

    buffer: array.array
    shape: tuple[int, ...]
    dtype: str = "int64"

    def tolist(self) -> list[Any]:
        if len(self.shape) == 1:
            return list(self.buffer)
        if len(self.shape) == 2:
            rows, cols = self.shape
            return [list(self.buffer[r * cols : (r + 1) * cols]) for r in range(rows)]
        raise ValueError(f"Unsupported rank {len(self.shape)}.")


def load_fixture(fixture_path: Path | None = None) -> dict[str, Any]:
    """Load the synthetic JSON fixture from disk."""
    path = fixture_path or (Path(__file__).resolve().parent / "fixture.json")
    return json.loads(path.read_text(encoding="utf-8"))


def tokenize_whitespace(text: str) -> list[str]:
    """Split text deterministically on whitespace."""
    if not isinstance(text, str):
        raise PreprocessingContractError(f"text must be str, got {type(text).__name__}.")
    return text.split()


def validate_text_records(records: Sequence[Mapping[str, Any]]) -> None:
    """Validate records against (record_id, text, label) schema."""
    if not records:
        raise PreprocessingContractError("records must be non-empty.")
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        for field in REQUIRED_FIELDS:
            if field not in rec:
                raise PreprocessingContractError(f"Record at index {idx} missing required field '{field}'.")
        rid = rec["record_id"]
        if not isinstance(rid, str) or not rid.strip():
            raise PreprocessingContractError(f"Invalid record_id at index {idx}: {rid!r}.")
        if rid in seen_ids:
            raise ContaminationError(f"Duplicate record_id '{rid}' detected.")
        seen_ids.add(rid)

        text = rec["text"]
        if not isinstance(text, str) or not text.strip():
            raise PreprocessingContractError(f"Record '{rid}' text must be a non-empty string.")
        label = rec["label"]
        if isinstance(label, bool) or label not in (0, 1):
            raise PreprocessingContractError(f"Record '{rid}' has invalid label {label!r}; expected 0 or 1.")


def split_text_fixture(fixture: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Return explicit disjoint train/validation/test splits from the fixture."""
    records = fixture["records"]
    validate_text_records(records)
    by_id = {r["record_id"]: dict(r) for r in records}
    seen_ids: set[str] = set()
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("train", "validation", "test"):
        bucket: list[dict[str, Any]] = []
        for rid in fixture["splits"][split_name]:
            if rid in seen_ids:
                raise ContaminationError(f"Record '{rid}' leaks across splits.")
            seen_ids.add(rid)
            bucket.append(by_id[rid])
        splits[split_name] = bucket
    return splits


class TextSequencePreprocessor:
    """Explicit training-only vocabulary encoder for fixed-length int64 sequences."""

    def __init__(self, *, max_len: int | None = None, seed: int = SEED) -> None:
        self.seed = seed
        self._requested_max_len = max_len
        self._max_len: int | None = None
        self._vocab: dict[str, int] = {}
        self._train_ids: frozenset[str] = frozenset()
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def max_len(self) -> int:
        if not self._fitted or self._max_len is None:
            raise PreprocessingContractError("Preprocessor is not fitted yet.")
        return self._max_len

    @property
    def vocab(self) -> Mapping[str, int]:
        """Read-only view of the frozen training vocabulary."""
        return MappingProxyType(self._vocab)

    def fit(self, train_records: Sequence[Mapping[str, Any]]) -> "TextSequencePreprocessor":
        """Build vocabulary and sequence length strictly from training records."""
        validate_text_records(train_records)

        token_set: set[str] = set()
        max_tokens = 0
        for rec in train_records:
            tokens = tokenize_whitespace(rec["text"])
            max_tokens = max(max_tokens, len(tokens))
            token_set.update(tokens)

        vocab: dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        for token in sorted(token_set):
            if token not in vocab:
                vocab[token] = len(vocab)

        self._vocab = vocab
        self._max_len = self._requested_max_len if self._requested_max_len is not None else max_tokens
        if self._max_len <= 0:
            raise PreprocessingContractError("max_len must be positive.")
        self._train_ids = frozenset(r["record_id"] for r in train_records)
        self._fitted = True
        return self

    def _encode_records(self, records: Sequence[Mapping[str, Any]]) -> tuple[Int64Array, Int64Array]:
        assert self._max_len is not None
        num_rows = len(records)
        seq_len = self._max_len
        x_buf = array.array("q", [PAD_ID] * (num_rows * seq_len))
        y_buf = array.array("q", [0] * num_rows)

        for row_idx, rec in enumerate(records):
            tokens = tokenize_whitespace(rec["text"])[:seq_len]
            base = row_idx * seq_len
            for col_idx, tok in enumerate(tokens):
                x_buf[base + col_idx] = self._vocab.get(tok, UNK_ID)
            y_buf[row_idx] = int(rec["label"])

        return (
            Int64Array(buffer=x_buf, shape=(num_rows, seq_len), dtype="int64"),
            Int64Array(buffer=y_buf, shape=(num_rows,), dtype="int64"),
        )

    def fit_transform(self, train_records: Sequence[Mapping[str, Any]]) -> tuple[Int64Array, Int64Array]:
        """Fit on training records and encode the training split."""
        self.fit(train_records)
        return self._encode_records(train_records)

    def transform(self, heldout_records: Sequence[Mapping[str, Any]]) -> tuple[Int64Array, Int64Array]:
        """Encode held-out records without mutating vocabulary; reject training IDs."""
        if not self._fitted:
            raise PreprocessingContractError("Cannot call transform() before fit().")
        validate_text_records(heldout_records)
        for rec in heldout_records:
            if rec["record_id"] in self._train_ids:
                raise ContaminationError(
                    f"Contamination detected: record_id '{rec['record_id']}' belongs to training split."
                )
        return self._encode_records(heldout_records)
