"""R42-T035 - SMS spam (LSTM) preprocessing contract.

Whitespace tokenisation + a vocabulary built from the TRAIN split only.
Unseen tokens map to an explicit unknown ID. Standard library + NumPy.

The fixture used with this module is SYNTHETIC (six fictional records). It
verifies the pipeline; it is not evidence of real-world spam-detection quality.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

import numpy as np

PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1
RECORD_SCHEMA = ("record_id", "text", "label")
SPLIT_SCHEMA = ("record_id", "split")
SPLIT_NAMES = ("train", "validation", "test")


class PipelineError(ValueError):
    """Base class for contract violations."""


class SchemaError(PipelineError):
    """Malformed input data or split assignment."""


class ContaminationError(PipelineError):
    """Train/held-out leakage detected."""


class NotFittedError(PipelineError):
    """transform() called before fit()."""


def tokenize(text: str) -> list[str]:
    """Whitespace tokenisation. Case-sensitive; no other normalisation."""
    return text.split()


@dataclass(frozen=True)
class Record:
    record_id: str
    text: str
    label: int

    def __post_init__(self) -> None:
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise SchemaError("record_id must be a non-empty string")
        if not isinstance(self.text, str) or not self.text.split():
            raise SchemaError(f"record {self.record_id!r}: text needs at least one token")
        if isinstance(self.label, bool) or not isinstance(self.label, int) or self.label not in (0, 1):
            raise SchemaError(f"record {self.record_id!r}: label must be int 0 or 1")


def _read_csv(path, header: tuple) -> list:
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows or tuple(rows[0]) != header:
        raise SchemaError(f"{path}: header must be exactly {list(header)}")
    for lineno, row in enumerate(rows[1:], start=2):
        if len(row) != len(header):
            raise SchemaError(f"{path}:{lineno}: expected {len(header)} columns, got {len(row)}")
    return rows[1:]


def load_records(path) -> list[Record]:
    records, seen = [], set()
    for row in _read_csv(path, RECORD_SCHEMA):
        rid, text, label = row
        if label not in ("0", "1"):
            raise SchemaError(f"record {rid!r}: label must be '0' or '1', got {label!r}")
        if rid in seen:
            raise SchemaError(f"duplicate record_id {rid!r}")
        seen.add(rid)
        records.append(Record(rid, text, int(label)))
    return records


def load_split_assignments(path) -> list[tuple[str, str]]:
    out = []
    for rid, split in _read_csv(path, SPLIT_SCHEMA):
        if split not in SPLIT_NAMES:
            raise SchemaError(f"unknown split {split!r} for {rid!r}; expected one of {SPLIT_NAMES}")
        out.append((rid, split))
    return out


def _norm(text: str) -> str:
    return " ".join(text.split())


class Splits:
    """Explicit train/validation/test partition, validated to be leak-free."""

    def __init__(self, train: Iterable[Record], validation: Iterable[Record], test: Iterable[Record]):
        parts = {"train": tuple(train), "validation": tuple(validation), "test": tuple(test)}
        for name, recs in parts.items():
            for r in recs:
                if not isinstance(r, Record):
                    raise TypeError(f"{name}: expected Record, got {type(r).__name__}")
        if not parts["train"]:
            raise SchemaError("train split must not be empty")
        seen_ids: dict[str, str] = {}
        seen_text: dict[str, str] = {}
        for name, recs in parts.items():
            for r in recs:
                if r.record_id in seen_ids:
                    if seen_ids[r.record_id] == name:
                        raise SchemaError(f"duplicate record_id {r.record_id!r} inside {name}")
                    raise ContaminationError(
                        f"record_id {r.record_id!r} appears in both {seen_ids[r.record_id]} and {name}")
                seen_ids[r.record_id] = name
                key = _norm(r.text)
                if key in seen_text and seen_text[key] != name:
                    raise ContaminationError(
                        f"text {key!r} appears in both {seen_text[key]} and {name}")
                seen_text.setdefault(key, name)
        self._parts = parts

    @classmethod
    def from_assignments(cls, records: Sequence[Record], assignments: Iterable[tuple[str, str]]) -> "Splits":
        by_id = {r.record_id: r for r in records}
        assigned: dict[str, str] = {}
        for rid, split in assignments:
            if split not in SPLIT_NAMES:
                raise SchemaError(f"unknown split {split!r}")
            if rid not in by_id:
                raise SchemaError(f"assignment for unknown record_id {rid!r}")
            if rid in assigned:
                if assigned[rid] != split:
                    raise ContaminationError(
                        f"record_id {rid!r} assigned to both {assigned[rid]} and {split}")
                raise SchemaError(f"record_id {rid!r} assigned twice")
            assigned[rid] = split
        missing = [rid for rid in by_id if rid not in assigned]
        if missing:
            raise SchemaError(f"records without a split: {missing}")
        buckets = {n: [] for n in SPLIT_NAMES}
        for r in records:
            buckets[assigned[r.record_id]].append(r)
        return cls(**buckets)

    @property
    def train(self) -> tuple:
        return self._parts["train"]

    @property
    def validation(self) -> tuple:
        return self._parts["validation"]

    @property
    def test(self) -> tuple:
        return self._parts["test"]


@dataclass(frozen=True)
class EncodedBatch:
    record_ids: tuple
    input_ids: np.ndarray   # int64, shape (n, max_len), padded with PAD_ID
    labels: np.ndarray      # int64, shape (n,)
    lengths: np.ndarray     # int64, shape (n,), real token count after truncation

    @property
    def unk_count(self) -> int:
        return int((self.input_ids == UNK_ID).sum())


class TextPipeline:
    """fit() sees TRAIN only (it accepts a Splits object, not raw records).
    transform() is read-only: it can never add a token to the vocabulary."""

    def __init__(self, max_len: int | None = None):
        if max_len is not None and (isinstance(max_len, bool) or not isinstance(max_len, int) or max_len < 1):
            raise ValueError("max_len must be a positive int or None")
        self._requested_max_len = max_len
        self._table: Mapping[str, int] | None = None
        self._max_len: int | None = None

    def fit(self, splits: Splits) -> "TextPipeline":
        if not isinstance(splits, Splits):
            raise TypeError("fit() requires a validated Splits object; only its train part is used")
        table = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        longest = 0
        for rec in splits.train:
            toks = tokenize(rec.text)
            longest = max(longest, len(toks))
            for t in toks:
                if t in (PAD_TOKEN, UNK_TOKEN):
                    raise SchemaError(f"record {rec.record_id!r}: reserved token {t!r} in text")
                if t not in table:
                    table[t] = len(table)
        self._table = MappingProxyType(table)
        self._max_len = self._requested_max_len or longest
        return self

    @property
    def is_fitted(self) -> bool:
        return self._table is not None

    def _require_fit(self) -> None:
        if self._table is None:
            raise NotFittedError("call fit() before using the pipeline")

    @property
    def vocabulary(self) -> Mapping[str, int]:
        self._require_fit()
        return self._table

    @property
    def vocab_size(self) -> int:
        return len(self.vocabulary)

    @property
    def max_len(self) -> int:
        self._require_fit()
        return self._max_len

    def transform(self, records: Sequence[Record]) -> EncodedBatch:
        self._require_fit()
        recs = tuple(records)
        for r in recs:
            if not isinstance(r, Record):
                raise TypeError(f"expected Record, got {type(r).__name__}")
        ids = np.full((len(recs), self._max_len), PAD_ID, dtype=np.int64)
        lengths = np.zeros(len(recs), dtype=np.int64)
        for i, r in enumerate(recs):
            toks = tokenize(r.text)[: self._max_len]
            lengths[i] = len(toks)
            for j, t in enumerate(toks):
                ids[i, j] = self._table.get(t, UNK_ID)
        labels = np.array([r.label for r in recs], dtype=np.int64)
        for a in (ids, labels, lengths):
            a.setflags(write=False)
        return EncodedBatch(tuple(r.record_id for r in recs), ids, labels, lengths)
