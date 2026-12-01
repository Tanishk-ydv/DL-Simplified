"""Unit tests for R42-T035 SMS spam preprocessing contract."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestTextPreprocessingContract(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.split_text_fixture(self.fixture)

    def test_training_vocab_unseen_unk_and_tensor_shapes_dtypes(self) -> None:
        self.assertEqual(len(self.fixture["records"]), 6)
        proc = pipeline.TextSequencePreprocessor(seed=42)
        x_train, y_train = proc.fit_transform(self.splits["train"])

        expected_vocab = {
            "<PAD>": 0,
            "<UNK>": 1,
            "apple": 2,
            "blue": 3,
            "dark": 4,
            "green": 5,
            "red": 6,
            "sky": 7,
        }
        self.assertEqual(dict(proc.vocab), expected_vocab)
        self.assertEqual(x_train.dtype, "int64")
        self.assertEqual(y_train.dtype, "int64")
        self.assertEqual(x_train.shape, (4, 2))
        self.assertEqual(y_train.shape, (4,))
        self.assertEqual(
            x_train.tolist(),
            [
                [6, 2],  # t1: red apple
                [5, 2],  # t2: green apple
                [3, 7],  # t3: blue sky
                [4, 7],  # t4: dark sky
            ],
        )
        self.assertEqual(y_train.tolist(), [1, 1, 0, 0])

        # Held-out validation & test map unseen words ("fruit", "cloud") to <UNK>=1
        x_val, y_val = proc.transform(self.splits["validation"])
        self.assertEqual(x_val.dtype, "int64")
        self.assertEqual(x_val.shape, (1, 2))
        self.assertEqual(x_val.tolist(), [[6, 1]])  # t5: red fruit -> [red=6, <UNK>=1]
        self.assertEqual(y_val.tolist(), [1])

        x_test, y_test = proc.transform(self.splits["test"])
        self.assertEqual(x_test.dtype, "int64")
        self.assertEqual(x_test.shape, (1, 2))
        self.assertEqual(x_test.tolist(), [[3, 1]])  # t6: blue cloud -> [blue=3, <UNK>=1]
        self.assertEqual(y_test.tolist(), [0])

        # Vocabulary was never expanded by held-out tokens
        self.assertEqual(dict(proc.vocab), expected_vocab)

    def test_transform_cannot_fit_or_mutate_vocabulary(self) -> None:
        proc = pipeline.TextSequencePreprocessor(seed=42)
        with self.assertRaises(pipeline.PreprocessingContractError):
            proc.transform(self.splits["test"])

        proc.fit(self.splits["train"])
        vocab_before = dict(proc.vocab)
        with self.assertRaises(TypeError):
            proc.vocab["fruit"] = 99  # type: ignore[index]

        proc.transform([{"record_id": "t_novel", "text": "quantum banana", "label": 0}])
        self.assertEqual(dict(proc.vocab), vocab_before)

    def test_deliberate_contamination_fixture_is_rejected(self) -> None:
        proc = pipeline.TextSequencePreprocessor(seed=42).fit(self.splits["train"])
        # Re-using a training record ID in transform() must raise ContaminationError
        contaminated = [
            self.splits["test"][0],
            {"record_id": "t1", "text": "red apple", "label": 1},
        ]
        with self.assertRaises(pipeline.ContaminationError):
            proc.transform(contaminated)


if __name__ == "__main__":
    unittest.main()
