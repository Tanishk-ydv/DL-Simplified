"""Unit tests for R42-T031 Kuzushiji-MNIST data contract validator."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestKuzushijiSchemaContract(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.records = self.fixture["records"]

    def test_valid_synthetic_fixture_passes_and_splits_are_disjoint(self) -> None:
        self.assertTrue(self.fixture["synthetic"])
        self.assertEqual(len(self.records), 6)

        failures = pipeline.validate_records(self.records, raise_on_error=True)
        self.assertEqual(failures, [])

        zeros = [r for r in self.records if r["label"] == 0]
        ones = [r for r in self.records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(ones), 3)
        for rec in zeros:
            self.assertEqual(rec["pixels"], [[0, 0, 0, 0]] * 4)
        for rec in ones:
            for i in range(4):
                for j in range(4):
                    expected = 255 if i == j else 0
                    self.assertEqual(rec["pixels"][i][j], expected)

        splits = pipeline.split_records_explicit(self.records, self.fixture["splits"])
        self.assertEqual(len(splits["train"]), 2)
        self.assertEqual(len(splits["validation"]), 2)
        self.assertEqual(len(splits["test"]), 2)

        train_ids = {r["record_id"] for r in splits["train"]}
        val_ids = {r["record_id"] for r in splits["validation"]}
        test_ids = {r["record_id"] for r in splits["test"]}
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

    def test_missing_id_malformed_fields_and_duplicate_id_reported_without_dropping(self) -> None:
        bad_records = [
            # 0: Missing record_id
            {
                "group_id": "grp_1",
                "pixels": [[0, 0, 0, 0]] * 4,
                "label": 0,
            },
            # 1: Malformed text label and out-of-range / wrong-shape pixels
            {
                "record_id": "bad_tensor_and_label",
                "group_id": "grp_2",
                "pixels": [[0, 300], [0, 0]],
                "label": "zero",
            },
            # 2: Malformed non-numeric pixel value
            {
                "record_id": "bad_pixel_type",
                "group_id": "grp_3",
                "pixels": [
                    ["NaN", 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                ],
                "label": 1,
            },
            # 3: Valid first copy of duplicate ID
            copy.deepcopy(self.records[0]),
            # 4: Duplicate record_id + missing group_id
            {
                "record_id": self.records[0]["record_id"],
                "pixels": [[0, 0, 0, 0]] * 4,
                "label": 0,
            },
        ]

        summary = pipeline.summarize_validation(bad_records)
        self.assertEqual(summary["total_records_inspected"], 5)
        self.assertFalse(summary["is_valid"])

        failures = pipeline.validate_records(bad_records)
        reported = {(f.record_id, f.field) for f in failures}
        self.assertIn(("<missing_id@0>", "record_id"), reported)
        self.assertIn(("bad_tensor_and_label", "pixels"), reported)
        self.assertIn(("bad_tensor_and_label", "label"), reported)
        self.assertIn(("bad_pixel_type", "pixels"), reported)
        self.assertIn((self.records[0]["record_id"], "record_id"), reported)
        self.assertIn((self.records[0]["record_id"], "group_id"), reported)

        dup_reasons = [
            f.reason
            for f in failures
            if f.record_id == self.records[0]["record_id"] and f.field == "record_id"
        ]
        self.assertEqual(len(dup_reasons), 1)
        self.assertIn("Duplicate", dup_reasons[0])

        with self.assertRaises(pipeline.SchemaValidationError) as ctx:
            pipeline.validate_records(bad_records, raise_on_error=True)
        self.assertEqual(len(ctx.exception.failures), len(failures))

    def test_cross_split_group_leakage_is_rejected(self) -> None:
        leaking_records = copy.deepcopy(self.records)
        leaking_records[1]["group_id"] = leaking_records[0]["group_id"]
        with self.assertRaises(ValueError):
            pipeline.split_records_explicit(leaking_records, self.fixture["splits"])


if __name__ == "__main__":
    unittest.main()
