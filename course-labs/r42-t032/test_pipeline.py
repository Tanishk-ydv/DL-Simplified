"""Unit tests for R42-T032 leakage-free split manifest."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestSplitManifestLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.records = self.fixture["records"]

    def test_deterministic_disjoint_manifest_across_repeated_runs(self) -> None:
        manifest_a = pipeline.build_split_manifest(self.records, seed=42)
        manifest_b = pipeline.build_split_manifest(self.records, seed=42)
        self.assertEqual(manifest_a, manifest_b)

        train_ids = set(manifest_a["splits"]["train"])
        val_ids = set(manifest_a["splits"]["validation"])
        test_ids = set(manifest_a["splits"]["test"])
        self.assertEqual(len(train_ids) + len(val_ids) + len(test_ids), 6)
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

        pipeline.validate_manifest(manifest_a, self.records)

    def test_overlapping_record_ids_and_group_ids_are_rejected(self) -> None:
        manifest = pipeline.build_split_manifest(self.records, seed=42)

        # Deliberately overlap a record_id across train and test
        overlapping_records = copy.deepcopy(manifest)
        overlapping_records["splits"]["test"].append(overlapping_records["splits"]["train"][0])
        with self.assertRaises(pipeline.LeakageError):
            pipeline.validate_manifest(overlapping_records, self.records)

        # Deliberately put two records with the same group_id in different splits
        grouped_records = copy.deepcopy(self.records)
        first_val_id = manifest["splits"]["validation"][0]
        first_train_id = manifest["splits"]["train"][0]
        train_group = next(r["group_id"] for r in grouped_records if r["record_id"] == first_train_id)
        for rec in grouped_records:
            if rec["record_id"] == first_val_id:
                rec["group_id"] = train_group
        with self.assertRaises(pipeline.LeakageError):
            pipeline.validate_manifest(manifest, grouped_records)

        # Building from grouped records keeps shared group members in the same split
        grouped_manifest = pipeline.build_split_manifest(grouped_records, seed=42)
        pipeline.validate_manifest(grouped_manifest, grouped_records)

    def test_chronological_time_series_splits_and_leakage_rejection(self) -> None:
        timed_records = copy.deepcopy(self.records)
        # Assign out-of-order input list with explicit timestamps
        timestamps = [60, 20, 40, 10, 50, 30]
        for rec, ts in zip(timed_records, timestamps):
            rec["timestamp"] = ts

        manifest = pipeline.build_chronological_manifest(timed_records)
        self.assertEqual(manifest["splits"]["train"], ["cifar_04", "cifar_02"])
        self.assertEqual(manifest["splits"]["validation"], ["cifar_06", "cifar_03"])
        self.assertEqual(manifest["splits"]["test"], ["cifar_05", "cifar_01"])

        # Swapping a later test record into train violates chronological order
        bad_manifest = copy.deepcopy(manifest)
        bad_manifest["splits"]["train"][0], bad_manifest["splits"]["test"][0] = (
            bad_manifest["splits"]["test"][0],
            bad_manifest["splits"]["train"][0],
        )
        with self.assertRaises(pipeline.LeakageError):
            pipeline.validate_manifest(bad_manifest, timed_records, check_chronological=True)


if __name__ == "__main__":
    unittest.main()
