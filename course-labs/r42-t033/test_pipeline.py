"""Unit tests for R42-T033 Fashion-MNIST minimal majority-class baseline."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestMinimalBaselineContract(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.split_fixture_records(self.fixture)

    def test_baseline_fits_only_on_train_and_evaluates_heldout_fixture(self) -> None:
        baseline = pipeline.MajorityClassBaseline(seed=42).fit(self.splits["train"])
        # Training split has two label=0 and one label=1 -> majority class is 0
        self.assertEqual(baseline.majority_class, 0)

        val_metrics = baseline.evaluate(self.splits["validation"])
        self.assertEqual(val_metrics["predictions"], [0])
        self.assertEqual(val_metrics["truth"], [1])
        self.assertAlmostEqual(val_metrics["accuracy"], 0.0)

        test_metrics = baseline.evaluate(self.splits["test"])
        self.assertEqual(test_metrics["predictions"], [0, 0])
        self.assertEqual(test_metrics["truth"], [0, 1])
        self.assertAlmostEqual(test_metrics["accuracy"], 0.5)
        self.assertFalse(test_metrics["real_dataset_claim"])

    def test_changing_heldout_labels_never_alters_fitted_parameters(self) -> None:
        baseline = pipeline.MajorityClassBaseline(seed=42).fit(self.splits["train"])
        flipped_test = copy.deepcopy(self.splits["test"])
        for rec in flipped_test:
            rec["label"] = 1

        metrics = baseline.evaluate(flipped_test)
        # Fitted parameter remains 0 (from train only) even when test labels are all 1
        self.assertEqual(baseline.majority_class, 0)
        self.assertEqual(metrics["predictions"], [0, 0])
        self.assertAlmostEqual(metrics["accuracy"], 0.0)

    def test_unfitted_empty_and_contaminated_inputs_fail_explicitly(self) -> None:
        unfitted = pipeline.MajorityClassBaseline(seed=42)
        with self.assertRaises(pipeline.BaselineContractError):
            unfitted.predict(self.splits["test"])

        with self.assertRaises(pipeline.BaselineContractError):
            pipeline.MajorityClassBaseline(seed=42).fit([])

        fitted = pipeline.MajorityClassBaseline(seed=42).fit(self.splits["train"])
        # Record ID overlap between train and held-out is rejected
        with self.assertRaises(pipeline.BaselineContractError):
            fitted.evaluate([self.splits["train"][0]])

        # Group ID overlap between train and held-out is rejected
        group_leaking = copy.deepcopy(self.splits["test"])
        group_leaking[0]["group_id"] = self.splits["train"][0]["group_id"]
        with self.assertRaises(pipeline.BaselineContractError):
            fitted.evaluate(group_leaking)


if __name__ == "__main__":
    unittest.main()
