"""Unit tests for R42-T034 Speech Commands audio metric verification."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline


class TestAudioMetricVerification(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.split_audio_fixture(self.fixture)

    def test_explicit_metric_example_and_independent_cross_check(self) -> None:
        # Required reference example from issue specification:
        # truth=[1,1,0,0], prediction=[1,0,1,0] -> precision=0.5, recall=0.5
        truth = [1, 1, 0, 0]
        pred = [1, 0, 1, 0]

        for avg in ("binary", "macro"):
            primary = pipeline.compute_classification_metrics(truth, pred, average=avg, zero_division=0.0)
            reference = pipeline.cross_check_metrics_independent(truth, pred, average=avg, zero_division=0.0)
            self.assertAlmostEqual(primary["precision"], 0.5, places=12)
            self.assertAlmostEqual(primary["recall"], 0.5, places=12)
            self.assertAlmostEqual(primary["f1"], 0.5, places=12)
            self.assertAlmostEqual(primary["accuracy"], 0.5, places=12)
            for key in ("precision", "recall", "f1", "accuracy"):
                self.assertAlmostEqual(primary[key], reference[key], places=12)

    def test_zero_denominator_and_averaging_behavior(self) -> None:
        # All-zero predictions -> tp + fp == 0 (zero denominator for precision)
        truth = [1, 0, 1, 0]
        pred_none_pos = [0, 0, 0, 0]
        metrics_zero = pipeline.compute_classification_metrics(
            truth, pred_none_pos, average="binary", zero_division=0.0
        )
        self.assertEqual(metrics_zero["precision"], 0.0)
        self.assertEqual(metrics_zero["recall"], 0.0)
        self.assertEqual(metrics_zero["f1"], 0.0)

        with self.assertRaises(ZeroDivisionError):
            pipeline.compute_classification_metrics(
                truth, pred_none_pos, average="binary", zero_division="raise"
            )

        # Macro averaging differs from binary when class 0 and class 1 behave asymmetrically
        macro = pipeline.compute_classification_metrics(
            truth, pred_none_pos, average="macro", zero_division=0.0
        )
        ref_macro = pipeline.cross_check_metrics_independent(
            truth, pred_none_pos, average="macro", zero_division=0.0
        )
        # Class 0 precision=0.5, recall=1.0, f1=2/3; Class 1 precision=0.0, recall=0.0, f1=0.0
        self.assertAlmostEqual(macro["precision"], 0.25, places=12)
        self.assertAlmostEqual(macro["recall"], 0.5, places=12)
        self.assertAlmostEqual(macro["f1"], 1.0 / 3.0, places=12)
        for key in ("precision", "recall", "f1", "accuracy"):
            self.assertAlmostEqual(macro[key], ref_macro[key], places=12)

    def test_audio_fixture_contract_and_failure_cases(self) -> None:
        self.assertEqual(len(self.fixture["records"]), 6)
        test_records = self.splits["test"]
        preds = pipeline.predict_energy_smoke_rule(test_records)
        truth = [r["label"] for r in test_records]
        metrics = pipeline.compute_classification_metrics(truth, preds, average="binary")
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)

        # Mismatched prediction length fails
        with self.assertRaises(pipeline.MetricContractError):
            pipeline.compute_classification_metrics([1, 0], [1])

        # Wrong sample_rate or wrong waveform length fails
        bad_sr = copy.deepcopy(self.fixture["records"])
        bad_sr[0]["sample_rate"] = 16000
        with self.assertRaises(pipeline.MetricContractError):
            pipeline.validate_audio_records(bad_sr)

        bad_len = copy.deepcopy(self.fixture["records"])
        bad_len[0]["samples"] = [0, 0, 0]
        with self.assertRaises(pipeline.MetricContractError):
            pipeline.validate_audio_records(bad_len)


if __name__ == "__main__":
    unittest.main()
