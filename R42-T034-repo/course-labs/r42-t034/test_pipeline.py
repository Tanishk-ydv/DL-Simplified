import unittest
from copy import deepcopy

import pipeline as P


class TestMetrics(unittest.TestCase):
    def test_classification_binary_example(self):
        p, r, f = P.precision_recall_f1([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(p, 0.5)
        self.assertAlmostEqual(r, 0.5)
        self.assertAlmostEqual(f, 0.5)

    def test_averaging_modes_on_example(self):
        t, q = [1, 1, 0, 0], [1, 0, 1, 0]
        for avg in ("macro", "micro"):
            p, r, f = P.precision_recall_f1(t, q, average=avg)
            self.assertAlmostEqual(p, 0.5, msg=avg)
            self.assertAlmostEqual(r, 0.5, msg=avg)

    def test_macro_differs_from_micro(self):
        t, q = [0, 0, 0, 1], [0, 0, 0, 0]
        mp, _, _ = P.precision_recall_f1(t, q, average="macro")
        ip, _, _ = P.precision_recall_f1(t, q, average="micro")
        self.assertAlmostEqual(mp, 0.375)  # (3/4 + 0)/2
        self.assertAlmostEqual(ip, 0.75)   # 3/4

    def test_zero_denominator_default_zero(self):
        # no positive predictions -> precision denominator 0
        p, r, f = P.precision_recall_f1([1, 1, 0], [0, 0, 0])
        self.assertEqual((p, r, f), (0.0, 0.0, 0.0))

    def test_zero_denominator_custom_and_raise(self):
        p, _, _ = P.precision_recall_f1([1, 1, 0], [0, 0, 0], zero_division=1.0)
        self.assertEqual(p, 1.0)
        with self.assertRaises(ZeroDivisionError):
            P.precision_recall_f1([1, 1, 0], [0, 0, 0], zero_division="raise")

    def test_regression_mae(self):
        self.assertAlmostEqual(P.mae([1, 2, 3], [1, 3, 2]), 2 / 3)

    def test_metric_failures(self):
        with self.assertRaises(ValueError):
            P.mae([1, 2], [1])
        with self.assertRaises(ValueError):
            P.precision_recall_f1([], [])
        with self.assertRaises(ValueError):
            P.precision_recall_f1([1], [1], average="weighted")


class TestFixture(unittest.TestCase):
    def setUp(self):
        self.data = P.load_fixture()

    def test_literal_fixture(self):
        recs = self.data["records"]
        self.assertEqual(len(recs), 6)
        self.assertEqual(len({r["record_id"] for r in recs}), 6)
        zeros = [r for r in recs if r["label"] == 0]
        alts = [r for r in recs if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(alts), 3)
        for r in zeros:
            self.assertEqual(r["samples"], [0] * 8)
        for r in alts:
            self.assertEqual(r["samples"], [-1, 1, -1, 1, -1, 1, -1, 1])
        for r in recs:
            self.assertEqual(r["sample_rate"], 8000)
            self.assertEqual(tuple(r.keys()), P.SCHEMA)
        self.assertIn("SYNTHETIC", self.data["dataset_note"])

    def test_splits_disjoint_and_complete(self):
        parts = P.split_records(self.data)
        ids = [r["record_id"] for s in parts.values() for r in s]
        self.assertEqual(len(ids), 6)
        self.assertEqual(len(set(ids)), 6)
        groups = [{r["group_id"] for r in s} for s in parts.values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        self.assertEqual(set(parts), {"train", "validation", "test"})

    def test_baseline_on_test_split(self):
        test = P.split_records(self.data)["test"]
        truth = [r["label"] for r in test]
        pred = [P.predict(r) for r in test]
        self.assertEqual(P.precision_recall_f1(truth, pred), (1.0, 1.0, 1.0))
        self.assertEqual(P.mae(truth, pred), 0.0)  # pipeline verification only

    def test_seeded_shuffle_deterministic(self):
        a = [r["record_id"] for r in P.shuffled(self.data["records"])]
        b = [r["record_id"] for r in P.shuffled(self.data["records"])]
        self.assertEqual(a, b)

    def test_validation_failures(self):
        recs = self.data["records"]
        sp = self.data["splits"]
        bad = deepcopy(recs); bad[1]["record_id"] = bad[0]["record_id"]
        with self.assertRaises(ValueError): P.validate_records(bad, sp)
        bad = deepcopy(recs); bad[0]["samples"] = [0] * 7
        with self.assertRaises(ValueError): P.validate_records(bad, sp)
        bad = deepcopy(recs); bad[0]["label"] = 2
        with self.assertRaises(ValueError): P.validate_records(bad, sp)
        bad = deepcopy(recs); del bad[0]["group_id"]
        with self.assertRaises(ValueError): P.validate_records(bad, sp)
        with self.assertRaises(ValueError):
            P.validate_records(recs, {"train": ["g0", "g1"], "test": ["g1", "g2"]})
        with self.assertRaises(ValueError): P.validate_records([], sp)


if __name__ == "__main__":
    unittest.main()
