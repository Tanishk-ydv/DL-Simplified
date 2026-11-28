import unittest
import pipeline as p


class TestBaseline(unittest.TestCase):
    def setUp(self):
        self.records = p.load_fixture()
        self.parts = p.split_records(self.records, p.load_splits())

    def test_fixture_contract(self):
        self.assertEqual(len(self.records), 6)
        self.assertEqual(sum(r["label"] == 0 for r in self.records), 3)
        for r in self.records:
            vals = set(r["pixels"])
            self.assertEqual(vals, {0} if r["label"] == 0 else {0, 255})
            if r["label"] == 1:
                self.assertEqual([i for i, v in enumerate(r["pixels"]) if v], [0, 5, 10, 15])

    def test_splits_disjoint_and_complete(self):
        ids = [r["record_id"] for s in self.parts.values() for r in s]
        self.assertEqual(sorted(ids), sorted(r["record_id"] for r in self.records))
        self.assertEqual([len(self.parts[k]) for k in ("train", "validation", "test")], [3, 1, 2])

    def test_majority_from_train_only(self):
        self.assertEqual(p.fit_majority(self.parts["train"]), 0)

    def test_concrete_results(self):
        res = p.run()
        self.assertEqual(res["validation_accuracy"], 0.0)
        self.assertEqual(res["test_accuracy"], 0.5)

    def test_tie_breaks_to_smallest_label(self):
        tie = [{"label": 1}, {"label": 0}]
        self.assertEqual(p.fit_majority(tie), 0)

    def test_empty_train_fails(self):
        with self.assertRaises(ValueError):
            p.fit_majority([])

    def test_duplicate_id_fails(self):
        with self.assertRaises(ValueError):
            p.validate(self.records + [dict(self.records[0])])

    def test_bad_pixels_fail(self):
        bad = dict(self.records[0], pixels=[0] * 15)
        with self.assertRaises(ValueError):
            p.validate([bad])
        bad = dict(self.records[0], pixels=[300] + [0] * 15)
        with self.assertRaises(ValueError):
            p.validate([bad])

    def test_group_leakage_fails(self):
        with self.assertRaises(ValueError):
            p.split_records(self.records, {"train": ["G1", "G2"], "test": ["G1", "G3", "G4"]})

    def test_unassigned_group_fails(self):
        with self.assertRaises(ValueError):
            p.split_records(self.records, {"train": ["G1"]})

    def test_accuracy_mismatch_fails(self):
        with self.assertRaises(ValueError):
            p.accuracy([0], [0, 1])


if __name__ == "__main__":
    unittest.main()
