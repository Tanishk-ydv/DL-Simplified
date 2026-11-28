import copy
import unittest

import pipeline as p

# Golden result for seed=42 on the SYNTHETIC fixture (pipeline verification only).
EXPECTED = {
    "train": ["r002", "r005"],
    "validation": ["r003", "r006"],
    "test": ["r001", "r004"],
}


class SplitManifestTests(unittest.TestCase):
    def setUp(self):
        self.records = p.load_fixture()

    def test_fixture_contract(self):
        self.assertEqual(len(self.records), 6)
        zeros = [r for r in self.records if r["label"] == 0]
        diag = [r for r in self.records if r["label"] == 1]
        self.assertEqual((len(zeros), len(diag)), (3, 3))
        for r in zeros:
            self.assertTrue(all(v == 0 for row in r["pixels"] for v in row))
        for r in diag:
            for i in range(4):
                for j in range(4):
                    self.assertEqual(r["pixels"][i][j], 255 if i == j else 0)
        self.assertEqual(len({r["record_id"] for r in self.records}), 6)
        self.assertEqual({r["group_id"] for r in self.records}, {"g_a", "g_b", "g_c"})

    def test_exact_record_ids_per_split(self):
        m = p.build_manifest(self.records, seed=42)
        for name, ids in EXPECTED.items():
            self.assertEqual(m["splits"][name]["record_ids"], ids)

    def test_splits_disjoint_and_complete(self):
        m = p.build_manifest(self.records, seed=42)
        sets = [set(m["splits"][s]["record_ids"]) for s in p.SPLITS]
        self.assertEqual(set.union(*sets), {r["record_id"] for r in self.records})
        self.assertEqual(sum(len(s) for s in sets), 6)

    def test_group_isolation(self):
        m = p.build_manifest(self.records, seed=42)
        gmap = {r["record_id"]: r["group_id"] for r in self.records}
        seen = {}
        for s in p.SPLITS:
            for rid in m["splits"][s]["record_ids"]:
                self.assertEqual(seen.setdefault(gmap[rid], s), s)

    def test_repeated_runs_identical(self):
        a = p.dump_manifest(p.build_manifest(self.records, seed=42))
        b = p.dump_manifest(p.build_manifest(p.load_fixture(), seed=42))
        self.assertEqual(a, b)

    def test_manifest_labelled_synthetic(self):
        m = p.build_manifest(self.records)
        self.assertIn("SYNTHETIC", m["note"])

    def test_overlapping_record_id_rejected(self):
        m = p.build_manifest(self.records)
        bad = copy.deepcopy(m)
        bad["splits"]["test"]["record_ids"].append("r002")
        with self.assertRaises(p.SplitError):
            p.validate_manifest(bad, self.records)

    def test_overlapping_group_rejected(self):
        m = p.build_manifest(self.records)
        bad = copy.deepcopy(m)
        bad["splits"]["test"]["groups"].append("g_b")
        with self.assertRaises(p.SplitError):
            p.validate_manifest(bad, self.records)

    def test_group_split_across_sets_rejected(self):
        m = p.build_manifest(self.records)
        bad = copy.deepcopy(m)
        bad["splits"]["train"]["record_ids"].remove("r002")
        bad["splits"]["test"]["record_ids"].append("r002")
        with self.assertRaises(p.SplitError):
            p.validate_manifest(bad, self.records)

    def test_missing_record_rejected(self):
        m = p.build_manifest(self.records)
        bad = copy.deepcopy(m)
        bad["splits"]["train"]["record_ids"].remove("r005")
        with self.assertRaises(p.SplitError):
            p.validate_manifest(bad, self.records)

    def test_duplicate_record_id_rejected(self):
        recs = copy.deepcopy(self.records)
        recs[1]["record_id"] = recs[0]["record_id"]
        with self.assertRaises(p.SplitError):
            p.build_manifest(recs)

    def test_bad_pixels_and_labels_rejected(self):
        recs = copy.deepcopy(self.records)
        recs[0]["pixels"][0][0] = 256
        with self.assertRaises(p.SplitError):
            p.validate_records(recs)
        recs = copy.deepcopy(self.records)
        recs[0]["label"] = 2
        with self.assertRaises(p.SplitError):
            p.validate_records(recs)

    def test_too_few_groups_rejected(self):
        with self.assertRaises(p.SplitError):
            p.build_manifest(self.records, n_val_groups=2, n_test_groups=1)

    def test_deliberately_changed_expectation_is_detected(self):
        m = p.build_manifest(self.records, seed=42)
        wrong = dict(EXPECTED, train=["r001", "r005"])
        self.assertNotEqual(m["splits"]["train"]["record_ids"], wrong["train"])


if __name__ == "__main__":
    unittest.main()
