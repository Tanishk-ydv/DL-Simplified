"""Unit tests for pipeline.py. SYNTHETIC data, CPU only, offline, fixed seed.

These verify the validator pipeline; they are NOT evidence of model or
real-world performance on Kuzushiji-MNIST.
"""
import copy
import json
import random
import unittest
from pathlib import Path

import pipeline as pl

HERE = Path(__file__).parent
SEED = 20260101
EXPECTED = json.loads((HERE / "expected_results.json").read_text(encoding="utf-8"))


def good(rid="x-1", gid="g", label=0):
    return {"record_id": rid, "group_id": gid, "pixels": [[0] * 4 for _ in range(4)], "label": label}


def tuples(report):
    return [f.as_tuple() for f in report.failures]


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.data = pl.load_fixture()

    def test_fixture_is_labelled_synthetic(self):
        self.assertIs(self.data["synthetic"], True)
        self.assertIn("NOT Kuzushiji-MNIST", self.data["_comment"])

    def test_fixture_literal_content(self):
        recs = self.data["records"]
        self.assertEqual(len(recs), 6)
        zeros = [r for r in recs if r["label"] == 0]
        diags = [r for r in recs if r["label"] == 1]
        self.assertEqual((len(zeros), len(diags)), (3, 3))
        for r in zeros:
            self.assertTrue(all(v == 0 for row in r["pixels"] for v in row))
        for r in diags:
            for i in range(4):
                for j in range(4):
                    self.assertEqual(r["pixels"][i][j], 255 if i == j else 0)
        self.assertEqual(len({r["record_id"] for r in recs}), 6)

    def test_valid_fixture_passes_and_matches_golden(self):
        report = pl.validate_records(self.data["records"])
        exp = EXPECTED["valid_fixture"]
        self.assertTrue(report.ok, tuples(report))
        self.assertEqual(report.n_records, exp["n_records"])
        self.assertEqual(len(report.failures), exp["n_failures"])
        self.assertEqual({r["record_id"]: r["label"] for r in self.data["records"]},
                         exp["labels_by_record"])
        self.assertEqual(len(pl.validate_splits(self.data["records"], self.data["splits"])),
                         exp["split_failures"])

    def test_splits_are_group_disjoint_and_explicit(self):
        sp = self.data["splits"]
        self.assertEqual(set(sp), set(pl.SPLIT_NAMES))
        seen = [g for name in pl.SPLIT_NAMES for g in sp[name]]
        self.assertEqual(len(seen), len(set(seen)))


class FailureTests(unittest.TestCase):
    def test_bad_batch_matches_golden_and_drops_nothing(self):
        batch = EXPECTED["bad_batch"]
        report = pl.validate_records(batch["records"])
        self.assertEqual(report.n_records, batch["n_records"])  # nothing dropped
        self.assertEqual([list(t) for t in tuples(report)], batch["failures"])

    def test_missing_record_id(self):
        r = good(); del r["record_id"]
        self.assertEqual(tuples(pl.validate_records([r])),
                         [("<index 0>", "record_id", "missing required field")])

    def test_empty_and_non_string_ids(self):
        rep = pl.validate_records([good(rid="  "), good(rid=7, gid=""), good(rid="ok", gid=3)])
        fields = [(f.field, f.reason.split(" (")[0]) for f in rep.failures]
        self.assertIn(("record_id", "must not be empty or whitespace"), fields)
        self.assertIn(("record_id", "must be a string"), fields)
        self.assertIn(("group_id", "must not be empty or whitespace"), fields)
        self.assertIn(("group_id", "must be a string"), fields)

    def test_malformed_label_variants(self):
        for bad in ("1", 1.0, True, None, 2, -1):
            with self.subTest(label=bad):
                rep = pl.validate_records([good(label=bad)])
                self.assertEqual(len(rep.failures), 1)
                self.assertEqual(rep.failures[0].field, "label")

    def test_malformed_pixels_variants(self):
        cases = {
            "not a list": "0000",
            "3 rows": [[0] * 4] * 3,
            "ragged row": [[0] * 4, [0] * 3, [0] * 4, [0] * 4],
            "row not list": [[0] * 4, "abcd", [0] * 4, [0] * 4],
            "negative": [[-1, 0, 0, 0]] + [[0] * 4] * 3,
            "float nan": [[float("nan"), 0, 0, 0]] + [[0] * 4] * 3,
            "bool": [[True, 0, 0, 0]] + [[0] * 4] * 3,
            "None": [[None, 0, 0, 0]] + [[0] * 4] * 3,
        }
        for name, pixels in cases.items():
            with self.subTest(case=name):
                r = good(); r["pixels"] = pixels
                rep = pl.validate_records([r])
                self.assertFalse(rep.ok)
                self.assertTrue(all(f.field == "pixels" and f.record_id == "x-1" for f in rep.failures))

    def test_duplicate_record_id_points_to_first(self):
        rep = pl.validate_records([good("a"), good("b"), good("a")])
        self.assertEqual(tuples(rep), [("a", "record_id", "duplicate record_id (first seen at index 0)")])

    def test_unexpected_field_and_non_mapping(self):
        r = good(); r["extra"] = 1
        rep = pl.validate_records([r, "oops"])
        self.assertEqual(tuples(rep), [("x-1", "extra", "unexpected field"),
                                       ("<index 1>", "record", "record is not a mapping (got str)")])

    def test_shuffled_order_keeps_same_failure_set(self):
        recs = copy.deepcopy(EXPECTED["bad_batch"]["records"])
        base = {(rid, fld) for rid, fld, _ in tuples(pl.validate_records(recs))}
        rng = random.Random(SEED)
        for _ in range(5):
            rng.shuffle(recs)
            rep = pl.validate_records(recs)
            self.assertEqual(rep.n_records, len(recs))
            self.assertEqual({(rid, fld) for rid, fld, _ in tuples(rep) if not rid.startswith("<index")},
                             {(rid, fld) for rid, fld in base if not rid.startswith("<index")})


class SplitTests(unittest.TestCase):
    def test_group_leakage_detected(self):
        recs = [good("a", "g1"), good("b", "g2"), good("c", "g3")]
        fs = pl.validate_splits(recs, {"train": ["g1", "g2"], "validation": ["g2"], "test": ["g3"]})
        self.assertTrue(any("leakage" in f.reason for f in fs))

    def test_unassigned_group_and_bad_names(self):
        recs = [good("a", "g1"), good("b", "g9")]
        fs = pl.validate_splits(recs, {"train": ["g1"], "validation": ["g1x"], "test": ["g1"]})
        self.assertTrue(any(f.record_id == "b" and "not assigned" in f.reason for f in fs))
        bad = pl.validate_splits(recs, {"train": ["g1"]})
        self.assertEqual(bad[0].field, "splits")


class CliTests(unittest.TestCase):
    def test_main_exit_zero_on_valid_fixture(self):
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()) as buf:
            code = pl.main()
        self.assertEqual(code, 0)
        self.assertIn("SYNTHETIC", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
