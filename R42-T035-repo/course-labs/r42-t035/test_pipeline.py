"""Unit tests for R42-T035. Synthetic fixture: pipeline verification only."""
import inspect
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

import pipeline as p

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixture"
EXPECTED = json.loads((FIX / "expected.json").read_text(encoding="utf-8"))
SEED = 0  # fixed seed for the only randomised test (held-out order shuffle)


def load():
    records = p.load_records(FIX / "records.csv")
    splits = p.Splits.from_assignments(records, p.load_split_assignments(FIX / "splits.csv"))
    return records, splits


def write_csv(directory, name, text):
    path = Path(directory) / name
    path.write_text(text, encoding="utf-8")
    return path


class TestFixtureContract(unittest.TestCase):
    def test_literal_fixture_matches_task_statement(self):
        records, _ = load()
        self.assertEqual([r.record_id for r in records], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual([r.text for r in records],
                         ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"])
        self.assertEqual([r.label for r in records], [1, 1, 0, 0, 1, 0])

    def test_schema_header(self):
        first = (FIX / "records.csv").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(first, "record_id,text,label")

    def test_explicit_split_separation(self):
        _, s = load()
        self.assertEqual([r.record_id for r in s.train], ["t1", "t2", "t3", "t4"])
        self.assertEqual([r.record_id for r in s.validation], ["t5"])
        self.assertEqual([r.record_id for r in s.test], ["t6"])


class TestEncoding(unittest.TestCase):
    def setUp(self):
        _, self.splits = load()
        self.pipe = p.TextPipeline().fit(self.splits)

    def test_vocabulary_is_training_only(self):
        self.assertEqual(dict(self.pipe.vocabulary), EXPECTED["vocabulary"])
        self.assertEqual(self.pipe.vocab_size, 8)
        self.assertNotIn("fruit", self.pipe.vocabulary)   # validation-only token
        self.assertNotIn("cloud", self.pipe.vocabulary)   # test-only token
        self.assertEqual((p.PAD_ID, p.UNK_ID), (0, 1))
        self.assertEqual(self.pipe.max_len, EXPECTED["max_len"])

    def test_values_dtype_shape_per_split(self):
        for name in ("train", "validation", "test"):
            exp = EXPECTED[name]
            batch = self.pipe.transform(getattr(self.splits, name))
            with self.subTest(split=name):
                self.assertEqual(batch.record_ids, tuple(exp["record_ids"]))
                self.assertEqual(batch.input_ids.tolist(), exp["input_ids"])
                self.assertEqual(batch.labels.tolist(), exp["labels"])
                self.assertEqual(batch.lengths.tolist(), exp["lengths"])
                self.assertEqual(batch.input_ids.shape, tuple(exp["shape"]))
                self.assertEqual(batch.input_ids.dtype, np.dtype(exp["dtype"]))
                self.assertEqual(batch.labels.dtype, np.dtype("int64"))
                self.assertEqual(batch.unk_count, exp["unk_count"])

    def test_unseen_token_maps_to_explicit_unk_id(self):
        val = self.pipe.transform(self.splits.validation)
        self.assertEqual(val.input_ids[0].tolist(), [2, p.UNK_ID])  # "red"=2, "fruit"->UNK
        test = self.pipe.transform(self.splits.test)
        self.assertEqual(test.input_ids[0].tolist(), [5, p.UNK_ID])  # "blue"=5, "cloud"->UNK

    def test_padding_and_truncation(self):
        short = p.TextPipeline(max_len=3).fit(self.splits)
        b = short.transform([p.Record("x1", "red", 1), p.Record("x2", "red apple blue sky", 0)])
        self.assertEqual(b.input_ids.tolist(), [[2, 0, 0], [2, 3, 5]])
        self.assertEqual(b.lengths.tolist(), [1, 3])

    def test_empty_transform_has_shape(self):
        b = self.pipe.transform([])
        self.assertEqual(b.input_ids.shape, (0, 2))
        self.assertEqual(b.input_ids.dtype, np.dtype("int64"))

    def test_whitespace_only_tokenisation(self):
        self.assertEqual(p.tokenize("  red \t apple\n"), ["red", "apple"])
        self.assertEqual(p.tokenize("Red"), ["Red"])  # case-sensitive by contract


class TestNoLeakage(unittest.TestCase):
    def setUp(self):
        _, self.splits = load()

    def test_public_interface_has_no_fit_on_transform_path(self):
        public = sorted(n for n in dir(p.TextPipeline) if not n.startswith("_"))
        self.assertEqual(public, ["fit", "is_fitted", "max_len", "transform", "vocab_size", "vocabulary"])
        self.assertEqual(list(inspect.signature(p.TextPipeline.transform).parameters), ["self", "records"])
        self.assertEqual(list(inspect.signature(p.TextPipeline.fit).parameters), ["self", "splits"])

    def test_transform_never_changes_vocabulary(self):
        pipe = p.TextPipeline().fit(self.splits)
        before = dict(pipe.vocabulary)
        pipe.transform(self.splits.validation)
        pipe.transform(self.splits.test)
        pipe.transform([p.Record("n1", "brand new words here", 0)])
        self.assertEqual(dict(pipe.vocabulary), before)
        self.assertEqual(pipe.vocab_size, 8)

    def test_vocabulary_is_read_only(self):
        pipe = p.TextPipeline().fit(self.splits)
        with self.assertRaises(TypeError):
            pipe.vocabulary["fruit"] = 99

    def test_fit_rejects_raw_heldout_records(self):
        with self.assertRaises(TypeError):
            p.TextPipeline().fit(list(self.splits.validation))
        with self.assertRaises(TypeError):
            p.TextPipeline().fit(list(self.splits.test))

    def test_transform_before_fit_fails(self):
        with self.assertRaises(p.NotFittedError):
            p.TextPipeline().transform(self.splits.train)
        with self.assertRaises(p.NotFittedError):
            _ = p.TextPipeline().vocabulary

    def test_heldout_order_does_not_matter_seeded(self):
        pipe = p.TextPipeline().fit(self.splits)
        recs = list(self.splits.train) + list(self.splits.validation) + list(self.splits.test)
        base = pipe.transform(recs)
        shuffled = recs[:]
        random.Random(SEED).shuffle(shuffled)
        out = pipe.transform(shuffled)
        by_id = {rid: out.input_ids[i].tolist() for i, rid in enumerate(out.record_ids)}
        for i, rid in enumerate(base.record_ids):
            self.assertEqual(by_id[rid], base.input_ids[i].tolist())

    def test_refit_is_deterministic(self):
        a = p.TextPipeline().fit(self.splits)
        b = p.TextPipeline().fit(self.splits)
        self.assertEqual(dict(a.vocabulary), dict(b.vocabulary))


class TestContaminationRejected(unittest.TestCase):
    def test_contamination_fixture_file_rejected(self):
        records = p.load_records(FIX / "records.csv")
        assignments = p.load_split_assignments(FIX / "contaminated_splits.csv")
        with self.assertRaises(p.ContaminationError):
            p.Splits.from_assignments(records, assignments)

    def test_same_id_in_train_and_validation_rejected(self):
        recs, _ = load()
        with self.assertRaises(p.ContaminationError):
            p.Splits(train=recs[:4], validation=[recs[4], recs[0]], test=[recs[5]])

    def test_same_text_new_id_across_splits_rejected(self):
        recs, _ = load()
        dup = p.Record("t7", "red apple", 1)  # text of t1 (train) leaked to test
        with self.assertRaises(p.ContaminationError):
            p.Splits(train=recs[:4], validation=[recs[4]], test=[recs[5], dup])

    def test_text_match_ignores_whitespace_differences(self):
        recs, _ = load()
        dup = p.Record("t8", "red   apple ", 1)
        with self.assertRaises(p.ContaminationError):
            p.Splits(train=recs[:4], validation=[recs[4]], test=[dup])


class TestInputValidation(unittest.TestCase):
    def test_bad_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            cases = {
                "bad_header": "id,text,label\nt1,red apple,1\n",
                "bad_label": "record_id,text,label\nt1,red apple,2\n",
                "duplicate_id": "record_id,text,label\nt1,red apple,1\nt1,blue sky,0\n",
                "short_row": "record_id,text,label\nt1,red apple\n",
            }
            for name, body in cases.items():
                with self.subTest(case=name), self.assertRaises(p.SchemaError):
                    p.load_records(write_csv(d, name + ".csv", body))
            with self.assertRaises(p.SchemaError):
                p.load_split_assignments(write_csv(d, "s.csv", "record_id,split\nt1,dev\n"))

    def test_record_validation(self):
        for args in [("", "a b", 1), ("x", "   ", 1), ("x", "a", 2), ("x", "a", True), ("x", "a", "1")]:
            with self.subTest(args=args), self.assertRaises(p.SchemaError):
                p.Record(*args)

    def test_split_assignment_validation(self):
        recs, _ = load()
        with self.assertRaises(p.SchemaError):   # record with no split
            p.Splits.from_assignments(recs, [(r.record_id, "train") for r in recs[:5]])
        with self.assertRaises(p.SchemaError):   # unknown id
            p.Splits.from_assignments(recs, [("zz", "train")])
        with self.assertRaises(p.SchemaError):   # empty train
            p.Splits(train=[], validation=recs[:1], test=recs[1:2])

    def test_reserved_token_rejected_at_fit(self):
        s = p.Splits(train=[p.Record("a", "red <unk>", 1)], validation=[], test=[])
        with self.assertRaises(p.SchemaError):
            p.TextPipeline().fit(s)


if __name__ == "__main__":
    unittest.main()
