"""Regression tests for the schema-compiled JSONL parser (W5.2).

Every case pins behaviour that was byte-identical between the original flatten-per-row parser and the
compiled fast path: the same rows are accepted with the same values, and the same rows raise ValueError.
"""
import json
from pathlib import Path
import tempfile
import unittest

from baselines.data import RowReader, SchemaChanged, flatten, read_dataset


def row(index, inputs, answer=1.0, identity=None):
    return {"id": identity or "r%d" % index, "inputs": inputs, "answer": answer}


def write(rows):
    handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
    for item in rows:
        handle.write((item if isinstance(item, str) else json.dumps(item)) + "\n")
    handle.close()
    return Path(handle.name)


class ParserEquivalenceTests(unittest.TestCase):
    def parse(self, rows, expected=None, task="regression", classes=None):
        path = write(rows)
        try:
            return read_dataset(path, task, classes, expected)
        finally:
            path.unlink()

    def test_values_match_flatten_for_every_row(self):
        rows = [row(0, {"features": [1, 2.5]}), row(1, {"features": [3, 4]})]
        data = self.parse(rows)
        self.assertEqual(data["x"].tolist(), [[1.0, 2.5], [3.0, 4.0]])
        self.assertEqual(data["paths"], flatten(rows[0]["inputs"])[0])
        self.assertEqual(data["paths"], RowReader.from_paths(data["paths"]).paths)
        self.assertEqual(data["y"].dtype.kind, "f")

    def test_int_and_float_leaves_become_float64(self):
        data = self.parse([row(0, {"a": 1}), row(1, {"a": 2.5})])
        self.assertEqual(data["x"].dtype.kind, "f")
        self.assertEqual(data["x"][:, 0].tolist(), [1.0, 2.5])

    def test_empty_containers_do_not_change_the_schema(self):
        # An empty container contributes no path, so these rows are all schema-compatible.
        for first, second in ((row(0, {"a": [], "b": 1.0}), row(1, {"b": 2.0})),
                              (row(0, {"a": 1.0}), row(1, {"a": 2.0, "b": {}})),
                              (row(0, {"a": [1.0, []]}), row(1, {"a": [2.0, {}]}))):
            data = self.parse([first, second])
            self.assertEqual(data["x"][:, 0].tolist(), [1.0, 2.0])

    def test_rejected_rows(self):
        bad = {
            "schema_change": [row(0, {"a": 1.0}), row(1, {"a": 1.0, "b": 2.0})],
            "nonnumeric_leaf": [row(0, {"a": 1.0}), row(1, {"a": "x"})],
            "bool_leaf": [row(0, {"a": 1.0}), row(1, {"a": True})],
            "null_leaf": [row(0, {"a": 1.0}), row(1, {"a": None})],
            "string_root": [row(0, {"a": 1.0}), row(1, "abc")],
            "forbidden_key": [row(0, {"a": 1.0}), row(1, {"a": 1.0, "ruL": []})],
            "list_len_change": [row(0, {"a": [1.0, 2.0]}), row(1, {"a": [1.0]})],
            "duplicate_key": ['{"id":"a","inputs":{"a":1.0},"answer":1.0}',
                              '{"id":"b","inputs":{"a":1.0,"a":2.0},"answer":2.0}'],
            "nan_literal": ['{"id":"a","inputs":{"a":1.0},"answer":1.0}',
                            '{"id":"b","inputs":{"a":NaN},"answer":2.0}'],
            "too_many_features": [row(0, {"a": 1.0}), row(1, {"f%d" % i: float(i) for i in range(4097)})],
            "dup_id": [row(0, {"a": 1.0}), row(1, {"a": 2.0}, identity="r0")],
            "neg_answer": [row(0, {"a": 1.0}), row(1, {"a": 2.0}, answer=-1.0)],
            "empty_file": [],
            "missing_fields": [{"id": "a", "inputs": {"a": 1.0}}],
        }
        for name, rows in bad.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                self.parse(rows)

    def test_expected_paths_enforce_the_training_schema(self):
        good = row(0, {"a": 1.0})
        self.assertEqual(self.parse([good], expected=['[["key","a"]]'])["x"].tolist(), [[1.0]])
        with self.assertRaisesRegex(ValueError, "feature schema changed"):
            self.parse([row(0, {"b": 1.0})], expected=['[["key","a"]]'])

    def test_classification_targets(self):
        data = self.parse([row(0, {"a": 1.0}, "Ethanol"), row(1, {"a": 2.0}, "Toluene")],
                          task="classification", classes=["Ethanol", "Toluene"])
        self.assertEqual(data["y"].dtype.kind, "i")
        self.assertEqual(data["y"].tolist(), [0, 1])
        with self.assertRaises(ValueError):
            self.parse([row(0, {"a": 1.0}, "Ethanol"), row(1, {"a": 2.0}, "X")],
                       task="classification", classes=["Ethanol", "Toluene"])

    def test_row_reader_rejects_foreign_schema_and_reports_it(self):
        reader = RowReader.from_paths(['[["key","features"],["index",0]]'])
        self.assertEqual(reader.read({"features": [7]}), [7.0])
        with self.assertRaises(SchemaChanged):
            reader.read({"features": [7, 8]})
        with self.assertRaises(ValueError):
            RowReader.from_paths(["not a path"])
        with self.assertRaises(ValueError):
            # a leaf cannot also be a container
            RowReader.from_paths(['[["key","a"],["key","b"]]', '[["key","a"]]'])

    def test_row_reader_accepts_empty_extras_like_flatten(self):
        reader = RowReader.from_paths(['[["key","a"]]'])
        self.assertEqual(reader.read({"a": 2.0, "extra": []}), [2.0])


if __name__ == "__main__":
    unittest.main()
