import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_decision_bench as bdb  # noqa: E402

REAL_ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "decision"
OBS_A = {"macro_f1": 0.70, "state": {"cycles_done": 0}}
OBS_B = {"macro_f1": 0.80, "state": {"cycles_done": 1}}


def record(rid, observation, action, before, after):
    return {"id": rid, "state": {"observation": observation, "history": []},
            "targets": {"action": {"label": action}},
            "meta": {"outcome": "adopted" if after > before else "rolled_back",
                     "source": "test", "before_macro_f1": before, "after_macro_f1": after}}


class DecisionBenchTests(unittest.TestCase):
    def test_gold_requires_contrast_and_positive_gain(self):
        rows = [record("a1", OBS_A, "continue", 0.70, 0.71),
                record("a2", OBS_A, "widen_and_reweight", 0.70, 0.73),
                record("b1", OBS_B, "continue", 0.80, 0.79)]
        bench, _ = bdb.build(rows, set())
        by_id = {row["id"]: row for row in bench}
        self.assertEqual(by_id["a1"]["gold_action"], "widen_and_reweight")
        self.assertEqual(by_id["a2"]["gold_action"], "widen_and_reweight")
        self.assertEqual(by_id["a2"]["label_quality"], "contrast_best_positive")
        self.assertIsNone(by_id["b1"]["gold_action"])
        self.assertEqual(by_id["b1"]["label_quality"], "single_action")

    def test_contrast_without_positive_gain_has_no_gold(self):
        rows = [record("a1", OBS_A, "continue", 0.70, 0.69),
                record("a2", OBS_A, "reweight", 0.70, 0.68)]
        bench, _ = bdb.build(rows, set())
        self.assertTrue(all(row["gold_action"] is None for row in bench))
        self.assertTrue(all(row["label_quality"] == "contrast_without_positive" for row in bench))

    def test_observation_groups_never_span_splits(self):
        rows = []
        for index in range(6):
            observation = {"macro_f1": 0.70 + index / 100.0, "state": {"cycles_done": index}}
            rows.append(record("r%d" % index, observation, "continue", 0.70, 0.71))
            rows.append(record("r%d-b" % index, observation, "reweight", 0.70, 0.705))
        bench, stats = bdb.build(rows, set())
        splits = {}
        for row in bench:
            splits.setdefault(row["observation_group"], set()).add(row["split"])
        for group, observed in splits.items():
            self.assertEqual(len(observed), 1, group)
        self.assertEqual(stats["dev"] + stats["test"], len(bench))
        self.assertGreaterEqual(stats["test"], 1)

    def test_real_bench_matches_manifest(self):
        manifest = json.loads((REAL_ROOT / "manifest.json").read_text(encoding="utf-8"))
        raw = (REAL_ROOT / "bench.jsonl").read_bytes()
        self.assertEqual(bdb.digest(raw), manifest["bench_sha256"])
        self.assertEqual(manifest["source"]["records"], manifest["counts"]["records"])


if __name__ == "__main__":
    unittest.main()
