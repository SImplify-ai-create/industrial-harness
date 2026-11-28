import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prompt_registry as pr  # noqa: E402

REAL_ROOT = Path(__file__).resolve().parents[1] / "prompts" / "decision"


class PromptRegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "manifest.json").write_text(
            '{"format": "harness.prompt-registry.v1", "active": null, "versions": {}}', encoding="utf-8")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_register_then_load_roundtrip(self):
        entry = pr.register("v1", "hello", changelog="c", activate=True, root=self.tmp)
        loaded = pr.load(root=self.tmp)
        self.assertEqual(loaded["text"], "hello")
        self.assertEqual(loaded["sha256"], entry["sha256"])
        self.assertEqual(pr.verify(self.tmp), [])

    def test_in_place_edit_is_rejected(self):
        pr.register("v1", "hello", activate=True, root=self.tmp)
        (self.tmp / "v1.md").write_text("hello world", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr.load("v1", self.tmp)
        self.assertTrue(pr.verify(self.tmp))

    def test_register_never_overwrites(self):
        pr.register("v1", "a", root=self.tmp)
        with self.assertRaises(ValueError):
            pr.register("v1", "b", root=self.tmp)
        (self.tmp / "v2.md").write_text("x", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr.register("v2", "y", root=self.tmp)

    def test_unknown_active_is_reported(self):
        pr.register("v1", "a", root=self.tmp)
        manifest = (self.tmp / "manifest.json").read_text(encoding="utf-8").replace('"active": "v1"', '"active": "v9"')
        (self.tmp / "manifest.json").write_text(manifest, encoding="utf-8")
        self.assertTrue(any("active" in problem for problem in pr.verify(self.tmp)))

    def test_real_registry_is_consistent(self):
        self.assertEqual(pr.verify(REAL_ROOT), [])
        # active 可以被自进化合法推进；只要求它与注册表登记一致，不写死版本号
        active = pr.load_manifest(REAL_ROOT)["active"]
        self.assertEqual(pr.load(root=REAL_ROOT)["version"], active)

    def test_record_metrics_and_activate_never_touch_prompt_text(self):
        pr.register("v1", "原文\n", root=self.tmp)
        before = pr.load_manifest(self.tmp)["versions"]["v1"]
        pr.record_metrics("v1", {"decision_bench": {"accuracy": 0.3}}, root=self.tmp)
        after = pr.load_manifest(self.tmp)["versions"]["v1"]
        self.assertEqual((after["sha256"], after["chars"]), (before["sha256"], before["chars"]))
        self.assertEqual(after["metrics"]["decision_bench"]["accuracy"], 0.3)
        with self.assertRaises(ValueError):
            pr.record_metrics("ghost", {}, root=self.tmp)

        pr.register("v2", "改后\n", parent="v1", activate=True, root=self.tmp)
        self.assertEqual(pr.load_manifest(self.tmp)["active"], "v2")
        pr.activate("v1", root=self.tmp,
                    credential=pr.make_credential("v1", "rollback", "test", "回滚到 v1",
                                                 verification={"condition": "回滚后下次回放不低于 v1 登记基线",
                                                               "parent": "v1", "checkpoint": "next_run"}))   # 回滚
        self.assertEqual(pr.load(root=self.tmp)["version"], "v1")


if __name__ == "__main__":
    unittest.main()
