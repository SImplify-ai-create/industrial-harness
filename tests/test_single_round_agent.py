import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = ROOT.parent / "contest-harness-sdk-1.0.5"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SDK_ROOT))

from baselines.model import Model
from baselines.train import train_run
from single_round_agent import _strategy_prompt, expand_hidden
from tests.support import Host
from test_official_submission import parent_frame, write_public


def widen_reply(messages, options):
    assert len(messages) == 2 and messages[0]["role"] == "system"
    request = json.loads(messages[1]["content"])
    assert request["validation_inference"]["rows"] == 12
    assert "macro_f1" in request["validation_inference"]["metrics"]
    assert 48 in request["policy_space"]["hidden"]
    reply = {"action": "widen", "hidden": 48, "epochs": 16, "learning_rate": 0.001, "batch_size": 128,
             "selection": "last"}
    return {"request_id": "call-widen", "id": "chatcmpl-widen",
            "choices": [{"message": {"role": "assistant", "content": json.dumps(reply)}}]}


class SingleRoundAgentTests(unittest.TestCase):
    def test_zero_fill_expansion_preserves_weights_adam_and_predictions(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(30, 4))
        y = np.arange(30.0)
        paths = [json.dumps([["index", i]]) for i in range(4)]
        # widen.hidden_options 只放开 32/48/64/96/128 这几档，测试按 32→48 验证。
        old_hidden, new_hidden = 32, 48
        extra = new_hidden - old_hidden
        parent = Model("regression", paths, [], x, y, hidden=old_hidden)
        parent.fit(x, y, 2)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "wide.npz"
            migration = expand_hidden(parent, new_hidden, checkpoint)
            wide = Model.load(checkpoint)
        self.assertEqual(migration["method"], "embed_old_init_new")
        self.assertEqual(wide.meta["hidden"], new_hidden)
        np.testing.assert_array_equal(wide.predict(x), parent.predict(x))
        for group_name in ("params", "first", "second"):
            old_group, new_group = getattr(parent, group_name), getattr(wide, group_name)
            np.testing.assert_array_equal(new_group["w1"][:, :old_hidden], old_group["w1"])
            np.testing.assert_array_equal(new_group["w1"][:, old_hidden:], np.zeros((4, extra)))
            np.testing.assert_array_equal(new_group["w2"][:old_hidden, :], old_group["w2"])
            np.testing.assert_array_equal(new_group["b2"], old_group["b2"])
            if group_name == "params":
                # 新增行必须非零，否则 dL/dh_new=0，新单元永远学不到东西。
                self.assertGreater(float(np.abs(new_group["w2"][old_hidden:, :]).max()), 0.0)
            else:
                np.testing.assert_array_equal(new_group["w2"][old_hidden:, :], np.zeros((extra, 1)))

    def test_widened_units_actually_receive_gradient(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(60, 5))
        y = np.arange(60.0) % 7
        paths = [json.dumps([["index", i]]) for i in range(5)]
        parent = Model("regression", paths, [], x, rng.uniform(0, 20, 60), hidden=32)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "wide.npz"
            expand_hidden(parent, 48, checkpoint)
            wide = Model.load(checkpoint)
        wide.fit(x, y.astype(float), 2)
        self.assertGreater(float(np.abs(wide.params["w1"][:, 32:]).max()), 0.0)
        self.assertGreater(float(np.abs(wide.params["w2"][32:, :]).max()), 0.0)

    def test_official_single_round_widen_handshake(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation = write_public(root, "A")
            parent = root / "parent"
            train_run("A", train, validation, parent, epochs=1)
            work = root / "work"
            wrapper = root / "windows_single_round_agent.py"
            wrapper.write_text(
                "import os\nfrom pathlib import Path\nfrom contest_harness.round import ParentView\n"
                "_original_path = ParentView.path\n"
                "def _path(self, relative, root=None):\n"
                "    root = Path(os.environ['TEST_PARENT']) if root is None else root\n"
                "    return _original_path(self, relative, root)\n"
                "ParentView.path = _path\n"
                "from single_round_agent import TASKS, train, predict\n", encoding="utf-8")
            env = os.environ.copy()
            env.update(PYTHONPATH=os.pathsep.join((str(root), str(ROOT), str(SDK_ROOT))),
                       CONTEST_SUBMISSION="windows_single_round_agent", CONTEST_WORK=str(work),
                       TEST_PARENT=str(parent), PYTHONDONTWRITEBYTECODE="1")
            process = subprocess.Popen([sys.executable, str(ROOT / "harness.py"), "train"], cwd=ROOT, env=env,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            host = Host(parent_frame("A", train, validation, parent), widen_reply)
            thread = host.serve(process)
            stderr = process.stderr.read()
            code = process.wait(timeout=90)
            thread.join(timeout=5)
            self.assertIsNone(host.failure, "%s\n%s" % (host.failure, stderr))
            self.assertEqual(code, 0, stderr)
            self.assertEqual(host.record["model_call_ids"], ["call-widen"])
            self.assertEqual(host.record["configuration"]["action"], "widen")
            self.assertEqual(host.record["configuration"]["hidden"], 48)
            self.assertEqual(host.record["configuration"]["selection"], "last")
            self.assertEqual(host.record["configuration"]["parent_hidden"], 32)
            self.assertEqual(host.record["configuration"]["weight_migration"]["method"], "embed_old_init_new")
            checkpoint = Model.load(work / "candidate" / "checkpoint.npz")
            self.assertEqual(checkpoint.meta["hidden"], 48)
            self.assertEqual(checkpoint.meta["hidden_parent"], 32)
            self.assertEqual(checkpoint.meta["epochs"], 17)
            decision = json.loads((work / "candidate" / "decision.json").read_text(encoding="utf-8"))
            self.assertEqual(decision["validation_inference"]["rows"], 12)
            self.assertEqual(decision["weight_migration"]["parent_hidden"], 32)

            registry = json.loads((ROOT / "prompts" / "single_round" / "manifest.json").read_text(encoding="utf-8"))
            active = registry["versions"][registry["active"]]["sha256"]
            for record in (host.record["configuration"], decision):
                self.assertEqual(record["prompt_channel"], "single_round")
                self.assertEqual(record["prompt_version"], registry["active"])
                self.assertEqual(record["prompt_sha256"], active)

    def test_registry_drift_fails_closed(self):
        manifest_path = ROOT / "prompts" / "single_round" / "manifest.json"
        original = manifest_path.read_bytes()
        try:
            manifest = json.loads(original.decode("utf-8"))
            manifest["versions"][manifest["active"]]["sha256"] = "sha256:" + "0" * 64
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "drifted from registry"):
                _strategy_prompt()
        finally:
            manifest_path.write_bytes(original)
        self.assertEqual(_strategy_prompt()["sha256"],
                         "sha256:" + hashlib.sha256((ROOT / "prompts" / "single_round" / "v1.md").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
