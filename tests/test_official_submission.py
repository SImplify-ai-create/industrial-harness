import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK_ROOT = ROOT.parent / "contest-harness-sdk-1.0.5"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SDK_ROOT))

import contest_submission
from baselines.model import Model
from baselines.train import train_run
from contest_submission import (BUDGET, DEFAULTS, RECIPE, _ask_validated, _plan, _plan_request, _profile, _selection,
                                _submission_prompt)
from tests.support import Host
from tests.test_sdk import PROMPT, start_frame


CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def request_of(host):
    return json.loads(host.raw_messages[-1][-1]["content"])


def inputs_for(key, row):
    if key == "A":
        return {"features": [((column + row) % 17) / 10 for column in range(128)]}
    if key == "B":
        return {"features": {
            "horizontal": {"h%d" % column: ((column + row) % 13) / 10 for column in range(17)},
            "vertical": {"v%d" % column: ((column * 2 + row) % 11) / 10 for column in range(17)},
        }}
    return {"settings": [row % 3, (row + 1) % 4, (row + 2) % 5],
            "sensors": [((column + row) % 19) / 10 for column in range(21)]}


def write_public(root, key):
    config = _profile(key)
    for split, count in (("train", 24), ("validation", 12)):
        rows = []
        for index in range(count):
            answer = CLASSES[index % len(CLASSES)] if config["task"] == "classification" else float((index * 3) % 50)
            rows.append({"id": "%s-%s-%d" % (key, split, index), "inputs": inputs_for(key, index),
                         "answer": answer, "meta": {"ignored": index}})
        (root / (split + ".jsonl")).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return root / "train.jsonl", root / "validation.jsonl"


def parent_frame(key, train, validation, parent):
    checkpoint = parent / "checkpoint.npz"
    raw = checkpoint.read_bytes()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    receipt = {"artifact_id": "parent-" + key, "artifact_sha256": "sha256:" + "ab" * 32,
               "artifact": {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                            "predict_argv": ["python3", "/app/harness.py", "predict"]},
               "files": [{"path": "checkpoint.npz", "sha256": digest, "size_bytes": len(raw)}]}
    frame = start_frame(train, validation)
    config = _profile(key)
    frame.update(dataset_key=key, parent_checkpoint_sha256=digest, parent_artifact=receipt, artifacts=[receipt],
                 max_output_tokens=512, current_validation={})
    frame["task_contract"].update(dataset_key=key, task=config["task"], metric="macro_f1" if key == "A" else "rmse",
                                  metric_direction="higher" if key == "A" else "lower",
                                  target_unit="minutes" if key == "B" else "cycles" if key == "C" else "gas")
    return frame


def plan_reply(key):
    """一条试验，取本线默认值；开销在各线预算之内。"""
    return {"action": "train", "trials": [dict(DEFAULTS[key])]}


FACTOR = [1, 1, 1, 2, 1, 1]


def model_plan(key):
    """握手测试用的方案：A 线顺带把类别权重系数一路传到训练。"""
    plan = plan_reply(key)
    if key == "A":
        plan["trials"][0]["class_weight_factor"] = FACTOR
    return plan


def expected_calls(key):
    """B 线的方案回复先给一条不合约的，触发一次纠正重问。"""
    plans = ["call-%s-plan" % key, "call-%s-plan-reask" % key] if key == "B" else ["call-%s-plan" % key]
    return plans + ["call-%s-select" % key]


def model_reply(messages, options):
    assert options["max_tokens"] == 512
    assert messages[0]["role"] == "system" and messages[0]["content"].startswith(PROMPT)
    assert PROMPT not in messages[1]["content"]
    request = json.loads(messages[1]["content"])
    corrected = len(messages) == 4      # 纠正重问：原回复与报错附在对话里
    if corrected:
        assert [item["role"] for item in messages[2:]] == ["assistant", "user"]
        assert json.loads(messages[3]["content"])["instruction"] == request["instruction"]
    else:
        assert len(messages) == 2 and messages[1]["role"] == "user"
    if request["phase"] == "plan":
        reply = "oops" if request["dataset_key"] == "B" and not corrected else model_plan(request["dataset_key"])
    else:
        assert request["phase"] == "select" and not corrected
        assert request["options"][0] == "parent"
        reply = {"select": "trial:1"}
    return {"request_id": "call-%s-%s%s" % (request["dataset_key"], request["phase"], "-reask" if corrected else ""),
            "id": "chatcmpl-test",
            "choices": [{"message": {"role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}}]}


def small_parent(key="A"):
    x = np.zeros((6, 3))
    y = np.arange(6) % 2
    return Model("classification" if key == "A" else "regression",
                 [json.dumps([["index", i]]) for i in range(3)], ["a", "b"] if key == "A" else [], x, y, hidden=32)


def _plan_request_for(key):
    """只看 policy_space：其余入参给最小占位值。"""
    return _plan_request("策略正文", key=key, round_index=1, task="classification" if key == "A" else "regression",
                         metric="macro_f1" if key == "A" else "rmse", direction="higher" if key == "A" else "lower",
                         parent=small_parent(key), parent_id="parent", public_data={}, platform_parent_metric=None,
                         parent_metric=None, earlier=[], history_brief=[], reference_notes=[], ledger_outcomes=[],
                         ledger_rows=[])


class OfficialSubmissionTests(unittest.TestCase):
    def test_forced_skip_reason_hard_rule(self):
        """1.12 判据下沉：skip 合法性真值表（正式评测 B 线 r2-r4 三连弃权形态必须被拦）。"""
        from contest_submission import _forced_skip_reason
        fp = ("t", "v")

        def row(action, adopted, f=fp, key="B"):
            return {"stage": contest_submission.LEDGER_STAGE, "dataset_key": key,
                    "train_sha256": f[0], "validation_sha256": f[1],
                    "action": action, "adopted": adopted}

        skip = {"action": "skip", "select": "parent"}
        # 新 stage（指纹无历史）→ 必须排试验
        self.assertEqual(_forced_skip_reason(skip, [], "B", fp, None), "new_data_must_train")
        # 同批从未排过试验 → 必须排试验
        self.assertEqual(_forced_skip_reason(skip, [row("skip", None)], "B", fp, None), "batch_still_improving")
        # 同批最近一次排试验仍有采纳（正式评测 B 的 r2 形态：r1 采纳后 r2 skip）→ 强制续训
        rows = [row("train", {"epochs": 4}), row("skip", None)]
        self.assertEqual(_forced_skip_reason(skip, rows, "B", fp, None), "batch_still_improving")
        # 同批最近一次排试验全弃（r8 形态）→ 下一轮允许 skip
        rows = [row("train", {"epochs": 4}), row("skip", None), row("train", None)]
        self.assertIsNone(_forced_skip_reason(skip, rows, "B", fp, None))
        # 其他指纹/其他线的账本行不算同批
        self.assertEqual(_forced_skip_reason(skip, [row("train", None, f=("x", "y"))], "B", fp, None),
                         "new_data_must_train")
        self.assertEqual(_forced_skip_reason(skip, [row("train", None, key="A")], "B", fp, None),
                         "new_data_must_train")
        # 模型退化回退与 train 计划不受规则影响
        self.assertIsNone(_forced_skip_reason(skip, [], "B", fp, "空文本"))
        self.assertIsNone(_forced_skip_reason({"action": "train", "trials": []}, [], "B", fp, None))

    def test_plan_and_selection_validate_format_and_ranges_without_fallback(self):
        for key in ("A", "B", "C"):
            plan = _plan(json.dumps(plan_reply(key)), key, small_parent(key), ["parent"])
            self.assertEqual(plan, {"action": "train", "trials": [DEFAULTS[key]]})
        parent = small_parent("A")
        self.assertEqual(_plan('{"action":"skip","select":"parent"}', "A", parent, ["parent", "model-A-round-02-1"]),
                         {"action": "skip", "select": "parent"})
        self.assertEqual(_plan('{"action":"skip","select":"model-A-round-02-1"}', "A", parent,
                               ["parent", "model-A-round-02-1"])["select"], "model-A-round-02-1")
        bad = [
            "not json", '{"epochs":16}', '{"action":"widen","hidden":48}',
            # 缺字段、越界、类型不符、未知字段：都不补齐、不裁剪。
            '{"action":"train","trials":[{"epochs":16}]}',
            '{"action":"train","trials":[%s]}' % json.dumps(dict(DEFAULTS["A"], epochs=100)),
            '{"action":"train","trials":[%s]}' % json.dumps(dict(DEFAULTS["A"], batch_size=True)),
            '{"action":"train","trials":[%s]}' % json.dumps(dict(DEFAULTS["A"], hidden=33)),
            # 空列表、超条数、超预算。
            '{"action":"train","trials":[]}',
            '{"action":"train","trials":[%s]}' % ",".join([json.dumps(DEFAULTS["A"])] * (BUDGET["A"]["max_trials"] + 1)),
            '{"action":"train","trials":[%s]}' % json.dumps(dict(DEFAULTS["A"], epochs=28, hidden=96)),
            # skip 只能选代码给出的选项。
            '{"action":"skip","select":"trial:1"}',
            '{"action":"skip"}',
        ]
        for text in bad:
            with self.subTest(reply=text), self.assertRaises(ValueError):
                _plan(text, "A", parent, ["parent"])
        # B 的 target_cap 与 group_balanced 都是必填字段 + 取值校验。
        wide = {"action": "train", "trials": [dict(DEFAULTS["B"], target_cap=300, group_balanced=True)]}
        trial = _plan(json.dumps(wide), "B", small_parent("B"), ["parent"])["trials"][0]
        self.assertEqual((trial["target_cap"], trial["group_balanced"]), (300, True))
        with self.assertRaises(ValueError):
            _plan('{"action":"train","trials":[%s]}' % json.dumps(dict(DEFAULTS["B"], target_cap=125)), "B",
                  small_parent("B"), ["parent"])
        # A 线可选 class_weight_factor：只能原样取白名单里的 12 组单类加倍/减半；全 1 等同没填；B/C 不开放。
        def factor_plan(key, factors):
            parent = small_parent(key)
            parent.meta["classes"] = list("abcdef")
            return _plan(json.dumps({"action": "train", "trials": [dict(DEFAULTS[key], class_weight_factor=factors)]}),
                         key, parent, ["parent"])["trials"][0].get("class_weight_factor")

        self.assertEqual(factor_plan("A", [2, 1, 1, 1, 1, 1]), [2, 1, 1, 1, 1, 1])
        self.assertEqual(factor_plan("A", [1, 1, 1, 0.5, 1, 1]), [1, 1, 1, 0.5, 1, 1])
        self.assertIsNone(factor_plan("A", [1, 1, 1, 1, 1, 1]))
        self.assertEqual(factor_plan("A", [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]), [2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        for factors in ([1] * 5, [1, 1, 1, 1.5, 1, 1], [0.25, 2, 1, 1, 1, 1], [2, 2, 1, 1, 1, 1], [4, 1, 1, 1, 1, 1],
                        [2, True, 1, 1, 1, 1], [2, "1", 1, 1, 1, 1], [2, None, 1, 1, 1, 1], 1.0, "acetaldehyde_x2"):
            with self.subTest(factors=factors), self.assertRaises(ValueError):
                factor_plan("A", factors)
        with self.assertRaises(ValueError):
            factor_plan("B", [2, 1, 1, 1, 1, 1])
        self.assertNotIn("class_weight_factor", _plan_request_for("B")["policy_space"])
        self.assertEqual(len(_plan_request_for("A")["policy_space"]["class_weight_factor"]["options"]), 12)
        # 取舍只能从 options 里选一个。
        options = ["parent", "trial:1", "trial:2", "model-A-round-02-1"]
        for choice in options:
            self.assertEqual(_selection('{"select":%s}' % json.dumps(choice), options), choice)
        for text in ('{"select":"trial:3"}', '{"select":"trial:1","why":"x"}', '{}', 'parent', '{"select":1}'):
            with self.subTest(reply=text), self.assertRaises(ValueError):
                _selection(text, options)

    def test_invalid_model_reply_gets_exactly_one_corrective_reask(self):
        def fake(replies):
            seen = []

            def call(messages, max_tokens, temperature, enable_thinking):
                seen.append(messages)
                return type("Receipt", (), {"text": replies[len(seen) - 1], "call_id": "c%d" % len(seen)})()
            return call, seen

        def select(text):
            return _selection(text, ["parent"])

        request = {"instruction": "只回复JSON", "phase": "select"}
        call, seen = fake(["oops", '{"select":"parent"}'])
        receipts, value = _ask_validated(call, request, select, 512)
        self.assertEqual((value, [item.call_id for item in receipts]), ("parent", ["c1", "c2"]))
        self.assertEqual([item["role"] for item in seen[1]], ["user", "assistant", "user"])
        self.assertEqual((seen[1][1]["content"], json.loads(seen[1][2]["content"])["instruction"]), ("oops", "只回复JSON"))
        self.assertIn("invalid_reply_error", seen[1][2]["content"])
        call, seen = fake(["oops", "still bad"])
        with self.assertRaises(ValueError):
            _ask_validated(call, request, select, 512)
        self.assertEqual(len(seen), 2)                    # 只重问一次，仍不合约就整轮失败，不补默认值
        call, seen = fake(['{"select":"parent"}'])
        self.assertEqual(len(_ask_validated(call, request, select, 512)[0]), 1)

    def test_empty_model_reply_never_sent_back_as_blank_assistant(self):
        """网关兼容：模型退化回复空文本时，重问消息里不带 content 为空的 assistant 消息
        （OpenAI 兼容接口对空 content 且无 tool_calls 的 assistant 消息直接 400）。"""
        def fake(replies):
            seen = []

            def call(messages, max_tokens, temperature, enable_thinking):
                seen.append(messages)
                return type("Receipt", (), {"text": replies[len(seen) - 1], "call_id": "c%d" % len(seen)})()
            return call, seen

        def select(text):
            return _selection(text, ["parent"])

        request = {"instruction": "只回复JSON", "phase": "select"}
        for blank in ("", "   ", "\n"):
            with self.subTest(reply=repr(blank)):
                call, seen = fake([blank, '{"select":"parent"}'])
                receipts, value = _ask_validated(call, request, select, 512)
                self.assertEqual(value, "parent")
                self.assertEqual([item["role"] for item in seen[1]], ["user", "assistant", "user"])
                self.assertTrue(seen[1][1]["content"].strip())          # assistant content 非空
                self.assertIn("(上一条回复为空)", seen[1][1]["content"])

    def test_degenerate_model_replies_fall_back_to_parent_instead_of_crashing(self):
        """平台回退保险：模型整轮只回退化文本（空/解释性文字）时，本轮回退保留父产物并完成闭环，
        不再像试运行 47f4d3e9 那样在两次重问后 ValueError 崩溃退出。"""
        key = "C"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train, validation = write_public(root, key)
            parent = root / "parent"
            train_run(key, train, validation, parent, epochs=1)
            work = root / "work"
            wrapper = root / "windows_test_submission.py"
            wrapper.write_text(
                "import os\nfrom pathlib import Path\nfrom contest_harness.round import ParentView\n"
                "_original_path = ParentView.path\n"
                "def _path(self, relative, root=None):\n"
                "    root = Path(os.environ['TEST_PARENT']) if root is None else root\n"
                "    return _original_path(self, relative, root)\n"
                "ParentView.path = _path\n"
                "from contest_submission import TASKS, train, predict\n", encoding="utf-8")
            env = os.environ.copy()
            env.update(PYTHONPATH=os.pathsep.join((str(root), str(ROOT), str(SDK_ROOT))),
                       CONTEST_SUBMISSION="windows_test_submission", CONTEST_WORK=str(work),
                       TEST_PARENT=str(parent), PYTHONDONTWRITEBYTECODE="1")
            process = subprocess.Popen([sys.executable, str(ROOT / "harness.py"), "train"], cwd=ROOT, env=env,
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            calls = []

            def degenerate_reply(messages, options):
                request = json.loads(messages[1]["content"])
                calls.append(request["phase"])
                return {"request_id": "call-degenerate-%d" % len(calls),
                        "id": "chatcmpl-test",
                        "choices": [{"message": {"role": "assistant", "content": "oops"}}]}
            host = Host(parent_frame(key, train, validation, parent), degenerate_reply)
            thread = host.serve(process)
            stderr = process.stderr.read()
            code = process.wait(timeout=60)
            thread.join(timeout=5)
            self.assertIsNone(host.failure, host.failure)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(calls, ["plan", "plan"])                    # 只重问一次，仍不合约就回退
            self.assertEqual(host.record["selected_artifact_id"], "parent-C")
            configuration = host.record["configuration"]
            self.assertEqual(configuration["action"], "skip")
            self.assertEqual(configuration["decision_status"], "model_reply_invalid_fallback")
            self.assertEqual(configuration["selection"]["status"], "agent_rollback")
            self.assertEqual(host.record["model_call_ids"], ["call-degenerate-1", "call-degenerate-2"])
            ledger = [json.loads(line) for line in (work / "state" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(ledger), 1)
            self.assertEqual((ledger[0]["agent_select"], ledger[0]["decision_status"]), ("parent", "model_reply_invalid_fallback"))
            self.assertEqual(ledger[0]["model_reply_excerpt"], "oops")
            self.assertEqual(ledger[0]["model_call_ids"], ["call-degenerate-1", "call-degenerate-2"])
            # 连续退化轮数单独计数：本轮退化记 1；正常轮记 0，连续多轮在结果里一眼可见。
            self.assertEqual(ledger[0]["consecutive_degenerate_rounds"], 1)
            self.assertEqual(host.record["configuration"]["selection"]["consecutive_degenerate_rounds"], 1)

    def test_consecutive_degenerate_counts_line_streak_and_ignores_other_lines(self):
        """连续退化计数：只数本线的连续回退轮；其他线的行不计数也不打断；非退化行打断计数。"""
        rows = [{"stage": "submission_round", "dataset_key": "B", "decision_status": "model_json_validated"},
                {"stage": "submission_round", "dataset_key": "B", "decision_status": "model_reply_invalid_fallback"},
                {"stage": "submission_round", "dataset_key": "A", "decision_status": "model_json_validated"},
                {"stage": "submission_round", "dataset_key": "B", "decision_status": "model_reply_invalid_fallback"}]
        self.assertEqual(contest_submission._consecutive_degenerate(rows, "B", True), 3)   # 两条旧退化 + 本轮
        self.assertEqual(contest_submission._consecutive_degenerate(rows, "B", False), 2)
        self.assertEqual(contest_submission._consecutive_degenerate(rows, "A", False), 0)
        self.assertEqual(contest_submission._consecutive_degenerate(rows, "A", True), 1)

    def test_json_object_tolerates_preamble_and_trailing_text(self):
        """平台模型在 JSON 前后写推理/说明文字：抽出首个完整对象即合约；截断的仍不合约（走重问/回退）。"""
        body = json.dumps({"action": "train", "trials": [dict(DEFAULTS["A"])]})
        self.assertEqual(contest_submission._json_object("先分析再给方案 %s 以上说明完毕" % body)["action"], "train")
        self.assertIsNone(contest_submission._json_object("先分析再给方案 %s" % body[:len(body) // 2]))   # 截断
        self.assertIsNone(contest_submission._json_object("oops"))

    def test_submission_prompt_comes_from_verified_active_registry(self):
        # 三线各一份注册表：评测机给出 A/B/C 分类后，各线只读自己目录下的 active 提示词
        seen = set()
        for key in ("A", "B", "C"):
            prompt = _submission_prompt(key)
            folder = ROOT / "prompts" / "submission" / key
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual((manifest["line"], prompt["version"]), (key, manifest["active"]))
            self.assertEqual(prompt["sha256"], manifest["versions"][manifest["active"]]["sha256"])
            self.assertIn("从父检查点续训", prompt["text"])               # 公共段落
            self.assertIn("%s 线" % key, prompt["text"])                  # 本线专属段落
            for other in ("B", "C"):                                    # 不带别的线的专属段落
                if other != key:
                    self.assertNotIn("%s 线：" % other, prompt["text"])
            seen.add(prompt["sha256"])
        self.assertEqual(len(seen), 3)
        with self.assertRaises(ValueError):                              # 不认识的分类直接失败
            _submission_prompt("D")
        missing = tempfile.TemporaryDirectory()
        with unittest.mock.patch.object(contest_submission, "ROOT", Path(missing.name)):
            with self.assertRaisesRegex(ValueError, "missing submission prompt directory"):
                _submission_prompt("A")
        wrong = Path(missing.name) / "prompts" / "submission" / "B"      # 目录里放的是别的线的注册表
        shutil.copytree(ROOT / "prompts" / "submission" / "A", wrong)
        with unittest.mock.patch.object(contest_submission, "ROOT", Path(missing.name)):
            with self.assertRaisesRegex(ValueError, "invalid submission prompt registry for line B"):
                _submission_prompt("B")

    def test_balanced_proxy_is_available_as_a_tool(self):
        from baselines.proxy import balanced_proxy

        class Dummy:
            def predict(self, x):
                out = np.zeros((len(x), 2))
                out[:, 0] = 1.0
                return out

        x = np.arange(60, dtype=float).reshape(10, 6)
        y = np.array([0] * 5 + [1] * 5)
        result = balanced_proxy(Dummy(), x, y, cap=5, drift_draws=2)
        for key in ("macro_f1", "balanced_accuracy", "worst_class_f1",
                    "drift_macro_f1_mean", "drift_macro_f1_p10", "drift_macro_f1_worst", "proxy_score"):
            self.assertIn(key, result)
        self.assertEqual(result["rows"], 10)
        self.assertEqual(result["worst_class_f1"], 0.0)

    def test_abc_full_host_handshake_and_prediction(self):
        for key in ("A", "B", "C"):
            with self.subTest(dataset=key), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                train, validation = write_public(root, key)
                parent = root / "parent"
                train_run(key, train, validation, parent, epochs=1)
                work = root / "work"
                wrapper = root / "windows_test_submission.py"
                wrapper.write_text(
                    "import os\nfrom pathlib import Path\nfrom contest_harness.round import ParentView\n"
                    "_original_path = ParentView.path\n"
                    "def _path(self, relative, root=None):\n"
                    "    root = Path(os.environ['TEST_PARENT']) if root is None else root\n"
                    "    return _original_path(self, relative, root)\n"
                    "ParentView.path = _path\n"
                    "from contest_submission import TASKS, train, predict\n", encoding="utf-8")
                env = os.environ.copy()
                env.update(PYTHONPATH=os.pathsep.join((str(root), str(ROOT), str(SDK_ROOT))),
                           CONTEST_SUBMISSION="windows_test_submission", CONTEST_WORK=str(work),
                           TEST_PARENT=str(parent), PYTHONDONTWRITEBYTECODE="1")
                process = subprocess.Popen([sys.executable, str(ROOT / "harness.py"), "train"], cwd=ROOT, env=env,
                                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                host = Host(parent_frame(key, train, validation, parent), model_reply)
                thread = host.serve(process)
                stderr = process.stderr.read()
                code = process.wait(timeout=60)
                thread.join(timeout=5)
                self.assertIsNone(host.failure, host.failure)
                self.assertEqual(code, 0, stderr)
                self.assertEqual(host.record["selected_artifact_id"],
                                 host.record["configuration"]["selection"]["candidate_artifact_id"])
                # 每轮先定方案，训练后按候选的公开指标定取舍；不合约的回复会触发一次纠正重问。
                self.assertEqual(host.record["model_call_ids"], expected_calls(key))
                configuration = host.record["configuration"]
                self.assertEqual(configuration["action"], "train")
                self.assertEqual((configuration["adopted_trial"], configuration["agent_select"]), (1, "trial:1"))
                self.assertEqual(len(configuration["trials"]), 1)
                self.assertEqual(configuration["selection"]["status"], "agent_candidate")
                self.assertEqual(configuration["decision_status"], "model_json_validated")
                self.assertEqual(host.record["configuration"]["prompt_channel"], "submission")
                self.assertEqual(host.record["configuration"]["prompt_version"], _submission_prompt(key)["version"])
                self.assertEqual(host.record["configuration"]["prompt_sha256"], _submission_prompt(key)["sha256"])
                report = json.loads((work / "trials" / "trial-1" / "training.json").read_text(encoding="utf-8"))
                self.assertEqual(report["profile"], key)
                self.assertEqual(report["initial_epochs"], 1)
                # selection=best：采用验证最优的 epoch，续训量可以少于申请值。
                self.assertTrue(0 <= report["final_epochs"] - report["initial_epochs"] <= DEFAULTS[key]["epochs"],
                                report["selection"])
                self.assertEqual(report["selection"]["mode"], DEFAULTS[key]["selection"])
                # A 线的类别权重系数写进训练配方；其他线没有这个字段。
                self.assertEqual(report["configuration"]["class_weight_factor"], FACTOR if key == "A" else None)
                self.assertEqual(host.record["configuration"]["recipe"].get("class_weight_factor"), FACTOR if key == "A" else None)
                self.assertGreaterEqual(report["final_steps"], report["initial_steps"])
                self.assertEqual(host.record["configuration"]["recipe"]["input_transform"], RECIPE[key]["input_transform"])
                decision = json.loads((work / "trials" / "trial-1" / "decision.json").read_text(encoding="utf-8"))
                self.assertEqual((decision["agent_select"], decision["plan"]["action"]), ("trial:1", "train"))
                self.assertNotIn("proxies", decision)
                state = json.loads((work / "state" / "latest.json").read_text(encoding="utf-8"))
                self.assertEqual(state["selection"]["candidate_metric_source"], "candidate_response.summary.metrics")
                # 实验账本：逐轮结局写进 state 工作区（随 save_state 持久化），带提示词版本留痕
                ledger = [json.loads(line) for line in (work / "state" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(ledger), 1)
                self.assertEqual((ledger[0]["stage"], ledger[0]["round_index"], ledger[0]["agent_select"]),
                                 ("submission_round", 1, "trial:1"))
                self.assertEqual(ledger[0]["adopted"], model_plan(key)["trials"][0])
                self.assertEqual(ledger[0]["model_call_ids"], expected_calls(key))
                self.assertEqual((ledger[0]["corrective_reasks"], configuration["corrective_reasks"]), (1 if key == "B" else 0,) * 2)
                self.assertEqual(ledger[0]["prompt_sha256"], _submission_prompt(key)["sha256"])
                # 数据指纹必须随账本行落盘：下一轮 _plan_request 靠它比对出 data_seen_rounds
                # （漏写会让指纹永远失配，判据恒报"新数据"错误强制排试验）。
                self.assertEqual((ledger[0]["train_sha256"], ledger[0]["validation_sha256"]),
                                 (state["public_data"]["train_sha256"], state["public_data"]["validation_sha256"]))
                plan_request = json.loads(host.raw_messages[0][-1]["content"])
                self.assertEqual(plan_request["phase"], "plan")
                self.assertEqual(plan_request["policy_space"]["max_trials"], BUDGET[key]["max_trials"])
                self.assertEqual(plan_request["ledger_outcomes"], [])
                self.assertEqual(_submission_prompt(key)["text"].strip(), plan_request["instruction"].rsplit("\n", 1)[0])

                sample = {"task": _profile(key)["task"], "inputs": inputs_for(key, 0)}
                predict_env = env.copy()
                predict_env.update(CONTEST_SUBMISSION="contest_submission", CONTEST_ARTIFACT_PATH=str(parent / "checkpoint.npz"))
                predicted = subprocess.run([sys.executable, str(ROOT / "harness.py"), "predict"], cwd=ROOT, env=predict_env,
                                           input=json.dumps(sample) + "\n", text=True, capture_output=True, timeout=30)
                self.assertEqual(predicted.returncode, 0, predicted.stderr)
                outputs = json.loads(predicted.stdout)["outputs"]
                if key == "A":
                    self.assertEqual(len(outputs), 6)
                    self.assertAlmostEqual(sum(item["score"] for item in outputs), 1)
                else:
                    self.assertGreaterEqual(outputs["value"], 0)


    def test_plan_request_carries_data_seen_rounds_not_raw_hashes(self):
        """数据指纹对偶规则：模型只看 data_seen_rounds（同指纹早前轮次），哈希原文不进提示词。"""
        from contest_submission import LEDGER_STAGE, _plan_request
        parent = small_parent("A")
        public_data = {"train_rows": 24, "train_sha256": "sha256:t1", "validation_sha256": "sha256:v1"}
        ledger_rows = [
            {"stage": LEDGER_STAGE, "dataset_key": "A", "round_index": 1,
             "train_sha256": "sha256:t1", "validation_sha256": "sha256:v1"},
            {"stage": LEDGER_STAGE, "dataset_key": "A", "round_index": 2,
             "train_sha256": "sha256:t2", "validation_sha256": "sha256:v2"},
            {"stage": LEDGER_STAGE, "dataset_key": "B", "round_index": 3,
             "train_sha256": "sha256:t1", "validation_sha256": "sha256:v1"},
        ]
        request = _plan_request("正文", key="A", round_index=3, task="classification", metric="macro_f1",
                                direction="higher", parent=parent, parent_id="parent", public_data=public_data,
                                platform_parent_metric=None, parent_metric=0.5, earlier=[], history_brief=[],
                                reference_notes=[], ledger_outcomes=[], ledger_rows=ledger_rows)
        self.assertEqual(request["public_data"]["data_seen_rounds"], [1])      # 同指纹的本线早前轮
        self.assertNotIn("train_sha256", request["public_data"])               # 哈希原文不进提示词
        self.assertNotIn("validation_sha256", request["public_data"])
        empty = _plan_request("正文", key="A", round_index=3, task="classification", metric="macro_f1",
                              direction="higher", parent=parent, parent_id="parent", public_data=public_data,
                              platform_parent_metric=None, parent_metric=0.5, earlier=[], history_brief=[],
                              reference_notes=[], ledger_outcomes=[], ledger_rows=[])
        self.assertEqual(empty["public_data"]["data_seen_rounds"], [])         # 新 stage 增量：列表为空

    def test_retriever_task_filter_is_hard_isolation(self):
        """分库硬隔离：B 线检索不返回 C/A 语料，C 线不返回 B/A 语料（B/C 词汇重叠会互窜）。"""
        from knowledge_base.retriever import KnowledgeBase
        base = KnowledgeBase.load(ROOT / "knowledge_base")
        for task, query in (("B", "remaining useful life degradation trend regression"),
                            ("C", "sensor degradation remaining useful life")):
            hits = base.search(query, k=6, task=task, max_chars=1200)
            self.assertTrue(hits, task)
            for hit in hits:
                self.assertIn(hit["task"], (task, "method"),
                              "跨线语料 %s 混入 %s 线检索" % (hit["source"], task))


if __name__ == "__main__":
    unittest.main()
