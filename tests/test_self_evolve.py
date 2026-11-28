"""自进化闭环的回归：触发指纹、账本分级编辑、采纳/拒绝/回滚、爬虫→进化链路。

全部在临时工作区里跑（复制真实的提示词目录 / 基准 / 知识库 / 工具），LLM 用替身：
不碰真实状态，不花钱。
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import evolve_prompts as ep  # noqa: E402
import prompt_registry as pr  # noqa: E402
import verify_prompt_sources as vs  # noqa: E402
from harness import knowledge  # noqa: E402
from harness.config import load_config  # noqa: E402

KEY_A = ("continue", "widen_and_reweight")   # 切片上最大的失败类：gold=continue，模型却加宽
KEY_B = ("reweight", "widen_and_reweight")


class FakeLedger:
    def remaining(self):
        return {"tokens": 10_000_000}


class FakeEvaluator:
    """LLM 替身。follow=False 时永远输出 widen（复现 v1 的老问题）；follow=True 时
    提示词里只要出现"实验账本"（L2 编辑）就给出 gold，用来验证采纳链路。"""
    calls = 0
    follow = False

    def __init__(self, offline=False):
        self.offline = offline
        self.client = None if offline else object()
        self.ledger = FakeLedger()
        self.cache = {(row["prompt_sha256"], row["record_id"]): row for row in ep.read_jsonl(ep.CACHE)}
        if offline:
            return

    def decide(self, prompt_text, record):
        key = (ep.sha(prompt_text), record["id"])
        if key in self.cache:
            return dict(self.cache[key], cached=True)
        type(self).calls += 1
        if type(self).follow and "实验账本" in prompt_text:
            action = record["gold_action"] or "continue"
        else:
            action = "widen_and_reweight"
        result = {"action": action, "schema_error": "", "raw": None, "tokens": 900, "cached": False}
        ep.append_jsonl(ep.CACHE, {"prompt_sha256": key[0], "record_id": record["id"], **result})
        self.cache[key] = result
        return result


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """临时工作区：真实的提示词目录 / 基准 / 知识库 / 工具各拷一份，账本从空开始。"""
    root = tmp_path / "ws"
    for rel in ("prompts/decision", "benchmarks/decision/bench.jsonl",
                "benchmarks/decision/eval_slice.json", "knowledge_base"):
        src, dst = ROOT / rel, root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(src, dst)
    (root / "tools").mkdir()
    for tool in ("evolve_prompts.py", "prompt_registry.py", "verify_prompt_sources.py"):
        shutil.copy(ROOT / "tools" / tool, root / "tools" / tool)
    monkeypatch.setenv("HARNESS_ROOT", str(root))
    return root


@pytest.fixture
def evolving(workspace, monkeypatch):
    """把 evolve / verify 的全部读写路径切到临时工作区，LLM 换成替身；用完全部还原。

    注册表只留 v1 且设为 active、依据全部解绑：不随真实注册表的推进而漂移，结果可复现。
    """
    saved = (ep.ROOT, vs.ROOT)
    ep.use_root(workspace)
    vs.use_root(workspace)
    registry = workspace / "prompts" / "decision"
    manifest = read(registry / "manifest.json")
    for name, entry in list(manifest["versions"].items()):
        if name != "v1":
            (registry / entry["file"]).unlink(missing_ok=True)
            del manifest["versions"][name]
    manifest["active"] = "v1"
    (registry / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
    spec = read(registry / "sources.json")
    for claim in spec["claims"]:
        claim["used_in"] = None
    (registry / "sources.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    monkeypatch.setattr(ep, "Evaluator", FakeEvaluator)
    monkeypatch.setattr(ep, "ledger_rules", lambda rows, table: RULES)   # 规则内容不随基准漂移
    FakeEvaluator.follow = False
    yield workspace
    ep.use_root(saved[0])
    vs.use_root(saved[1])
    FakeEvaluator.calls = 0
    FakeEvaluator.follow = False


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prompt_rows():
    return [row for row in ep.read_jsonl(ep.LEDGER) if row.get("action") == "prompt_evolve"]


def levels_for(key):
    return [row["level"] for row in prompt_rows()
            if (row["cluster"]["gold"], row["cluster"]["predicted"]) == key]


def used_versions(pr_dir):
    """sources.json 里被 claim 的 used_in 指向的版本集合。"""
    return {claim["used_in"] for claim in read(Path(pr_dir) / "sources.json")["claims"] if claim["used_in"]}


L0, L1 = "append_rule", "front_load_procedure"
RULES = {key: [{"when": "hidden≤16", "share": 0.75, "groups": 4, "predicted_mean": -0.02}]
         for key in (KEY_A, KEY_B)}


def seed_rejections(key, kinds):
    """在账本里预置历史：这类失败的前几档编辑都已被拒过。"""
    for level, kind in enumerate(kinds):
        ep.append_jsonl(ep.LEDGER, {"ts": "t", "action": "prompt_evolve", "status": "rejected",
                                    "candidate": "old-%s" % kind, "level": level, "kind": kind,
                                    "cluster": {"gold": key[0], "predicted": key[1]}})


# ----------------------------------------------------------------- 触发

def test_trigger_tracks_content_not_self_written_rows(evolving):
    base = ep.fingerprints()
    assert ep.trigger_due(base) == (True, ["first_run"])
    ep.save_trigger(base, "ran", "v1")

    ep.append_jsonl(ep.LEDGER, {"ts": "t", "action": "prompt_evolve", "status": "rejected", "level": 0})
    ep.append_jsonl(ep.LEDGER, {"ts": "t", "action": "rule_evolve", "status": "rejected"})
    assert ep.fingerprints() == base                      # 进化自己写的账本行不触发
    assert ep.trigger_due(ep.fingerprints()) == (False, [])

    ep.append_jsonl(ep.EXPERIMENTS, {"stage": "gate", "verdict": "promote"})
    assert ep.trigger_due(ep.fingerprints()) == (True, ["experiment_ledger"])   # 实验账本有新结论 → 触发

    ep.save_trigger(ep.fingerprints(), "ran", "v1")
    ep.append_jsonl(ep.LEDGER, {"ts": "t2", "action": "crawl", "source": "s", "sha256": "x"})
    assert ep.trigger_due(ep.fingerprints())[0] is True                    # 爬虫账本有新记录 → 触发

    ep.save_trigger(ep.fingerprints(), "ran", "v1")
    corpus = sorted((ep.KB_DIR / "corpus").glob("*.txt"))[0]
    corpus.write_text(corpus.read_text(encoding="utf-8") + "\nappendix", encoding="utf-8")
    assert ep.trigger_due(ep.fingerprints()) == (True, ["knowledge_digest"])  # 检索库内容变化 → 触发

    ep.save_trigger(ep.fingerprints(), "ran", "v1")
    assert ep.trigger_due(ep.fingerprints(), force=True) == (True, ["--force"])


def test_adoption_binds_claims_and_second_run_is_free(evolving, capsys):
    seed_rejections(KEY_A, (L0, L1))          # L0 / L1 已被拒 → 这次直接上 L2
    FakeEvaluator.follow = True
    assert ep.run(["--max-generations", "1"]) == 0
    report = read(ep.REPORTS / "latest.json")
    adopted = report["generations"][0]["adopted"]

    assert adopted and report["final"]["active"] == adopted
    entry = pr.load_manifest(ep.PR_DIR)["versions"][adopted]
    assert entry["parent"] == "v1" and entry["metrics"]["gate"]["passed"] is True
    assert entry["metrics"]["level"] == 2
    l2 = pr.load(adopted, ep.PR_DIR)["text"]
    assert "实验账本（切片外 dev 反事实）：hidden≤16（3/4 组） 时 continue 最优" in l2   # 从账本挖出的条件规则
    assert report["generations"][0]["tried"][0]["edit"].startswith("L2")   # 分级来自账本
    # 采纳后才把依据绑定到版本；v1 的基线指标已回填
    assert used_versions(ep.PR_DIR) == {adopted}
    assert pr.load_manifest(ep.PR_DIR)["versions"]["v1"]["metrics"]["decision_bench"]["accuracy"] == 0.3
    assert pr.verify(ep.PR_DIR) == []
    assert report["source_verify"]["ok"] is True

    spent = FakeEvaluator.calls
    assert ep.run(["--max-generations", "1"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "skipped"
    assert FakeEvaluator.calls == spent        # 指纹没变：零模型调用


def test_rejected_edits_escalate_level_and_never_activate(evolving):
    assert ep.run(["--max-generations", "1"]) == 0
    manifest = pr.load_manifest(ep.PR_DIR)
    assert manifest["active"] == "v1"
    assert levels_for(KEY_A)[0] == 0 and levels_for(KEY_B)[0] == 0
    assert all(row["status"] == "rejected" for row in prompt_rows())
    assert all(pr.load(name, ep.PR_DIR)["metrics"]["gate"]["passed"] is False
               for name in manifest["versions"] if name != "v1")
    assert used_versions(ep.PR_DIR) == set()

    # 第二轮：账本记着 L0 全败，同类失败升到 L1（前置硬性程序）
    assert ep.run(["--max-generations", "1", "--force"]) == 0
    assert levels_for(KEY_A)[1:] == [1, 2]     # 第 1 个聚类升 L1；第 3 个聚类仍是 KEY_A，再升 L2
    assert levels_for(KEY_B)[1:] == [1]
    assert pr.load_manifest(ep.PR_DIR)["active"] == "v1"
    report = read(ep.REPORTS / "latest.json")
    l1 = next(item for item in report["generations"][0]["tried"] if item["level"] == 1)
    assert l1["edit"].startswith("L1") and pr.load(l1["candidate"], ep.PR_DIR)["metrics"]["gate"]["passed"] is False

    # 第三轮：KEY_A 三级用尽 → 跳过不花模型调用；KEY_B 补 L2
    spent = FakeEvaluator.calls
    assert ep.run(["--max-generations", "1", "--force"]) == 0
    tried = read(ep.REPORTS / "latest.json")["generations"][0]["tried"]
    exhausted = [item for item in tried if str(item.get("skipped", "")).startswith("edit ladder exhausted")]
    assert exhausted and all(item["cluster"]["gold"] == KEY_A[0] and item["cluster"]["predicted"] == KEY_A[1]
                             for item in exhausted)
    assert FakeEvaluator.calls - spent == 20   # 只评了 KEY_B 那一个候选
    assert levels_for(KEY_B)[2:] == [2]

    # 第四轮：全部用尽 → "提示词轨到顶"，不再登记任何新版本，active 仍是 v1
    versions = set(pr.load_manifest(ep.PR_DIR)["versions"])
    assert ep.run(["--max-generations", "1", "--force"]) == 0
    report = read(ep.REPORTS / "latest.json")
    assert report["exhausted"] is True and report["final"]["active"] == "v1"
    assert set(pr.load_manifest(ep.PR_DIR)["versions"]) == versions


def test_ledger_history_is_read_from_old_rows_and_retired_edits_free_their_rung(evolving):
    """老账本行没记 kind：按注册表里的编辑说明还原；已退役的编辑类型不占档位。"""
    legacy = [("v2", "replace_last_paragraph: a -> b", None),
              ("v2-g3", "L1 front_load_procedure: continue -> widen_and_reweight", 1),
              ("v2-g5", "L2 inject_ledger_stats: continue -> widen_and_reweight", 2)]
    for name, edit, level in legacy:
        text = "v1 body\n\nparagraph %s\n" % name
        pr.register(name, text, parent="v1", changelog="legacy",
                    metrics={"edit": edit, "level": level, "gate": {"passed": False}}, root=ep.PR_DIR)
        ep.append_jsonl(ep.LEDGER, {"ts": "t", "action": "prompt_evolve", "status": "rejected",
                                    "candidate": name, "level": level,
                                    "cluster": {"gold": KEY_A[0], "predicted": KEY_A[1]}})
    history = ep.load_history()
    assert ep.tried_rungs(history, KEY_A) == {(0, L0), (1, L1), (2, "inject_ledger_stats")}
    assert ep.next_rung(history, KEY_A) == (2, "inject_decision_table")   # 旧 L2 退役，新 L2 可再试
    assert ep.next_rung(history, KEY_B) == (0, L0)
    history[KEY_A].append({"level": 2, "kind": "inject_decision_table"})
    assert ep.next_rung(history, KEY_A) is None


def test_ledger_rules_come_from_counterfactual_outcomes():
    """规则只认"该条件下 gold 占多数"且样本够的；不满足就不产出，不编判据。"""
    obs = lambda hidden, boost, n: {"state": {"hidden": hidden, "crash_boost": boost}, "crashed": ["a"] * n}  # noqa: E731
    rows, table = [], {}
    for index, (hidden, gold) in enumerate([(8, "continue"), (16, "continue"), (16, "continue"),
                                            (64, "reweight"), (64, "widen_and_reweight"), (128, "reweight")]):
        group = "g%d" % index
        rows.append({"_group": group, "gold_action": gold, "observation": obs(hidden, 6, 1)})
        table[(group, "widen_and_reweight")] = -0.01 if gold == "continue" else 0.01
    rules = ep.ledger_rules(rows, table)
    found = {(item["when"], item["groups"]) for item in rules[("continue", "widen_and_reweight")]}
    assert found == {("hidden≤16", 3)}                        # hidden=64 上 continue 只占 0/3，不产出
    sentence = ep.table_sentence(("continue", "widen_and_reweight"), rules)
    assert "hidden≤16（3/3 组） 时 continue 最优" in sentence and "ΔF1=-0.0100" in sentence
    assert ep.table_sentence(("reweight", "continue"), rules) is None


def test_adopted_prompt_is_rolled_back_when_sources_fail_verification(evolving):
    seed_rejections(KEY_A, (L0, L1))
    FakeEvaluator.follow = True
    for path in (ep.KB_DIR / "corpus").glob("*.txt"):       # 语料被篡改：sha 对不上
        path.write_text(path.read_text(encoding="utf-8") + "\n[tampered]", encoding="utf-8")
    assert ep.run(["--max-generations", "1"]) == 0
    report = read(ep.REPORTS / "latest.json")
    adopted = report["generations"][0]["adopted"]
    assert adopted                                       # 门禁确实通过了
    manifest = pr.load_manifest(ep.PR_DIR)
    assert manifest["active"] == "v1"                     # 但引证不成立 → 回滚
    assert manifest["versions"][adopted]["metrics"]["rolled_back"]["reason"] == "source verification failed"
    assert report["source_verify"]["rolled_back"] is True
    assert used_versions(ep.PR_DIR) == set()   # 回滚版本不再占用任何依据
    rollbacks = [row for row in ep.read_jsonl(ep.LEDGER) if row.get("action") == "prompt_rollback"]
    assert rollbacks[-1]["from"] == adopted and rollbacks[-1]["to"] == "v1"


# ----------------------------------------------------------------- 链路

def test_crawl_triggers_evolution_unless_disabled(workspace, monkeypatch):
    cfg = load_config()
    manifest_path = workspace / "knowledge_base" / "manifest.json"

    def fake_run(cmd, **kwargs):
        assert any(str(arg).endswith("crawl_knowledge.py") for arg in cmd), cmd
        (workspace / "knowledge_base" / "corpus" / "paper-x.txt").write_text(
            "class-balanced loss reweight effective number of samples", encoding="utf-8")
        manifest = read(manifest_path)
        manifest["entries"].append({"id": "paper-x", "title": "paper x", "sha256": "sha256:" + hashlib.sha256(
            b"class-balanced loss reweight effective number of samples").hexdigest()})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, '{"ok": 1}', "")

    triggered = {}

    def fake_evolve(config, **kwargs):
        triggered.update(kwargs)
        return {"status": "ran"}

    monkeypatch.setattr(knowledge.pipeline.subprocess, "run", fake_run)
    monkeypatch.setattr(knowledge.pipeline, "evolve", fake_evolve)
    out = knowledge.crawl(cfg)
    assert out["status"] == "ok" and out["evolve"] == {"status": "ran"}
    assert triggered["reason"] == "crawl"
    assert any(row.get("source") == "paper-x" for row in ep.read_jsonl(workspace / "state" / "knowledge_ledger.jsonl"))

    triggered.clear()
    knowledge.crawl(cfg, chain=False)
    assert triggered == {}


def test_evolve_offline_runs_rules_and_verification_without_touching_llm(workspace):
    cfg = load_config()
    out = knowledge.evolve(cfg, offline=True)
    assert out["status"] == "offline" and out["returncode"] == 0, out
    assert out["summary"]["reason"] == "offline"
    assert out["summary"]["source_verify"]["ok"] is True

    rules = read(workspace / "prompts" / "decision" / "rules.json")["rules"]
    assert any(rule["id"].startswith("rule-search-") for rule in rules)          # 账本阈值搜索出的新规则
    assert [rule["id"] for rule in rules if rule["status"] == "active"] == ["rule-baseline"]   # 规则永不自动上线
    assert read(workspace / "state" / "prompt_evolution" / "sources.json")["failed"] == 0

    actions = [row.get("action") for row in ep.read_jsonl(workspace / "state" / "knowledge_ledger.jsonl")]
    assert {"rule_evolve", "source_verify", "evolve_chain"} <= set(actions)
    assert not (workspace / "state" / "prompt_evolution" / "trigger.json").exists()   # 没真正评估 → 不消费触发
