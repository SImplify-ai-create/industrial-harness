"""官方提交提示词（prompts/submission/A|B|C/，按线分目录）自进化的回归：触发、分级编辑、自动晋升、拒绝、
引证不成立自动回滚、三线互不影响。

全部在临时工作区里跑（复制真实的提示词目录 / 知识库 / 工具，基准用合成数据），LLM 用替身：
不碰真实注册表与账本，不花钱。回放按 plan/select 两段式协议：训练结局由合成的逐 epoch 曲线折算。
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import build_submission_bench as bsb  # noqa: E402
import contest_submission as cs  # noqa: E402
import evolve_prompts as ep  # noqa: E402
import evolve_submission as es  # noqa: E402
import prompt_gate as pg  # noqa: E402
import prompt_registry as pr  # noqa: E402
import verify_prompt_sources as vs  # noqa: E402
from baselines.train import train_run  # noqa: E402
from harness import knowledge  # noqa: E402
from harness.config import load_config  # noqa: E402

TOOLS = ("evolve_prompts.py", "evolve_submission.py", "prompt_registry.py", "verify_prompt_sources.py",
         "build_submission_bench.py", "prompt_gate.py")
# 合成基准：每条线若干父状态。每种配置的曲线：最优配置在第 4 个 epoch 达到最好（A 升到 0.8，B/C 降到 10），
# 其余配置一直是坏值（A 0.0，B/C 100+）；父产物居中。最优试验与默认试验只差一个字段。
STATES = {"A": 6, "B": 4, "C": 4}
DEV = {"A": 5, "B": 4, "C": 4}       # 每条线进 dev 的父状态数（其余按 index % 5 == 4 进 test）
LINES = ("A", "B", "C")
BEST = {"A": {"learning_rate": 0.002}, "B": {"target_cap": 300}, "C": {"batch_size": 128}}
GOLD_FIELD = {"A": "learning_rate_off", "B": "target_cap_off", "C": "batch_size_off"}
PARENT_VALUE = {"A": 0.65, "B": 30.0, "C": 30.0}
GOLD_VALUE = {"A": 0.8, "B": 10.0, "C": 10.0}
EARLIER_VALUE = {"A": 0.55, "B": 60.0, "C": 60.0}
L0, L1 = ep.LADDER[0][1], ep.LADDER[1][1]


class FakeLedger:
    def remaining(self):
        return {"tokens": 10_000_000}


RealEvaluator = es.Evaluator    # 进化用的替身会顶掉 es.Evaluator；单独测打点时要用真的


class FakeEvaluator:
    """LLM 替身。缺省：只试默认配置，然后选 parent（命中率 0，收益 0.8125）。
    follow=True 时，提示词里出现"实验账本"（L2 编辑）就给出最优方案并采用。
    tradeoff=True 时，带编辑的提示词在 sub-A-r01 上拿到最优、其余记录改为采用坏候选（命中率升、收益降）。"""
    calls = 0
    follow = False
    tradeoff = False

    def __init__(self, offline=False):
        self.offline = offline
        self.client = None if offline else object()
        self.ledger = FakeLedger()
        self.cache = {(row["prompt_sha256"], row["record_id"], row.get("record_sha256")): row
                      for row in ep.read_jsonl(es.CACHE)}

    def decide(self, prompt_text, record):
        rev = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        key = (ep.sha(prompt_text), record["id"], rev)
        if key in self.cache:
            return dict(self.cache[key], cached=True)
        key_name = record["dataset_key"]
        edited = "判据" in prompt_text or "实验账本" in prompt_text
        good = (type(self).follow and "实验账本" in prompt_text) or (
            type(self).tradeoff and edited and record["id"] == "sub-A-r01")

        def ask(system, messages, max_tokens):
            type(self).calls += 1
            request = json.loads(messages[-1]["content"])
            if "invalid_reply_error" in request:            # 被重问时直接给合法回复
                request["phase"] = request.get("phase") or getattr(self, "reask_phase", "select")
            if request["phase"] == "plan":
                trial = record["gold"]["trial"] if good else dict(cs.DEFAULTS[key_name])
                reply = {"action": "train", "trials": [trial]}
            else:
                weak = type(self).tradeoff and edited and not good
                reply = {"select": "trial:1" if good or weak else "parent"}
            return json.dumps(reply)

        result = es.play(ask, prompt_text, record)
        # 方案阶段 600 token 两种提示词相同；取舍阶段带编辑的提示词多出 400（试验结果更长、重问更多）
        result["tokens"] = 1300 if edited else 900
        result["plan_tokens"] = 600
        ep.append_jsonl(es.CACHE, {"prompt_sha256": key[0], "record_id": record["id"], "record_sha256": rev, **result})
        self.cache[key] = result
        return result


def make_context(key, index, earlier_ids):
    """contest_submission._plan_request 的入参（parent 由 parent_shape 还原，不存）。"""
    return {"key": key, "round_index": index + 1, "task": cs._profile(key)["task"], "metric": cs.EXPECTED_METRICS[key],
            "direction": bsb.direction_of(key), "parent_id": "parent-" + key, "public_data": {"train_rows": 10},
            "platform_parent_metric": PARENT_VALUE[key], "parent_metric": PARENT_VALUE[key], "earlier": earlier_ids,
            "history_brief": [], "reference_notes": [], "ledger_outcomes": []}


def synthetic_record(key, index, all_bad=False, best=None):
    """一条父状态：每种配置一条逐 epoch 曲线，最优试验与默认试验只差一个字段，父产物介于两者之间。
    all_bad=True 时所有配置都坏，最优取舍是保持父产物；best 指定最优配置独有的一组字段取值。"""
    higher = key == "A"
    best = best or BEST[key]
    count = max(cs.ALLOWED[key]["epochs"])
    curves = {}
    for position, config in enumerate(bsb.curve_configs(key)):
        top = all(config[name] == value for name, value in best.items()) and not all_bad
        if top:
            values = [0.5, 0.6, 0.7, GOLD_VALUE[key]] + [0.7] * (count - 4) if higher \
                else [50.0, 40.0, 30.0, GOLD_VALUE[key]] + [25.0] * (count - 4)
        else:
            values = [0.0] * count if higher else [100.0 + position * 0.1] * count
        curves[bsb.option_key(config)] = {"epoch_seconds": 0.5, "initial_epochs": 16, "values": values}
    earlier = [{"artifact_id": "model-%s-round-01-1" % key, "metric": EARLIER_VALUE[key]}] if index % 2 else []
    outcomes = bsb.outcomes_from(curves, key)
    table = {**outcomes, "parent": PARENT_VALUE[key], **{item["artifact_id"]: item["metric"] for item in earlier}}
    best = max(table, key=lambda name: table[name] if higher else -table[name])
    gold = {"option": best, "value": table[best]}
    if best in outcomes:
        gold["trial"] = json.loads(best)
    return {"id": bsb.record_id(key, index + 1), "split": "test" if index % 5 == 4 else "dev",
            "dataset_key": key, "round_index": index + 1, "metric": cs.EXPECTED_METRICS[key],
            "direction": bsb.direction_of(key), "space_sha256": bsb.space_digest(),
            "context": make_context(key, index, [item["artifact_id"] for item in earlier]),
            "parent_metric": PARENT_VALUE[key], "parent_shape": {"hidden": 32, "epochs": 16, "steps": 64, "features": 128, "outputs": 6},
            "earlier": earlier, "curves": curves, "outcomes": outcomes, "gold": gold}


def write_bench(root):
    target = root / "benchmarks" / "submission" / "bench.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [synthetic_record(key, index) for key, count in STATES.items() for index in range(count)]
    target.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    return target


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """临时工作区：真实的提示词目录 / 知识库 / 工具各拷一份，账本从空开始，基准用合成数据。"""
    root = tmp_path / "ws"
    for rel in ("prompts/submission", "knowledge_base", "baselines"):
        shutil.copytree(ROOT / rel, root / rel, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "contest_submission.py", root / "contest_submission.py")   # 请求体与校验复用生产代码
    (root / "tools").mkdir()
    for tool in TOOLS:
        shutil.copy(ROOT / "tools" / tool, root / "tools" / tool)
    write_bench(root)
    monkeypatch.setenv("HARNESS_ROOT", str(root))
    return root


@pytest.fixture
def evolving(workspace, monkeypatch):
    """把 submission 进化的全部读写路径切到临时工作区，LLM 换成替身；三线注册表各只留 v1 且 active。"""
    saved = (es.ROOT, vs.ROOT)
    es.use_root(workspace)
    es.use_line("A")
    vs.use_root(workspace)
    for line in LINES:
        registry = workspace / "prompts" / "submission" / line
        manifest = read(registry / "manifest.json")
        assert manifest["line"] == line                                   # 每条线一份注册表，登记的就是这条线
        for name, entry in list(manifest["versions"].items()):
            if name != "v1":
                (registry / entry["file"]).unlink(missing_ok=True)
                del manifest["versions"][name]
        manifest["active"] = "v1"
        (registry / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for claim in read(registry / "sources.json")["claims"]:
            claim["used_in"] = None
        sources = read(registry / "sources.json")
        (registry / "sources.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    monkeypatch.setattr(es, "Evaluator", FakeEvaluator)
    FakeEvaluator.follow = False
    FakeEvaluator.tradeoff = False
    yield workspace
    es.use_root(saved[0])
    es.use_line("A")
    vs.use_root(saved[1])
    FakeEvaluator.calls = 0
    FakeEvaluator.follow = False
    FakeEvaluator.tradeoff = False


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest(line):
    return read(es.REPORTS / ("submission_latest-%s.json" % line))


def prompt_rows():
    return [row for row in ep.read_jsonl(es.LEDGER) if row.get("action") == es.EVOLVE_ACTION]


def used_versions(line):
    """被采纳且未回滚的版本占用的依据：只看这条线自己的 sources.json。"""
    return {claim["used_in"] for claim in read(workspace_registry(line) / "sources.json")["claims"] if claim["used_in"]}


def workspace_registry(line):
    return es.ROOT / "prompts" / "submission" / line


def seed_rejections(key, kinds):
    """在账本里预置历史：这类失败的前几档编辑都已被拒过。"""
    for level, kind in enumerate(kinds):
        ep.append_jsonl(es.LEDGER, {"ts": "t", "action": es.EVOLVE_ACTION, "status": "rejected",
                                    "candidate": "old-%s" % kind, "level": level, "kind": kind,
                                    "cluster": {"dataset_key": key[0], "kind": key[1]}})


def seed_every_cluster():
    for key in STATES:
        for kind in es.EDITS:
            seed_rejections((key, kind), (L0, L1))


def mined_stats():
    """切片外统计的替身：每条线上最优试验的取值固定，L2 判据一定写得出来。"""
    return {key: {"states": 4, "gold": {"trial": 4}, "fields": {
        "learning_rate": {"0.002": 4}, "target_cap": {"300": 4}, "batch_size": {"128": 4},
        "group_balanced": {"True": 4}}} for key in STATES}


def scripted(*replies):
    """按调用顺序吐出原始回复的 ask 替身，同时记下发出去的请求体（含完整消息序列 _messages）。"""
    seen = []

    def ask(system, messages, max_tokens):
        request = json.loads(messages[-1]["content"])
        seen.append({**request, "_messages": messages})
        return replies[len(seen) - 1] if len(seen) <= len(replies) else None
    return ask, seen


def default_plan(record):
    return {"action": "train", "trials": [dict(cs.DEFAULTS[record["dataset_key"]])]}


def replay(record, *replies):
    """在一条记录上按顺序回放若干原始回复。"""
    return es.play(scripted(*replies)[0], "策略正文", record)


def run_extra(*extra):
    return ep.run(["--channel", "submission", "--max-generations", "1", *extra])


# ----------------------------------------------------------------- 基准与曲线折算

def test_bench_helpers_cover_the_whitelisted_grid():
    assert [len(bsb.curve_configs(key)) for key in "ABC"] == [117, 54, 9]          # 每种配置一条曲线（A = 9 × [不调 + 12 组]）
    assert [len(bsb.trial_options(key)) for key in "ABC"] == [1872, 648, 108]     # × 轮数 × 取档方式 = 全部单试验档位
    curves = {bsb.option_key(config) for config in bsb.curve_configs("A")}
    listed = [list(option) for option in cs.CLASS_WEIGHT_FACTOR]
    assert len(listed) == 12 and all(  # 单类加倍或减半，其余为 1
        option.count(1.0) == 5 and sorted(option)[0] in (0.5, 1.0) and sorted(option)[-1] in (1.0, 2.0) for option in listed)
    assert all(bsb.option_key({"learning_rate": 0.001, "batch_size": 128, "class_weight_factor": option}) in curves
               for option in listed)                                      # 12 组各有一条曲线
    assert bsb.option_key({"learning_rate": 0.001, "batch_size": 128,
                           "class_weight_factor": [1.0] * 6}) not in curves  # 全 1 等同不填，映射到基础曲线
    stub = SimpleNamespace(meta={"hidden": 32, "paths": [0] * 128, "classes": [0] * 6})
    ones = {"action": "train", "trials": [{**cs.DEFAULTS["A"], "class_weight_factor": [1.0] * 6}]}
    assert "class_weight_factor" not in cs._plan(json.dumps(ones), "A", stub, ["parent"])["trials"][0]
    assert bsb.curve_key(cs._plan(json.dumps(ones), "A", stub, ["parent"])["trials"][0]) in curves
    factor = cs._plan(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["A"], class_weight_factor=listed[0])]}),
                      "A", stub, ["parent"])["trials"][0]
    assert factor["class_weight_factor"] == listed[0] and bsb.curve_key(factor) in curves   # 回放里没有"无法评分"的系数试验
    with pytest.raises(ValueError):                                      # 白名单之外一律拒绝
        cs._plan(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["A"], class_weight_factor=[1.5] * 6)]}),
                 "A", stub, ["parent"])
    digest = bsb.space_digest()
    assert set(bsb.optional_space()) == {"class_weight_factor", "hidden"}
    original = cs.CLASS_WEIGHT_FACTOR
    try:                                                                 # ALLOWED 之外的可选字段一变，指纹就变
        cs.CLASS_WEIGHT_FACTOR = original + ([1.0, 1.0, 1.0, 1.0, 1.0, 0.5],)
        assert bsb.space_digest() != digest
    finally:
        cs.CLASS_WEIGHT_FACTOR = original
    assert bsb.space_digest() == digest
    assert bsb.curve_key({"epochs": 8, "selection": "last", "learning_rate": 0.001, "batch_size": 64}) == \
        bsb.option_key({"learning_rate": 0.001, "batch_size": 64})
    assert set(bsb.curve_fields("B")) == {"batch_size", "group_balanced", "learning_rate", "target_cap"}
    recipe, groups = cs._recipe_for("B", {"target_cap": 300, "group_balanced": True}, ({"ids": ["B1_1", "B1_2", "B2_1"]},))
    assert recipe == {"input_transform": "none", "target_cap": 300, "balanced": True} and groups == ["B1", "B1", "B2"]
    first = bsb.test_rounds("A")
    assert len(first) == 2 and bsb.test_rounds("A") == first                   # 每条线 10 个状态里 2 个进 test，确定性
    assert "hidden" not in bsb.trial_options("A")[0]                               # 扩宽试验不在基准内
    # 第二条链：id 带链号、与第一条链不撞，test 划分独立抽取且同样确定
    assert bsb.record_id("C", 1) == "sub-C-r01" and bsb.record_id("C", 1, 2) == "sub-C2-r01"
    for key in "ABC":
        assert {bsb.record_id(key, r) for r in range(1, 11)}.isdisjoint(
            {bsb.record_id(key, r, 2) for r in range(1, 11)})
        assert len(bsb.test_rounds(key, chain=2)) == 2 and bsb.test_rounds(key, chain=2) != bsb.test_rounds(key)


def test_parent_states_follow_adoption_and_ignore_unsubmitted_rounds(tmp_path):
    """回退到父产物的轮次沿用父检查点；新协议下不提交候选的轮回执两个字段都为空，不能当成采纳。"""
    run, pkg = tmp_path / "run", tmp_path / "pkg"
    (run / "A").mkdir(parents=True)
    (run / "A" / "history.jsonl").write_text("", encoding="utf-8")
    for r, artifact in ((1, "model-A-round-01-1"), (2, None), (3, "model-A-round-03-1"), (4, None)):
        receipt = {"round": r, "artifact_id": artifact, "error": "",
                   "finish": {"selected_artifact_id": artifact},
                   "public": {"macro_f1": 0.7 + 0.1 * r} if artifact else None}
        if artifact:
            receipt["payload_dir"] = str(run / "A" / ("round-%02d" % r) / "trials" / "trial-1")
        # parent_states 需要完整十份回执：其余轮次补成空回执
        (run / "A" / ("receipt-%02d.json" % r)).write_text(json.dumps(receipt), encoding="utf-8")
    for r in range(5, 11):
        (run / "A" / ("receipt-%02d.json" % r)).write_text(
            json.dumps({"round": r, "artifact_id": None, "finish": {"selected_artifact_id": None}}), encoding="utf-8")
    states = bsb.parent_states("A", str(run), pkg)
    adopted1, adopted3 = states[2]["parent"], states[4]["parent"]
    assert states[1]["parent_id"] == "baseline-A" and states[1]["parent"] == pkg / bsb.CONFIG["A"]
    assert states[2]["parent"] == adopted1 and states[2]["parent_id"] == "model-A-round-01-1"
    assert states[3]["parent"] == adopted1 and states[3]["parent_metric"] == pytest.approx(0.8)
    assert states[4]["parent"] == adopted3 and states[4]["parent_id"] == "model-A-round-03-1"
    assert states[10]["parent"] == adopted3                               # 连续未采纳的轮次一直沿用
    assert [item["artifact_id"] for item in states[3]["earlier"]] == ["model-A-round-01-1"]   # 未提交的轮不进既有产物
    assert len(states[10]["earlier"]) == 2
    assert adopted1 != adopted3


def test_curves_are_reused_for_the_same_parent_checkpoint(tmp_path, monkeypatch):
    """同一个父检查点出现在多个父状态里（起点包、连续 skip、另一条链）时，曲线只续训一次；落盘后跨进程也能复用。"""
    datasets = (tmp_path / "train.jsonl", tmp_path / "validation.jsonl")
    parent = SimpleNamespace(meta={"hidden": [8], "epochs": 16, "steps": 10, "paths": ["a", "b"], "classes": [0, 1]})
    monkeypatch.setattr(bsb.Model, "load", lambda path: parent)
    monkeypatch.setattr(bsb.cs, "_public_summary",
                        lambda rnd, config, datasets: (tmp_path / "ckpt", 0, {"local_parent_validation": {"macro_f1": 0.7}}))
    monkeypatch.setattr(bsb.cs, "_reference_notes", lambda key, summary: ([], {}))
    max_epochs = max(cs.ALLOWED["A"]["epochs"])
    runs = []

    def fake_run(key, trial, *args):
        runs.append(trial)
        return ({"training_seconds": 10.0, "initial_epochs": 16},
                [{"validation": {"macro_f1": 0.6 + index * 0.001}} for index in range(trial["epochs"])])

    monkeypatch.setattr(bsb, "_run", fake_run)
    state = {"parent": tmp_path, "parent_id": "baseline-A", "parent_metric": None, "history": [], "ledger": [], "earlier": []}
    cache = {}
    first = bsb.build_state("A", 1, state, datasets, {"task": "cls"}, "macro_f1", check=False, curve_cache=cache)
    assert len(runs) == len(bsb.curve_configs("A")) and first.pop("_reused") is False
    later = dict(state, history=[{"id": "model-A-round-03-1"}], ledger=[{"action": "train"}])
    second = bsb.build_state("A", 4, later, datasets, {"task": "cls"}, "macro_f1", check=True,
                             chain=2, curve_cache=cache)
    assert len(runs) == len(bsb.curve_configs("A"))                    # 第二个状态没有再续训，核对结果沿用第一次的
    assert second.pop("_reused") is True and second["curves"] == first["curves"] and second["check"] == first["check"]
    assert second["id"] == "sub-A2-r04" and second["context"]["history_brief"] == [{"id": "model-A-round-03-1"}]
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "records_A.jsonl").write_text(json.dumps(first) + "\n", encoding="utf-8")
    (tmp_path / "out" / "records_A_c2.jsonl").write_text(json.dumps(second) + "\n", encoding="utf-8")
    reloaded = bsb.load_curve_cache(tmp_path / "out", "A")
    assert list(reloaded) == list(cache) and reloaded[list(cache)[0]][0] == first["curves"]


def test_curve_derivation_matches_direct_runs(tmp_path):
    """一条跑到最大轮数的曲线，折算出的 best/last 档位结局必须与 _run_trial 口径直接续训的值同值。"""
    from test_official_submission import write_public
    train, validation = write_public(tmp_path, "A")
    parent = tmp_path / "parent"
    train_run("A", train, validation, parent, epochs=1)
    datasets = cs._load_public(SimpleNamespace(data=SimpleNamespace(train_path=str(train), validation_path=str(validation))),
                               cs._profile("A"))
    config = {"learning_rate": 0.002, "batch_size": 64}
    checkpoint = parent / "checkpoint.npz"
    report, records = bsb._run("A", {**config, "epochs": 28}, train, validation, checkpoint, datasets, "curve", "last")
    curve = {"values": [item["validation"]["macro_f1"] for item in records]}
    assert len(curve["values"]) == 28 and report["selection"]["mode"] == "last"
    for epochs, selection in ((28, "best"), (12, "best"), (8, "last"), (2, "best")):
        direct = bsb._run("A", {**config, "epochs": epochs, "selection": selection}, train, validation, checkpoint,
                          datasets, "direct", selection)[0]
        assert bsb.outcome(curve, epochs, selection, "higher") == direct["validation_after"]["macro_f1"]


# ----------------------------------------------------------------- 回放与评分

def test_play_runs_both_phases_with_production_rules_and_scores_the_final_choice():
    record = synthetic_record("A", 0)
    gold = {"action": "train", "trials": [record["gold"]["trial"]]}
    ask, seen = scripted(json.dumps(gold), '{"select":"trial:1"}')
    good = es.play(ask, "策略正文", record)
    assert (good["schema_error"], good["select"], good["value"], good["utility"]) == ("", "trial:1", 0.8, 1.0)
    assert [item["phase"] for item in seen] == ["plan", "select"]                     # 每轮两次调用：先方案后取舍
    assert seen[0]["instruction"].startswith("策略正文\n" + cs.PLAN_CONTRACT[:20])
    assert seen[1]["trials"][0]["metric"] == 0.8 and seen[1]["options"] == ["parent", "trial:1"]

    ask, seen = scripted(json.dumps(default_plan(record)), '{"select":"trial:1"}')
    bad = es.play(ask, "策略正文", record)
    assert bad["value"] == 0.0 and bad["utility"] == 0.0                            # 采用了更差的候选
    ask, _ = scripted(json.dumps(default_plan(record)), '{"select":"parent"}')
    kept = es.play(ask, "策略正文", record)
    assert kept["utility"] == es.utility(record, record["parent_metric"]) == 0.8125

    ask, seen = scripted('{"action":"skip","select":"parent"}')
    skipped = es.play(ask, "策略正文", record)
    assert (skipped["plan"], skipped["select"], len(seen)) == ({"action": "skip", "select": "parent"}, "parent", 1)
    ask, seen = scripted('{"action":"skip","select":"model-A-round-01-1"}')
    earlier = synthetic_record("A", 1)                                                # 有既有产物时可以选回它
    assert es.play(ask, "策略正文", earlier)["value"] == EARLIER_VALUE["A"]

    # 格式与范围按生产口径严格校验：不修补、不回退
    for plan_raw, select_raw, phase in (("not json", None, "plan"), ('{"action":"train","trials":[]}', None, "plan"),
                                        ('{"action":"skip","select":"trial:1"}', None, "plan"),
                                        (json.dumps(default_plan(record)), '{"select":"trial:2"}', "select"),
                                        (json.dumps(default_plan(record)), "oops", "select")):
        ask, _ = scripted(plan_raw, select_raw)
        assert es.play(ask, "策略正文", record)["schema_error"].startswith(phase + ": ")
    ask, _ = scripted(None)
    assert es.play(ask, "策略正文", record)["schema_error"] == "plan: llm_unavailable"
    ask, _ = scripted(json.dumps(default_plan(record)), None)
    assert es.play(ask, "策略正文", record)["schema_error"] == "select: llm_unavailable"


def test_play_reasks_once_like_production():
    """回放与生产走同一条 _ask_validated：校验失败把错误原文回给模型重问一次，仍不过才算 schema 错误。"""
    record = synthetic_record("A", 0)
    defaults = json.dumps(default_plan(record))
    ask, seen = scripted("not json", defaults, '{"select":"trial:3"}', '{"select":"parent"}')
    result = es.play(ask, "策略正文", record)
    assert result["schema_error"] == "" and result["select"] == "parent" and result["utility"] == 0.8125
    assert (result["reasks"], result["calls"]) == (2, 4)                     # plan、select 各重问一次
    assert [item.get("phase") for item in seen] == ["plan", None, "select", None]   # 后一条是纠正消息，没有 phase
    # 重问的请求 = 原请求 + 模型那条无效回复（assistant） + 带校验错误原文的纠正消息（user）
    assert [message["role"] for message in seen[1]["_messages"]] == ["user", "assistant", "user"]
    assert seen[1]["_messages"][1]["content"] == "not json"
    correction = json.loads(seen[1]["_messages"][2]["content"])
    assert correction["invalid_reply_error"] == "model reply is not a single JSON object"
    assert correction["instruction"] == seen[0]["instruction"] and "只回复一个满足 instruction 的 JSON 对象" in correction["requirement"]
    assert seen[1]["_messages"][0]["content"] == seen[0]["_messages"][0]["content"]
    assert "select must be one of ['parent', 'trial:1']" in json.loads(seen[3]["_messages"][2]["content"])["invalid_reply_error"]
    assert seen[3]["_messages"][1]["content"] == '{"select":"trial:3"}'
    # 两次都不过才算格式错误；只有一次机会时格式错误率会虚高
    ask, seen = scripted("not json", '{"action":"train","trials":[]}')
    assert es.play(ask, "策略正文", record)["schema_error"].startswith("plan: ")
    assert len(seen) == 2
    # 扩宽试验不在基准内：无法评分，但不是格式错误
    widen = {"action": "train", "trials": [dict(cs.DEFAULTS["A"], epochs=8, hidden=48)]}
    assert replay(record, json.dumps(widen))["unscored"] == "hidden_trial"

    rows = [synthetic_record("A", 0), synthetic_record("B", 0)]
    results = {row["id"]: replay(row, json.dumps(default_plan(row)), '{"select":"parent"}') for row in rows}
    scored = es.score(results, rows)
    assert (scored["best_rate"], scored["rolls"], scored["schema_errors"]) == (0, 2, 0)
    assert scored["utility_mean"] == round((es.utility(rows[0], 0.65) + es.utility(rows[1], 30.0)) / 2, 5)
    assert es.utility(rows[0], 0.65) == 0.8125
    assert es.constant_policies(rows)["A"]["parent"]["utility_mean"] == 0.8125


def test_failure_kinds_separate_skip_rollback_adoption_plan_and_format():
    record = synthetic_record("A", 0)
    defaults = json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["A"])]})
    run = lambda *replies, rec=record: es.play(scripted(*replies)[0], "策略正文", rec)  # noqa: E731
    assert es.failure_kinds(record, run(defaults, '{"select":"parent"}')) == ["learning_rate_off"]   # 取舍对，方案没覆盖最优
    assert es.failure_kinds(record, run(defaults, '{"select":"trial:1"}')) == ["false_adopt"]        # 采用更差的候选
    assert es.failure_kinds(record, run('{"action":"skip","select":"parent"}')) == ["skip_miss"]     # 有试验可训却跳过
    assert es.failure_kinds(record, run("oops")) == ["schema_error"]
    assert es.failure_kinds(record, run(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["A"], hidden=48)]}))) == []
    assert es.failure_kinds(record, run(json.dumps({"action": "train", "trials": [record["gold"]["trial"]]}),
                                        '{"select":"trial:1"}')) == []
    # 父产物已优于全部档位：保持父产物没问题；采用候选或选回更差的既有产物是误采纳
    stuck = synthetic_record("A", 1, all_bad=True)
    assert stuck["gold"]["option"] == "parent"
    assert es.failure_kinds(stuck, run(defaults, '{"select":"parent"}', rec=stuck)) == []
    assert es.failure_kinds(stuck, run(defaults, '{"select":"trial:1"}', rec=stuck)) == ["false_adopt"]
    assert es.failure_kinds(stuck, run('{"action":"skip","select":"model-A-round-01-1"}', rec=stuck)) == ["false_adopt"]
    # 方案只试了默认配置的相邻批大小并保持父产物：按与最优档位不同的字段归类
    wide = synthetic_record("A", 2, best={"batch_size": 64})                   # 最优试验只差批大小的父状态
    assert es.failure_kinds(wide, run(json.dumps(default_plan(wide)), '{"select":"parent"}', rec=wide)) == ["batch_size_off"]
    # 试到了最优配置但轮数太短（没到验证最优点）就停：同样算方案没覆盖最优档位
    short = {"action": "train", "trials": [dict(record["gold"]["trial"], epochs=2)]}
    assert es.failure_kinds(record, run(json.dumps(short), '{"select":"parent"}')) == ["epochs_off"]
    # 同一配置换成 selection=last 且轮数正好停在验证最优点：与 best 同值，算拿到最优
    lucky = {"action": "train", "trials": [dict(record["gold"]["trial"], epochs=4, selection="last")]}
    assert es.failure_kinds(record, run(json.dumps(lucky), '{"select":"trial:1"}')) == []
    short = {"action": "train", "trials": [dict(record["gold"]["trial"], epochs=2)]}   # 没训到验证最优点就停
    assert es.failure_kinds(record, run(json.dumps(short), '{"select":"parent"}')) == ["epochs_off"]
    assert es.failure_kinds(synthetic_record("B", 0), run(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["B"])]}),
                                                          '{"select":"parent"}', rec=synthetic_record("B", 0))) == ["target_cap_off"]
    assert es.failure_kinds(synthetic_record("C", 0), run(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["C"])]}),
                                                          '{"select":"parent"}', rec=synthetic_record("C", 0))) == ["batch_size_off"]


def test_cluster_and_ledger_statistics():
    rows = [synthetic_record("A", 0), synthetic_record("A", 1), synthetic_record("A", 2), synthetic_record("B", 0)]
    results = {row["id"]: replay(row, json.dumps(default_plan(row)), '{"select":"parent"}') for row in rows}
    results[rows[3]["id"]] = replay(rows[3], "oops")
    clusters = es.cluster(rows, results)
    assert [(item["dataset_key"], item["kind"], item["count"]) for item in clusters] == [
        ("B", "schema_error", 1), ("A", "learning_rate_off", 3)]                     # 按损失排序
    results[rows[1]["id"]] = es.play(scripted(json.dumps({"action": "train", "trials": [rows[1]["gold"]["trial"]]}),
                                              '{"select":"trial:1"}')[0], "策略正文", rows[1])
    assert next(item for item in es.cluster(rows, results) if item["kind"] == "learning_rate_off")["records"] == [
        rows[0]["id"], rows[2]["id"]]                                     # 拿到最优就是没问题，不进该聚类

    stats = es.option_stats(rows[:3])
    assert stats["A"]["states"] == 3 and stats["A"]["gold"] == {"trial": 3}
    assert stats["A"]["fields"]["learning_rate"] == {"0.002": 3} and stats["A"]["fields"]["epochs"] == {"4": 3}
    top = {"dataset_key": "A", "kind": "learning_rate_off"}
    assert "最优试验里 learning_rate=0.002 占 3/3" in es.table_sentence(top, stats)
    assert es.table_sentence({"dataset_key": "C", "kind": "target_cap_off"}, stats) is None   # 切片外没有该线
    assert es.table_sentence({"dataset_key": "B", "kind": "target_cap_off"}, stats) is None   # 只有 1 个状态：不当规律
    rollback = {"B": {"states": 4, "gold": {"parent": 1, "trial": 3}, "fields": {}}}
    assert "1 个应保持父产物" in es.table_sentence({"dataset_key": "B", "kind": "false_adopt"}, rollback)
    assert "3 个应采用更好的产物、仅 1 个应保持父产物" in es.table_sentence({"dataset_key": "B", "kind": "false_rollback"}, rollback)
    assert "3 个存在优于全部既有产物的试验" in es.table_sentence({"dataset_key": "B", "kind": "skip_miss"}, rollback)
    for kind in ("false_adopt", "false_rollback", "skip_miss"):                   # 没有对应的状态就不编判据
        assert es.table_sentence({"dataset_key": "B", "kind": kind}, {"B": {"states": 4, "gold": {}, "fields": {}}}) is None
    assert es.table_sentence({"dataset_key": "B", "kind": "schema_error"}, rollback) is None
    assert set(es.EDITS) == set(es.PROCEDURES) == set(es.QUERIES) == set(es.CLAIM_MAP)   # 每类失败都有三级编辑与依据


def test_request_matches_the_production_payload(evolving):
    record = synthetic_record("B", 0)
    ask, seen = scripted(json.dumps({"action": "train", "trials": [dict(cs.DEFAULTS["B"])]}), '{"select":"parent"}')
    assert es.play(ask, "策略正文", record)["schema_error"] == ""
    plan, select = seen
    assert set(plan) - {"_messages"} == {"phase", "instruction", "dataset_key", "round_index", "task", "metric", "metric_direction",
                         "policy_space", "parent", "platform_parent_metric", "earlier_artifacts", "recent_history",
                         "ledger_outcomes", "public_data", "reference_notes"}
    assert plan["policy_space"]["trial_fields"]["target_cap"] == [300, 400, 500]
    assert plan["policy_space"]["epoch_cost"] and plan["policy_space"]["max_trials"] == cs.BUDGET["B"]["max_trials"]
    assert select["trials"][0]["config"] == dict(cs.DEFAULTS["B"]) and select["trials"][0]["index"] == 1
    assert select["options"] == ["parent", "trial:1"] and select["parent"]["artifact_id"] == "parent-B"


# ----------------------------------------------------------------- 触发与闭环

def test_trigger_tracks_this_lines_submission_ledger_only(evolving):
    base = es.fingerprints()                                           # A 线（夹具缺省）
    assert ep.trigger_due(base, path=es.TRIGGER) == (True, ["first_run"])
    ep.save_trigger(base, "ran", "v1", es.TRIGGER)

    ep.append_jsonl(es.LEDGER, {"ts": "t", "action": es.EVOLVE_ACTION, "status": "rejected", "line": "A"})
    ep.append_jsonl(es.LEDGER, {"ts": "t", "action": "submission_source_verify", "status": "ok"})
    assert es.fingerprints() == base                                   # 进化自己写的账本行不触发
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (False, [])

    ep.append_jsonl(es.SUBMISSION_LEDGER, {"stage": "gate", "verdict": "promote"})
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (False, [])   # 旧闭环的闸门行与它无关
    for line in ("B", "C"):                                            # 别的线新跑一轮：A 线不重跑
        ep.append_jsonl(es.SUBMISSION_LEDGER, {"ts": "t", "stage": cs.LEDGER_STAGE, "dataset_key": line,
                                               "round_index": 1, "model_call_id": "c%s" % line, "action": "train",
                                               "agent_select": "trial:1", "candidate_metric": 0.7})
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (False, [])
    es.use_line("B")                                                   # B 线自己的触发文件还没建：首轮
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (True, ["first_run"])
    bench_b = es.fingerprints()["bench_sha256"]
    es.use_line("A")
    ep.append_jsonl(es.SUBMISSION_LEDGER, {"ts": "t", "stage": cs.LEDGER_STAGE, "dataset_key": "A",
                                           "round_index": 1, "model_call_id": "c1", "action": "train",
                                           "agent_select": "trial:1", "candidate_metric": 0.7})
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (True, ["submission_ledger"])   # 新一轮提交 → 触发
    # 基准记录也只算本线的：改动 B 线的记录不改变 A 线的指纹，B 线自己的指纹会变
    base = es.fingerprints()
    es.BENCH.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in [
        {**row, "round_index": 99} if row["dataset_key"] == "B" else row for row in ep.read_jsonl(es.BENCH)]),
        encoding="utf-8")
    assert es.fingerprints() == base
    es.use_line("B")
    assert es.fingerprints()["bench_sha256"] != bench_b


def test_bench_must_match_the_current_decision_space(evolving):
    for line in LINES:                                                 # 只回放本线的父状态
        es.use_line(line)
        rows = es.load_bench()
        assert len(rows) == STATES[line] and {row["dataset_key"] for row in rows} == {line}
    es.use_line("B")
    row = next(item for item in ep.read_jsonl(es.BENCH) if item["id"] == "sub-B-r01")
    row["space_sha256"] = "stale"
    es.BENCH.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="决策空间不一致"):
        es.load_bench()


def test_passing_candidate_is_promoted_and_bound_to_its_evidence(evolving, monkeypatch, capsys):
    seed_every_cluster()                                               # L0 / L1 已被拒 → 直接上 L2
    monkeypatch.setattr(es, "option_stats", lambda rows: mined_stats())
    FakeEvaluator.follow = True
    assert run_extra() == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "ran"
    for line in LINES:                                                 # 三线各进各的：注册表、报告、依据绑定互不相干
        es.use_line(line)
        report = latest(line)
        adopted = report["generations"][0]["adopted"]
        assert adopted and report["line"] == line and report["final"]["active"] == adopted   # 自动晋升
        assert report["final"]["score"]["best_rate"] == 1.0 and report["source_verify"]["ok"] is True
        assert pr.load_manifest(es.PR_DIR)["active"] == adopted
        entry = pr.load_manifest(es.PR_DIR)["versions"][adopted]
        assert entry["parent"] == "v1" and entry["metrics"]["gate"]["passed"] is True and entry["metrics"]["level"] == 2
        assert entry["metrics"]["token_ratio"] == 1.0                 # 只算方案阶段；按总 token 是 1.44，会被拒
        assert "实验账本（切片外 dev 反事实）" in pr.load(adopted, es.PR_DIR)["text"]
        assert pr.load("v1", es.PR_DIR)["sha256"] == "sha256:" + hashlib.sha256(
            (ROOT / "prompts" / "submission" / line / "v1.md").read_bytes()).hexdigest()      # 旧版本原文不动
        assert used_versions(line) == {adopted}                        # 采纳后才把依据绑定到版本
        bound = {claim["id"] for claim in read(es.PR_DIR / "sources.json")["claims"] if claim["used_in"] == adopted}
        assert bound and bound <= {claim["id"] for claim in read(es.PR_DIR / "sources.json")["claims"]}
        assert pr.load_manifest(es.PR_DIR)["versions"]["v1"]["metrics"]["submission_bench"]["best_rate"] == 0.0
        assert pr.verify(es.PR_DIR) == [] and read(es.REPORTS / ("sources_submission-%s.json" % line))["failed"] == 0
        # test 切片全程封存：评估只在 dev 上（仓库发布版 bench 脱敏后无 split 标注，断言空集即过）
        test_ids = {row["id"] for row in es.load_bench() if row.get("split") == "test"}
        assert not (test_ids & set(report["bench"]["slice_ids"]))
    evolved = [row for row in prompt_rows() if row.get("line")]             # 预置的历史行没有 line
    assert len(evolved) == 3 and {row["line"] for row in evolved} == set(LINES)
    assert all(row["line"] == row["cluster"]["dataset_key"] for row in evolved)   # 账本行记下是哪条线

    spent = FakeEvaluator.calls
    assert run_extra() == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "skipped"
    assert FakeEvaluator.calls == spent                               # 指纹没变：零模型调用


def test_score_versions_only_scores_and_leaves_the_registry_alone(evolving, capsys):
    before = {line: (workspace_registry(line) / "manifest.json").read_text(encoding="utf-8") for line in LINES}
    assert ep.run(["--channel", "submission", "--score-versions", "v1"]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["status"] == "scored" and set(summary["lines"]) == set(LINES)
    for line in LINES:
        item = summary["lines"][line]
        assert item["line"] == line and item["active"] == "v1" and item["active_unchanged"] is True
        assert item["scores"]["v1"]["slice"]["best_rate"] == 0.0
        assert item["scores"]["v1"]["best_rate_by_line"] == {line: 0.0}
        report = read(item["report"])
        assert report["mode"] == "score_only" and report["line"] == line
        assert report["active"] == report["active_after"] == "v1"
        # 评估切片：每条线按缺省切片大小取，且只含本线记录
        records = report["scores"]["v1"]["records"]
        assert len(records) == min(es.DEFAULT_EVAL_SIZE, DEV[line])
        assert {row["id"].split("-")[1] for row in records} == {line}       # 记录 id 形如 sub-B-r01
        assert (workspace_registry(line) / "manifest.json").read_text(encoding="utf-8") == before[line]   # 不写注册表
        assert not (es.REPORTS / ("trigger_submission-%s.json" % line)).exists()                       # 不消费触发
    assert prompt_rows() == []                                        # 不写进化账本
    # 指定 --line 只处理这一条线，收尾摘要是扁平的
    assert ep.run(["--channel", "submission", "--score-versions", "v1", "--line", "B"]) == 0
    one = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert one["line"] == "B" and "lines" not in one and one["scores"]["v1"]["best_rate_by_line"] == {"B": 0.0}
    with pytest.raises(SystemExit, match="未登记"):
        ep.run(["--channel", "submission", "--score-versions", "v9", "--line", "A"])


def test_changed_rules_block_evolution_before_the_trigger_is_consumed(evolving, capsys):
    assert pg.lock_rules(es.ROOT)["ok"]                                # 先按当前规则落锁
    path = es.REPORTS / "gate_rules.json"
    held = read(path)
    held["sha256"] = "sha256:stale"                                    # 规则代码改了，锁没重打
    path.write_text(json.dumps(held, ensure_ascii=False), encoding="utf-8")
    assert run_extra() == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["status"] == "blocked" and {item["reason"] for item in summary["lines"].values()} == {"gate_rules_changed"}
    assert FakeEvaluator.calls == 0                                     # 不评估、不编辑
    assert not (es.REPORTS / "trigger_submission-A.json").exists()      # 触发没被消费
    assert latest("A")["prompt_track"]["reason"] == "gate_rules_changed"
    assert all(pr.load_manifest(workspace_registry(line))["active"] == "v1" for line in LINES)
    assert pg.lock_rules(es.ROOT)["ok"] is False                        # 不确认就一直拦
    assert pg.lock_rules(es.ROOT, confirm=True)["ok"] is True           # 确认后重锁，留下旧锁记录
    assert read(path)["history"][0]["sha256"] == "sha256:stale"
    spent = FakeEvaluator.calls
    assert run_extra() == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["status"] == "ran"
    assert FakeEvaluator.calls > spent


class CountingClient:
    """每次调用记 100 token；按请求阶段吐出给定回复。"""

    def __init__(self, record):
        self.spent = self.calls = 0
        self.last_error = None
        self.replies = {"plan": json.dumps(default_plan(record)), "select": json.dumps({"select": "parent"})}

    def stats(self):
        return {"tokens": self.spent}

    def chat(self, system, content, max_tokens=None):
        self.calls += 1
        self.spent += 100
        return self.replies[json.loads(content)["phase"]]


def test_plan_and_select_tokens_are_recorded_separately(evolving):
    record = synthetic_record("A", 0)
    marks = []
    ask, _ = scripted(json.dumps(default_plan(record)), json.dumps({"select": "parent"}))
    result = es.play(ask, "策略正文", record, mark=marks.append)
    assert marks == ["plan"] and result["calls"] == 2 and result["select"] == "parent"
    skip, _ = scripted(json.dumps({"action": "skip", "select": "parent"}))
    assert es.play(skip, "策略正文", record, mark=marks.append)["calls"] == 1 and marks == ["plan", "plan"]

    evaluator = RealEvaluator(offline=True)                            # 真实的评估器：方案阶段结束时打点
    evaluator.offline, evaluator.client = False, CountingClient(record)
    first = evaluator.decide("策略正文", record)
    assert first["tokens"] == 200 and first["plan_tokens"] == 100
    assert evaluator.decide("策略正文", record)["cached"] is True       # 分开记过的结果照常走缓存
    stale = [{key: value for key, value in row.items() if key != "plan_tokens"} for row in ep.read_jsonl(es.CACHE)]
    es.CACHE.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in stale), encoding="utf-8")
    again = RealEvaluator(offline=True)                                 # 没分开记的旧缓存作废，重新评估
    again.offline, again.client = False, CountingClient(record)
    assert again.decide("策略正文", record)["plan_tokens"] == 100 and again.client.calls == 2


def test_token_growth_uses_the_plan_phase_only():
    current = {"tokens_per_decision": 200.0, "plan_tokens_per_decision": 100.0}
    trained = {"tokens_per_decision": 260.0, "plan_tokens_per_decision": 100.0}
    assert es.token_growth(trained, current) == 1.0                     # 取舍阶段多出的 token 不算在提示词头上
    assert es.token_growth({**trained, "plan_tokens_per_decision": 110.0}, current) == 1.1
    assert es.token_growth({"tokens_per_decision": 260.0}, {"tokens_per_decision": 200.0}) == 1.3   # 没分开记：退回总 token


def test_rejected_edits_escalate_and_never_activate(evolving):
    assert run_extra() == 0
    es.use_line("A")
    manifest = pr.load_manifest(es.PR_DIR)
    assert manifest["active"] == "v1"
    tried = latest("A")["generations"][0]["tried"]
    assert len(tried) == 1 and tried[0]["cluster"]["dataset_key"] == "A"   # 切片里只剩本线的失败
    assert all(item["level"] == 0 and item["gate"]["passed"] is False for item in tried)
    assert all(pr.load(name, es.PR_DIR)["metrics"]["gate"]["passed"] is False
               for name in manifest["versions"] if name != "v1")
    assert used_versions("A") == set()                                # 被拒版本不占用任何依据
    l0 = pr.load(tried[0]["candidate"], es.PR_DIR)["text"]
    assert es.EDITS[tried[0]["cluster"]["kind"]] in l0              # L0：末段追加判据
    assert ep.trigger_due(es.fingerprints(), path=es.TRIGGER) == (True, ["pending"])
    # B、C 线同样只登记被拒版本、active 不变；三线各写各的报告与触发文件
    for line in ("B", "C"):
        es.use_line(line)
        assert pr.load_manifest(es.PR_DIR)["active"] == "v1" and latest(line)["generations"]
        assert (es.REPORTS / ("trigger_submission-%s.json" % line)).exists() and used_versions(line) == set()

    # 第二轮：账本记着 L0 全败，同类失败升到 L1（前置决策程序）；active 仍是 v1
    assert run_extra("--force") == 0
    es.use_line("A")
    assert pr.load_manifest(es.PR_DIR)["active"] == "v1"
    tried = latest("A")["generations"][0]["tried"]
    assert tried and all(item["level"] == 1 for item in tried)
    assert es.PROCEDURES[tried[0]["cluster"]["kind"]] in pr.load(tried[0]["candidate"], es.PR_DIR)["text"]
    # 第三轮：升到 L2，但切片外的 dev 挖不出统计 → 不登记、不花模型调用
    spent = FakeEvaluator.calls
    es.use_line("A")
    versions = set(pr.load_manifest(es.PR_DIR)["versions"])
    assert run_extra("--force", "--eval-size", "0") == 0
    tried = latest("A")["generations"][0]["tried"]
    assert tried and all(str(item.get("skipped", "")).startswith("edit ladder exhausted") for item in tried)
    assert FakeEvaluator.calls == spent and set(pr.load_manifest(es.PR_DIR)["versions"]) == versions


def test_candidate_that_hits_best_more_often_but_loses_utility_is_rejected(evolving):
    FakeEvaluator.tradeoff = True
    assert run_extra() == 0
    es.use_line("A")
    first = latest("A")["generations"][0]["tried"][0]
    assert first["gain_best_rate"] > 0 and first["gain_utility"] < 0        # 多命中一条，但平均收益下降
    assert first["gate"]["passed"] is False and first["gate"]["no_regression"] is True
    assert pr.load_manifest(es.PR_DIR)["active"] == "v1" and used_versions("A") == set()


def test_promoted_prompt_is_rolled_back_when_sources_fail_verification(evolving, monkeypatch):
    seed_every_cluster()
    monkeypatch.setattr(es, "option_stats", lambda rows: mined_stats())
    FakeEvaluator.follow = True
    for path in (es.KB_DIR / "corpus").glob("*.txt"):               # 语料被篡改：sha 对不上
        path.write_text(path.read_text(encoding="utf-8") + "\n[tampered]", encoding="utf-8")
    assert run_extra() == 0
    for line in LINES:
        es.use_line(line)
        report = latest(line)
        adopted = report["generations"][0]["adopted"]
        assert adopted and report["line"] == line                    # 门禁确实通过了
        manifest = pr.load_manifest(es.PR_DIR)
        assert manifest["active"] == "v1"                            # 但引证不成立 → 自动回滚
        assert manifest["versions"][adopted]["metrics"]["rolled_back"]["reason"] == "source verification failed"
        assert report["source_verify"]["rolled_back"] is True
        assert used_versions(line) == set()                          # 回滚版本不再占用任何依据
        rollback = next(row for row in ep.read_jsonl(es.LEDGER)
                        if row.get("action") == "submission_prompt_rollback" and row.get("line") == line)
        assert rollback["from"] == adopted and rollback["to"] == "v1"


def test_pending_verification_is_rechecked_and_fails_at_the_next_checkpoint(evolving):
    seed_every_cluster()
    monkeypatch_option_stats = mined_stats
    es.option_stats = lambda rows: monkeypatch_option_stats()          # 两条线都够 L2 样本
    es.use_line("A")
    pr.record_metrics("v1", {"verification": {
        "parent": "v1", "status": "pending", "condition": "best_rate >= 1.0",
        "baseline": {"best_rate": 1.0, "utility_mean": 1.0, "records": 5}}}, root=es.PR_DIR)
    assert run_extra("--force") == 0
    failed = [row for row in ep.read_jsonl(es.LEDGER)
              if row.get("action") == "submission_prompt_verification_failed" and row.get("line") == "A"]
    assert failed and failed[0]["from"] == "v1"                        # 条件不成立：自动退回 parent 并记账
    es.use_line("A")
    verification = pr.load_manifest(es.PR_DIR)["versions"]["v1"]["metrics"]["verification"]
    history = pr.load_manifest(es.PR_DIR)["versions"]["v1"]["metrics"]["verification_history"]
    # 条件不成立：failed 判定移入 verification_history 保留；回退再激活 v1 挂上新的回退复验条件（pending）
    assert history[-1]["status"] == "failed" and history[-1]["result"]["ok"] is False
    assert verification["status"] == "pending" and verification["parent"] in ("v1",)


def test_offline_run_only_verifies_sources(workspace):
    cfg = load_config()
    out = knowledge.evolve(cfg, channel="submission", offline=True)
    assert out["status"] == "offline" and out["returncode"] == 0, out
    assert set(out["summary"]["lines"]) == set(LINES)
    for line in LINES:
        assert out["summary"]["lines"][line]["source_verify"]["ok"] is True
        assert read(workspace / "state" / "prompt_evolution" / ("sources_submission-%s.json" % line))["failed"] == 0
        assert not (workspace / "state" / "prompt_evolution" / ("trigger_submission-%s.json" % line)).exists()
    actions = [row.get("action") for row in ep.read_jsonl(workspace / "state" / "knowledge_ledger.jsonl")]
    assert "submission_source_verify" in actions and "evolve_chain" in actions
    assert es.EVOLVE_ACTION not in actions                                    # 只做质检，不跑进化


def test_channel_flag_reaches_the_submission_loop(workspace, monkeypatch):
    seen = {}

    def fake_run(argv=None):
        seen["argv"] = argv
        return 0

    monkeypatch.setattr(es, "run", fake_run)
    assert ep.run(["--channel", "submission", "--force", "--line", "A"]) == 0
    assert seen["argv"] == ["--channel", "submission", "--force", "--line", "A"]
    assert ep.channel_of(["--channel=submission", "--offline"]) == ("submission", ["--channel=submission", "--offline"])
    assert ep.channel_of(["--force"]) == ("decision", ["--force"])


# ----------------------------------------------------------------- 账本与三线入口

def test_ledger_view_keeps_only_this_lines_submission_rows():
    rows = [{"stage": cs.LEDGER_STAGE, "dataset_key": "A", "round_index": 1, "trials": [{"epochs": 16}], "junk": 1},
            {"stage": cs.LEDGER_STAGE, "dataset_key": "B", "round_index": 1},
            {"stage": cs.LEDGER_STAGE, "dataset_key": "A", "round_index": 2, "agent_select": "parent"},
            {"stage": "gate", "dataset_key": "A", "round_index": 3}]
    view = cs._ledger_outcomes(rows, "A", limit=5)
    assert [row["round_index"] for row in view] == [1, 2] and "junk" not in view[0]
    assert set(view[1]) <= set(cs.LEDGER_VIEW) and view[1]["agent_select"] == "parent"


def test_run_all_merges_round_ledgers_once(tmp_path):
    sys.path.insert(0, str(ROOT / "tools" / "local_platform"))
    import run_all

    repo = tmp_path / "repo"
    (repo / "state").mkdir(parents=True)
    out = tmp_path / "run"
    for line in ("A", "B"):
        (out / line / "state").mkdir(parents=True)
        (out / line / "state" / cs.LEDGER_NAME).write_text("".join(
            json.dumps({"stage": cs.LEDGER_STAGE, "dataset_key": line, "round_index": r,
                        "model_call_id": "c%s%d" % (line, r)}) + "\n"
            for r in (1, 2)), encoding="utf-8")
    (out / "B" / "state" / cs.LEDGER_NAME).open("a", encoding="utf-8").write(
        json.dumps({"stage": "gate", "dataset_key": "B", "round_index": 3}) + "\n")
    assert run_all.merge_ledger(out, ("A", "B"), repo=repo) == 4
    assert run_all.merge_ledger(out, ("A", "B"), repo=repo) == 0     # 同一轮不重复并入
    merged = [json.loads(line) for line in (repo / "state" / cs.LEDGER_NAME).read_text(encoding="utf-8").splitlines()]
    assert [row["round_index"] for row in merged if row["dataset_key"] == "B"] == [1, 2]   # 旧闭环的闸门行不并入
