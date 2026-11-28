"""提示词分层与门禁规则（g2）的单元测试：内核锁、数字核验、全称断言、矛盾、样本门槛、反例、复验。"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import contest_submission as cs  # noqa: E402
import prompt_gate as pg  # noqa: E402
import prompt_registry as pr  # noqa: E402

BASE = "A 线：class_weight_factor 默认不调；在均衡之上把某一类再放大 2 倍，默认设置下六类全部变差，其他设置互有胜负。"


def registry(tmp_path, versions, active="v1"):
    """造一个最小提交通道注册表：内核与线别约束由契约锁定，版本正文由调用方给。"""
    reg = tmp_path / "prompts" / "submission" / "A"
    reg.mkdir(parents=True)
    (reg / "manifest.json").write_text(json.dumps({
        "format": "harness.prompt-registry.v1", "channel": "submission", "line": "A",
        "active": active, "versions": {}}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, text in versions:
        pr.register(name, text, parent=None if name == "v1" else versions[0][0],
                    changelog="test", metrics={}, activate=(name == active), root=reg)
    pg.ensure_kernel(reg, cs)
    return reg


def rules_all(reg):
    return pr.load_manifest(reg)


def test_kernel_is_locked_and_composed_in_front(tmp_path):
    reg = registry(tmp_path, [("v1", "正文")])
    manifest = rules_all(reg)
    prompt = pg.compose("正文", manifest)
    assert prompt.startswith(pg.KERNEL_BEGIN) and prompt.endswith("正文")
    with pytest.raises(ValueError):
        pg.compose("正文", dict(manifest, kernel=dict(manifest["kernel"], text="被换掉的内核")))


def test_activation_without_credential_is_rejected(tmp_path):
    """切 active 必须带凭据：没有、版本号对不上、批准人空着都拒绝，active 不动。"""
    reg = registry(tmp_path, [("v1", "正文"), ("v2", "正文二")], active="v1")
    for bad in (None, {}, {"version": "v2"}, pr.make_credential("v1", "manual", "user", "批准 v1")):
        with pytest.raises(ValueError):
            pr.activate("v2", root=reg, credential=bad)
    with pytest.raises(ValueError):
        pr.activate("v2", root=reg, credential={"version": "v2", "source": "manual",
                                                "approved_by": " ", "approval": "批准 v2"})
    assert pr.load_manifest(reg)["active"] == "v1"


def test_activation_is_rejected_while_frozen(tmp_path):
    """冻结期一律拒绝切换 active；回退不受限，否则复验该退的退不了。"""
    reg = registry(tmp_path, [("v1", "正文"), ("v2", "正文二")], active="v1")
    freeze = tmp_path / "state" / "prompt_evolution" / "evolve_freeze.json"
    freeze.parent.mkdir(parents=True)
    freeze.write_text(json.dumps({"reason": "test"}), encoding="utf-8")
    for source in ("manual", "auto"):
        with pytest.raises(ValueError):
            pr.activate("v2", root=reg, credential=pr.make_credential("v2", source, "user", "启用 v2"))
    assert pr.load_manifest(reg)["active"] == "v1"
    out = pr.activate("v1", root=reg, credential=pr.make_credential("v1", "rollback", "recheck", "复验不通过"))
    assert out["active"] == "v1" and out["credential"]["frozen"] is True


def test_activation_with_credential_is_recorded(tmp_path):
    """有凭据即成功：凭据写进该版本 metrics.activation 与账本，人工与自动两种来源分得开。"""
    reg = registry(tmp_path, [("v1", "正文"), ("v2", "正文二")], active="v1")
    out = pr.activate("v2", root=reg, credential=pr.make_credential(
        "v2", "manual", "user", "用户批准启用 v2", reason="dev 读数更好"))
    manifest = pr.load_manifest(reg)
    assert manifest["active"] == "v2" and out["previous"] == "v1"
    act = manifest["versions"]["v2"]["metrics"]["activation"]
    assert (act["version"], act["source"], act["approved_by"]) == ("v2", "manual", "user")
    assert act["reason"] == "dev 读数更好"
    ledger = [json.loads(line) for line in
              (tmp_path / "state" / "knowledge_ledger.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    row = [item for item in ledger if item["action"] == "prompt_activation"][-1]
    assert (row["from"], row["to"], row["source"]) == ("v1", "v2", "manual")
    assert row["version_sha256"] == manifest["versions"]["v2"]["sha256"]

    pr.register("v3", "正文三", parent="v2", changelog="门禁通过：翻转 3 条", activate=True, root=reg)
    auto = pr.load_manifest(reg)["versions"]["v3"]["metrics"]["activation"]
    assert (auto["source"], auto["approved_by"]) == ("auto", "gate")


def test_version_body_may_not_touch_the_kernel(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    manifest = rules_all(reg)
    result = pg.check_candidate(BASE, BASE + "\n<!-- KERNEL:BEGIN --> 改写", manifest, root=tmp_path)
    assert [item["rule"] for item in result["violations"]] == ["kernel_touched"]


def test_numbers_must_be_verifiable(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    manifest = rules_all(reg)
    bad = pg.check_candidate(BASE, BASE + "实测 0.797 可用。", manifest, root=tmp_path)
    assert "unverifiable_number" in [item["rule"] for item in bad["violations"]]
    good = pg.check_candidate(BASE, BASE + "学习率 0.001、续训 16 轮可作对照。", manifest, root=tmp_path)
    assert "unverifiable_number" not in [item["rule"] for item in good["violations"]]


def test_universal_claim_and_contradiction_are_rejected(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    manifest = rules_all(reg)
    result = pg.check_candidate(BASE, BASE + "单类调整也都低于不调。", manifest, root=tmp_path)
    rules = [item["rule"] for item in result["violations"]]
    assert "universal_claim" in rules and "contradiction" in rules      # 全称 + 与"互有胜负"冲突


def test_replacing_the_old_sentence_resolves_the_conflict(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    manifest = rules_all(reg)
    replaced = "A 线：class_weight_factor 默认不调；单类调整与均衡互有胜负，要试就同轮留一条不调整的对照。"
    result = pg.check_candidate(BASE, replaced, manifest, root=tmp_path)
    assert "contradiction" not in [item["rule"] for item in result["violations"]]


def test_counter_evidence_is_recorded_from_public_measurements(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    probe = tmp_path / "outputs" / "space_probe"
    probe.mkdir(parents=True)
    (probe / "class_weights.json").write_text(json.dumps({"results": {
        "lr0.001-e8": {"balanced": {"macro_f1": 0.6672}, "boost2-Ethanol": {"macro_f1": 0.7455}}}},
        ensure_ascii=False), encoding="utf-8")
    result = pg.check_candidate(BASE, BASE + "单类调整也都低于不调。", rules_all(reg), root=tmp_path)
    assert result["counter_evidence"] and "0.7455" in result["counter_evidence"][0]["detail"]


def _metrics(gain, records, support):
    return {"gain_best_rate": gain, "dev_slice": {"records": records, "best_rate": 0.6},
            "cluster": {"dataset_key": "A", "kind": "learning_rate_off", "count": support, "lost": 0.1}}


def test_recheck_rejects_a_single_flip(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    pr.register("v2", BASE + "父模型已训轮数接近上限时优先小学习率。", parent="v1", changelog="test",
                metrics=_metrics(0.2, 5, 1), root=reg)                      # 5 条里只翻转 1 条、聚类 1 条
    conclusion = pg.recheck_version(reg, "v2", root=tmp_path)
    rules = [item["rule"] for item in conclusion["reasons"]]
    assert conclusion["passed"] is False and conclusion["flips"] == 1
    assert "min_flips" in rules and "min_cluster_rows" in rules


def test_recheck_passes_with_enough_flips_and_a_conditional_sentence(tmp_path):
    reg = registry(tmp_path, [("v1", BASE)])
    pr.register("v2", BASE + "父模型已训轮数接近上限时优先小学习率。", parent="v1", changelog="test",
                metrics=_metrics(0.6, 5, 3), root=reg)                      # 3 条翻转、聚类 3 条
    conclusion = pg.recheck_version(reg, "v2", root=tmp_path)
    assert conclusion["passed"] is True and conclusion["flips"] == 3


def test_verification_record_is_falsifiable(tmp_path):
    metrics = {"parent": "v1", "dev_slice": {"best_rate": 0.6, "utility_mean": 0.8, "records": 5}}
    record = pg.verification_record(metrics, ["a", "b", "c", "d", "e"])
    assert record["status"] == "pending" and record["baseline"]["best_rate"] == 0.6
    assert pg.evaluate_verification(record, {"best_rate": 0.6, "utility_mean": 0.79})["ok"] is True
    assert pg.evaluate_verification(record, {"best_rate": 0.4, "utility_mean": 0.79})["ok"] is False


def test_gate_rules_are_versioned_and_locked(tmp_path):
    first = pg.lock_rules(tmp_path)
    assert first["ok"] and first["rules"]["version"] == pg.RULES_VERSION
    assert pg.lock_rules(tmp_path)["ok"] is True                            # 规则没变，锁照旧
    assert (tmp_path / "state" / "prompt_evolution" / "gate_rules.json").exists()
    # 规则变了：不带确认不允许重锁，带上确认才重锁并留下旧锁记录
    path = tmp_path / "state" / "prompt_evolution" / "gate_rules.json"
    held = json.loads(path.read_text(encoding="utf-8"))
    held["sha256"] = "sha256:old"
    path.write_text(json.dumps(held), encoding="utf-8")
    assert pg.lock_rules(tmp_path)["ok"] is False
    assert pg.lock_rules(tmp_path, confirm=True)["changed"] is True
    assert json.loads(path.read_text(encoding="utf-8"))["history"][0]["sha256"] == "sha256:old"


# ----------------------------------------------------------------- 删句登记、基准反例

REPLACED = "A 线：class_weight_factor 默认不调；单类调整与均衡互有胜负，要试就同轮留一条不调整的对照。"
REMOVED = ["在均衡之上把某一类再放大 2 倍，默认设置下六类全部变差，其他设置互有胜负"]   # 逗号不分句，这是一句


def test_removing_a_conclusion_without_a_reason_is_rejected(tmp_path):
    manifest = rules_all(registry(tmp_path, [("v1", BASE)]))
    rules = lambda result: [item["rule"] for item in result["violations"]]  # noqa: E731
    silent = pg.check_candidate(BASE, REPLACED, manifest, root=tmp_path)
    assert silent["removed"] == REMOVED
    assert rules(silent).count("unjustified_removal") == 1 and "missing_invalid_reason" in rules(silent)
    listed = pg.check_candidate(BASE, REPLACED, manifest, root=tmp_path, metrics={"supersedes": [REMOVED[0]]})
    assert "unjustified_removal" not in rules(listed) and "missing_invalid_reason" in rules(listed)
    declared = pg.check_candidate(BASE, REPLACED, manifest, root=tmp_path, metrics={
        "supersedes": ["在均衡之上把某一类再放大 2 倍，默认设置下六类全部变差，其他设置互有胜负。"],
        "invalid_reason": "旧句来自起点检查点上的单次实测"})
    assert not [rule for rule in rules(declared) if rule in ("unjustified_removal", "missing_invalid_reason")]
    # 拿整段旧文来充数不算逐句登记
    padding = pg.check_candidate(BASE, REPLACED, manifest, root=tmp_path, metrics={
        "supersedes": [BASE], "invalid_reason": "旧句来自起点检查点上的单次实测"})
    assert rules(padding).count("unjustified_removal") == 1
    # 只追加、不删句的候选不需要登记；新旧结论相反时，替换掉旧句就不算冲突，留着旧句才算
    old = "A 线：小学习率优于默认学习率（依据：benchmarks/submission/bench.jsonl#gold；适用：A 线）。"
    new = "A 线：小学习率低于默认学习率（依据：benchmarks/submission/bench.jsonl#gold；适用：A 线）。"
    appended = pg.check_candidate(old, old + new, manifest, root=tmp_path)
    assert appended["removed"] == [] and "contradiction" in rules(appended)
    replaced = pg.check_candidate(old, new, manifest, root=tmp_path, metrics={"supersedes": [old], "invalid_reason": "复测推翻"})
    assert replaced["violations"] == []


def write_gold(tmp_path, line, rows):
    target = tmp_path / "benchmarks" / "submission" / "bench.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_counter_examples_are_mined_from_bench_gold_for_every_field(tmp_path):
    manifest = rules_all(registry(tmp_path, [("v1", BASE)]))
    common = dict(cs.DEFAULTS["A"], batch_size=64, epochs=4, learning_rate=0.002)
    rows = [{"id": "sub-A-r%02d" % index, "dataset_key": "A", "split": "dev",
             "gold": {"trial": dict(common, learning_rate=0.001, epochs=16, batch_size=128)} if index == 4
             else {"trial": dict(common)}}
            for index in range(1, 5)]
    rows.append({"id": "sub-A-r05", "dataset_key": "A", "split": "test",                 # 封存切片不参与
                 "gold": {"trial": dict(common, learning_rate=0.0005)}})
    rows.append({"id": "sub-A-r06", "dataset_key": "A", "split": "dev", "gold": {"option": "parent"}})
    write_gold(tmp_path, "A", rows)
    scope = "（依据：benchmarks/submission/bench.jsonl#gold；适用：A 线）。"
    sentence = "A 线：学习率优先排 0.002" + scope + "续训 4–8 轮就够" + scope + "批大小取 64" + scope
    result = pg.check_candidate(BASE, BASE + "\n" + sentence, manifest, root=tmp_path)
    support = {item["topic"]: item for item in result["gold_support"]}
    assert set(support) == {"learning_rate", "epochs", "batch_size"}
    assert all(item["states"] == 4 for item in support.values())        # 有最优试验的 dev 父状态，test 与保持父产物的不算
    assert support["learning_rate"]["counter_rows"] == [{"id": "sub-A-r04", "gold": 0.001}]
    assert support["epochs"]["values"] == ["4", "8"] and support["epochs"]["counter"] == 1
    assert support["batch_size"]["counter"] == 1 and "sub-A-r04=128" in support["batch_size"]["detail"]
    assert [item["topic"] for item in result["counter_evidence"]] == ["learning_rate", "epochs", "batch_size"]
    assert all(item["source"].startswith("benchmarks/submission/bench.jsonl#gold.trial") for item in result["counter_evidence"])
    # 推荐取值与 dev 的 gold 全部对上：没有反例，只留支持度
    exact = pg.check_candidate(BASE, BASE + "\nA 线：学习率优先排 0.002 或 0.001" + scope + "续训 4–16 轮" + scope,
                               manifest, root=tmp_path)
    assert [item["counter"] for item in exact["gold_support"]] == [0, 0] and exact["counter_evidence"] == []
