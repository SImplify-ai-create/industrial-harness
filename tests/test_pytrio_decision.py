"""决策模型（PyTRIO-Jev 稀疏监督）的离线回归：参数规则、marker 定位、语料隔离、花钱闸门。

全部用假分词器与伪造响应，不连接远端、不花钱；parameterize 用全部真实反事实记录回归。
"""
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import prompt_registry as pr  # noqa: E402
from harness import cli  # noqa: E402
from harness.config import load_config  # noqa: E402
from harness.integrations import pytrio_decision as dm  # noqa: E402

import re  # noqa: E402


class FakeTokenizer:
    """按 词 / 空白 / 符号 切分，每个片段固定映射一个 id；'decision' 与 'A/B/C' 都是单 token。"""

    def __init__(self):
        self.vocab = {}

    def _id(self, piece):
        return self.vocab.setdefault(piece, 1000 + len(self.vocab))

    def encode(self, text, add_special_tokens=False):
        return [self._id(piece) for piece in re.findall(r"\w+|\s+|[^\w\s]", text)]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        text = "".join("<%s>%s" % (message["role"], message["content"]) for message in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def observation(hidden=32, boost=6, crashed=("Acetaldehyde",)):
    return {"state": {"hidden": hidden, "crash_boost": boost, "cycles_done": 0},
            "crashed": list(crashed), "base_class_weights": {name: 0.5 for name in dm.CLASSES}}


def encoder():
    return dm.DecisionEncoder(FakeTokenizer(), "系统提示", pr)


# ----------------------------------------------------------------- 参数规则

def test_parameterize_reproduces_every_counterfactual_decision():
    path = ROOT / "benchmarks" / "decision" / "counterfactual.jsonl"
    if not path.exists():
        pytest.skip("反事实基准不存在")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 100
    for row in rows:
        mine = dm.parameterize(row["targets"]["action"]["label"], row["state"]["observation"])
        actual = row["meta"]["decision"]
        assert mine["action"] == actual["action"] and mine.get("hidden") == actual.get("hidden"), row["id"]
        weights = mine.get("class_weights")
        if weights:   # 观测里的基线权重取整到 4 位，实际用未取整基线：只比到相对 1e-3
            assert all(abs(a - b) <= 1e-3 * max(1.0, abs(b)) for a, b in zip(weights, actual["class_weights"])), row["id"]
    assert dm.parameterize("continue", observation()) == {"action": "continue"}
    assert dm.parameterize("widen_and_reweight", observation(hidden=96))["hidden"] == 128   # 不超过上限
    with pytest.raises(ValueError):
        dm.parameterize("explode", observation())


# ----------------------------------------------------------------- 编码

def test_marker_is_located_and_supervision_is_exactly_one_position():
    enc = encoder()
    encoded = enc.encode(observation())
    assert encoded["ids"][encoded["marker"]] == enc.marker_id
    assert enc.symbol_ids == {"continue": enc.tokenizer.encode("A")[0],
                              "reweight": enc.tokenizer.encode("B")[0],
                              "widen_and_reweight": enc.tokenizer.encode("C")[0]}
    targets, weights = dm.sparse_targets(enc, encoded, "reweight")
    assert len(targets) == len(encoded["ids"]) - 1                   # 右移对齐：model_input 少最后一个 token
    assert weights.count(1.0) == 1 and weights.index(1.0) == encoded["marker"] - 1   # 只在 marker 前一位置监督
    assert targets[encoded["marker"] - 1] == enc.symbol_ids["reweight"]
    datum = dm.decision_datum(enc, observation(), "reweight")       # 能构造合法的 PyTRIO Datum
    assert datum.loss_fn_inputs["weights"].to_numpy().sum() == 1.0
    with pytest.raises(ValueError):
        dm.decision_datum(enc, observation(), "explode")


def test_marker_entry_is_verified_against_the_marker_own_logprob():
    enc = encoder()
    encoded = enc.encode(observation())
    marker = encoded["marker"]

    def response(at_index, marker_logprob=-0.7):
        topk = [None] * (marker + 2)
        topk[at_index] = [(enc.marker_id, marker_logprob), (enc.symbol_ids["continue"], -1.0),
                           (enc.symbol_ids["reweight"], -0.5), (enc.symbol_ids["widen_and_reweight"], -2.5)]
        return SimpleNamespace(input_tokens=len(encoded["ids"]),
                               prompt_logprobs=[None] * marker + [-0.7], topk_prompt_logprobs=topk)

    assert dm.marker_entry(response(marker - 1), encoded, enc.marker_id) == marker - 1
    assert dm.marker_entry(response(marker), encoded, enc.marker_id) == marker       # 另一种下标约定也认得
    with pytest.raises(RuntimeError):
        dm.marker_entry(response(marker + 1), encoded, enc.marker_id)               # 位置错了 → 报错
    with pytest.raises(RuntimeError):
        dm.marker_entry(response(marker - 1, marker_logprob=-4.0), encoded, enc.marker_id)   # 数值对不上 → 报错

    choice = dm.decode(response(marker - 1), encoder(), encoded)
    assert choice["action"] == "reweight" and choice["failure"] == ""
    truncated = response(marker - 1)
    truncated.topk_prompt_logprobs[marker - 1] = [(enc.marker_id, -0.7), (enc.symbol_ids["reweight"], -0.5)]
    choice = dm.decode(truncated, enc, encoded)
    assert choice["action"] is None and "continue" in choice["failure"]            # 候选缺失不猜
    drifted = response(marker - 1)
    drifted.input_tokens += 1
    with pytest.raises(RuntimeError):
        dm.decode(drifted, enc, encoded)                                           # 模板漂移 → 报错


# ----------------------------------------------------------------- 语料隔离

def test_training_set_excludes_test_slice_and_gold_free_groups(tmp_path):
    def group(name, split, gold, actions, count):
        rows = []
        for index in range(count):
            item = observation(hidden=8 * (index + 1))
            item["cycle"] = name                       # 各组观测必须互不相同
            rows.append({"id": "%s-%d" % (name, index), "split": split, "gold_action": gold,
                         "observation": item, "observation_group": name,
                         "actual_action": actions[index % len(actions)]})
        return rows

    bench = (group("g-reweight", "dev", "reweight", ["reweight", "widen_and_reweight"], 2)
             + group("g-slice", "dev", "continue", ["continue"], 2)
             + group("g-test", "test", "widen_and_reweight", ["widen_and_reweight"], 2)
             + group("g-nogold", "dev", None, ["continue", "reweight"], 2))
    bench_path, slice_path, extra_path = tmp_path / "bench.jsonl", tmp_path / "slice.json", tmp_path / "extra.jsonl"
    bench_path.write_text("".join(json.dumps(row) + "\n" for row in bench), encoding="utf-8")
    slice_path.write_text(json.dumps({"ids": ["g-slice-0", "g-slice-1"]}), encoding="utf-8")
    test_observation = next(row["observation"] for row in bench if row["observation_group"] == "g-test")
    extra_path.write_text("".join(json.dumps(row) + "\n" for row in [
        {"state": {"observation": test_observation}, "targets": {"action": {"label": "widen_and_reweight"}}},
        {"observation": observation(hidden=96, boost=3), "gold_action": "continue"},
        {"observation": None},
    ]), encoding="utf-8")

    out = dm.build_training_set(bench_path, slice_path, [extra_path])
    assert len(out["records"]) == 2                              # g-reweight 两条折成一组 + 1 条 extra
    assert [record["source"].startswith("bench:") for record in out["records"]] == [True, False]
    assert {record["gold_action"] for record in out["records"]} == {"reweight", "continue"}
    assert out["bench_groups"] == 1 and out["excluded_slice_groups"] == 1
    assert any("test" in item["reason"] for item in out["blocked"])       # 与 test 观测重复 → 拒绝
    assert any("缺观测" in item["reason"] for item in out["blocked"])

    slice_rows = dm.slice_records(bench_path, slice_path)
    assert [row["id"] for row in slice_rows] == ["g-slice-0", "g-slice-1"]


# ----------------------------------------------------------------- 花钱闸门

def test_training_needs_double_consent_then_passes_the_budget_ledger(monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    monkeypatch.setitem(sys.modules, "pytrio", None)         # 闸门放行前一旦 import pytrio 立即失败
    cfg = load_config()
    records = [{"observation": observation(), "gold_action": "continue"}] * 5

    out = dm.train_decision_model(cfg, records, tmp_path / "out")
    assert out["status"] == "dry_run" and out["plan"]["forward_backward_calls"] == 6 and out["plan"]["records"] == 5
    assert dm.train_decision_model(cfg, records, tmp_path / "out", go=True)["status"] == "refused_spend"
    broke = dataclasses.replace(cfg, budget=dataclasses.replace(cfg.budget, max_gpu_minutes=0.0))
    out = dm.train_decision_model(broke, records, tmp_path / "out", go=True, yes_spend=True, estimated_minutes=1.0)
    assert out["status"] == "refused_budget"
    assert dm.train_decision_model(cfg, [], tmp_path / "out", go=True, yes_spend=True)["status"] == "empty_corpus"


def test_cli_decision_model_is_wired_without_test_evaluation(monkeypatch, tmp_path):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    bench = tmp_path / "benchmarks" / "decision" / "bench.jsonl"
    bench.parent.mkdir(parents=True)
    bench.write_text(json.dumps({"id": "a-0", "split": "dev", "gold_action": "reweight",
                                 "observation": observation(), "observation_group": "g"}) + "\n", encoding="utf-8")
    (tmp_path / "benchmarks" / "decision" / "eval_slice.json").write_text('{"ids": []}', encoding="utf-8")
    assert cli.main(["decision-model", "--action", "stats"]) == 0
    assert cli.main(["decision-model", "--action", "train", "--go"]) == 1              # 没有 --yes-spend：拒绝
    assert cli.main(["decision-model", "--action", "evaluate"]) == 2
