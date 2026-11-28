from __future__ import annotations

import json

from harness.config import load_config
from harness.integrations import pytrio_sft


class FakeTokenizer:
    """只用于验证 mask 边界，不依赖真实 Qwen tokenizer。"""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 89 + 2 for ch in text]


def _records(record_path):
    rows = [
        {"stage": "drift", "cycle": 1, "metrics": {"severity": "warning", "score": 0.31}},
        {"stage": "diagnose", "cycle": 1, "decision": "data_drift",
         "metrics": {"cause": "data_drift", "confidence": 0.7, "evidence": ["e"], "actions": ["retrain_recent"]}},
        {"stage": "gate", "cycle": 1, "decision": "promote", "reason": "gain",
         "metrics": {"passed": True, "candidate_f1": 0.8, "champion_f1": 0.7, "gain": 0.1, "ci": [0.02, 0.2], "guard_gain": 0.0}},
        {"stage": "experiment", "cycle": 1, "decision": "skipped"},
    ]
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return record_path


def test_collect_corpus_merges_legacy_and_records(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    _records(cfg.paths.record_path)
    legacy = tmp_path / "legacy.jsonl"
    legacy.write_text(
        json.dumps({"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}) + "\n",
        encoding="utf-8",
    )
    corpus = pytrio_sft.collect_corpus(cfg, legacy_paths=[legacy])
    assert corpus["total"] == 3  # 1 legacy + diagnose + gate
    roles = [m["role"] for m in corpus["samples"][-1]["messages"]]
    assert roles == ["system", "user", "assistant"]


def test_dry_run_writes_jsonl_and_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    _records(cfg.paths.record_path)
    out = pytrio_sft.train(cfg, out_dir=tmp_path / "sft", go=False, max_samples=10)
    assert out["status"] == "dry_run"
    assert out["plan"]["samples"] == 2
    assert out["plan"]["estimated_train_tokens"] > 0
    assert (tmp_path / "sft" / "train.jsonl").exists()


def test_build_datums_masks_prompt_tokens():
    tokenizer = FakeTokenizer()
    samples = [
        {"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]}
    ]
    datums = pytrio_sft.build_datums(samples, tokenizer, max_seq_len=512)
    assert len(datums) == 1
    weights = datums[0].loss_fn_inputs["weights"].to_numpy()
    assert weights[0] == 0 and weights[-1] == 1


def test_default_legacy_paths_env_override(tmp_path, monkeypatch):
    corpus = tmp_path / "x.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HARNESS_LEGACY_SFT", str(corpus))
    found = pytrio_sft.default_legacy_paths()
    assert corpus in found
