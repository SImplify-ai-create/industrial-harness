from __future__ import annotations

import json

from harness.config import load_config
from harness.knowledge import ask, extract, ingest
from harness.knowledge.ledger import KnowledgeLedger


def _kb(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    root = tmp_path / "knowledge_base"
    (root / "corpus").mkdir(parents=True)
    text = "轴承外圈故障会导致高频能量上升。出现该漂移时应缩短巡检周期并复评阈值。" * 6
    (root / "corpus" / "bearing.txt").write_text(text, encoding="utf-8")
    (root / "manifest.json").write_text(json.dumps({"entries": [{
        "id": "bearing", "task": "B", "title": "轴承故障资料",
        "bytes": len(text.encode("utf-8")), "chars": len(text), "sha256": "abc123",
    }]}, ensure_ascii=False), encoding="utf-8")
    return cfg, root


def test_ledger_append_and_summary(tmp_path):
    ledger = KnowledgeLedger(tmp_path / "l.jsonl")
    ledger.record("crawl", source="a", bytes=10, chars=5)
    ledger.record("ask", query="q", tokens=7)
    s = ledger.summary()
    assert s["entries"] == 2
    assert s["by_action"] == {"crawl": 1, "ask": 1}
    assert s["bytes"] == 10 and s["tokens"] == 7


def test_ingest_counts_chunks(tmp_path, monkeypatch):
    cfg, _ = _kb(tmp_path, monkeypatch)
    out = ingest(cfg)
    assert out["status"] == "ok"
    assert out["docs"][0]["source"] == "bearing"
    assert out["chunks"] >= 1
    assert (tmp_path / "state" / "knowledge_ledger.jsonl").exists()


def test_offline_ask_uses_retrieval(tmp_path, monkeypatch):
    cfg, _ = _kb(tmp_path, monkeypatch)
    out = ask(cfg, "轴承外圈故障怎么办", k=2, task="B")
    assert out["mode"] == "retrieval"
    assert out["citations"] and out["citations"][0]["source"] == "bearing"
    assert "轴承" in out["answer"]


def test_extract_without_llm_is_skipped(tmp_path, monkeypatch):
    cfg, _ = _kb(tmp_path, monkeypatch)
    assert extract(cfg, llm=None)["status"] == "skipped"
