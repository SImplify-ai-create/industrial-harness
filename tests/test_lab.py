from __future__ import annotations

import pytest

from harness.lab import AgentLab, load_rows, score_checkpoint
from harness.lab.scoring import DEFAULT_PKG


def test_score_parent_checkpoint_on_fake_validation():
    rows = load_rows(DEFAULT_PKG / "public" / "validation.jsonl")[:80]
    out = score_checkpoint(DEFAULT_PKG / "checkpoint.npz", rows)
    assert out["rows"] == 80
    assert out["rmse"] > 0
    assert -1.0 <= out["corr"] <= 1.0


def test_agent_lab_rejects_rule_fallback(tmp_path):
    from harness.config import load_config

    cfg = load_config()
    with pytest.raises(RuntimeError):
        AgentLab(cfg, llm=None, workdir=tmp_path)
