from __future__ import annotations

import json

import numpy as np

from harness.config import load_config
from harness.data import make_synthetic_dataset
from harness.loop import Harness
from harness.policy import PolicyEngine
from harness.registry import ModelRegistry


def _prep(tmp_path, monkeypatch, n=1200, shards=4):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    make_synthetic_dataset(cfg.paths.data_dir, n=n, shards=shards, seed=3)
    cfg.loop.cycles = 2
    cfg.loop.candidates_per_cycle = 2
    cfg.loop.max_train_seconds = 120
    cfg.loop.force_retrain_every = 1
    cfg.llm.mode = "mock"
    cfg.budget.max_gpu_minutes = 60
    cfg.budget.max_annotations = 5000
    return cfg


def test_closed_loop_runs_end_to_end(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch)
    harness = Harness(cfg)
    summaries = harness.run(2)

    assert len(summaries) == 2
    assert harness.registry.champion() is not None
    assert harness.ledger.spent.gpu_minutes > 0

    rows = [json.loads(line) for line in cfg.paths.record_path.read_text(encoding="utf-8").splitlines() if line]
    stages = {r["stage"] for r in rows}
    assert {"bootstrap", "drift", "diagnose", "experiment", "gate"} <= stages
    assert (cfg.paths.state_dir / "cycles" / "cycle_001.json").exists()
    assert harness.policy.state["current"] is not None


def _artifact(tmp_path, name):
    """造一个最小可用 artifact 目录：registry 的回滚硬门禁要求 model.joblib 存在。"""
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.joblib").write_bytes(b"stub")
    return d


def test_registry_rollback_swaps_alias(tmp_path):
    reg = ModelRegistry(tmp_path / "registry")
    v1 = reg.register(_artifact(tmp_path, "m1"), {"f1": 0.7}, {"a": 1}, cycle=1)
    reg.promote(v1, cycle=1, reason="first")
    v2 = reg.register(_artifact(tmp_path, "m2"), {"f1": 0.8}, {"a": 2}, cycle=2)
    reg.promote(v2, cycle=2, reason="better")
    assert reg.champion() == v2
    assert reg.rollback(cycle=3, reason="degrade") == v1
    assert reg.champion() == v1


def test_auto_rollback_respects_patience_and_cooldown(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch)
    harness = Harness(cfg)
    v1 = harness.registry.register(
        _artifact(tmp_path, "m1"), {"f1": 0.6}, {"threshold": 0.5}, cycle=1, extra={"deploy_f1": 0.6}
    )
    harness.registry.promote(v1, cycle=1, reason="ok")
    v2 = harness.registry.register(
        _artifact(tmp_path, "m2"), {"f1": 0.8}, {"threshold": 0.5}, cycle=2, extra={"deploy_f1": 0.8}
    )
    harness.registry.promote(v2, cycle=2, reason="better")

    assert harness._check_rollback({"drop": 0.2}, cycle=3) is None  # 一次退化不动作
    assert harness._check_rollback({"drop": 0.2}, cycle=4) == v1    # 连续两次触发回滚
    assert harness.registry.champion() == v1
    assert harness._check_rollback({"drop": 0.2}, cycle=5) is None  # 冷却期内不再弹跳


def test_policy_only_mutates_whitelisted_fields(tmp_path, monkeypatch):
    cfg = _prep(tmp_path, monkeypatch)
    engine = PolicyEngine(cfg, cfg.paths.policy_path)
    rng = np.random.default_rng(11)
    for _ in range(20):
        policy, key, old, new = engine.mutate(rng)
        assert key in cfg.policy_mutable
        if key in ("explore_ratio", "feature_frac", "recency_weight", "drift_sensitivity", "train_window"):
            assert 0.0 <= float(new) <= 4.0
    engine.mutable = set()
    policy, key, old, new = engine.mutate(rng)
    assert key == "" and old is None and new is None
