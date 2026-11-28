from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.agent import CodingAgent, Workspace, parse_metric, seed_workspace
from harness.agent.coder import _unified_diff
from harness.config import load_config


def test_workspace_blocks_escape_and_shell(tmp_path):
    ws = Workspace(tmp_path)
    assert not ws.read_file("../outside.txt").ok
    assert not ws.write_file("../../evil.py", "x").ok
    assert not ws.run_cmd("curl https://example.com").ok
    assert not ws.run_cmd("pip install requests").ok
    assert not ws.run_cmd("git push origin main").ok


def test_workspace_patch_requires_unique_match(tmp_path):
    ws = Workspace(tmp_path)
    assert ws.write_file("a.py", "x = 1\nx = 1\n").ok
    assert not ws.apply_patch("a.py", "x = 1", "x = 2").ok
    assert ws.apply_patch("a.py", "x = 1\nx = 1", "x = 1\nx = 2").ok
    assert "x = 2" in ws.read_file("a.py").output


def test_workspace_run_cmd_allowlist(tmp_path):
    ws = Workspace(tmp_path)
    ok = ws.run_cmd('py -c "print(1+1)"')
    assert ok.ok and "2" in ok.output


def test_parse_metric_json_and_pytest():
    assert parse_metric('{"metric": 0.812}') == (0.812, "json:metric")
    assert parse_metric("3 passed, 1 failed in 0.2s")[0] == pytest.approx(0.75)
    assert parse_metric("nothing") == (None, "none")


def test_seed_workspace_copies_and_skips_state(tmp_path):
    src = tmp_path / "src"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (src / "state").mkdir()
    (src / "state" / "big.json").write_text("{}", encoding="utf-8")
    (src / "harness.py").write_text("print('hi')\n", encoding="utf-8")

    out = seed_workspace(src, tmp_path / "ws")
    assert out["files"] == 2
    assert (tmp_path / "ws" / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert not (tmp_path / "ws" / "state").exists()


def test_seed_workspace_rejects_overlap(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    with pytest.raises(ValueError):
        seed_workspace(src, src / "inside")


def test_unified_diff_records_new_and_changed():
    assert _unified_diff(None, "a\n", "x.py").startswith("--- a/x.py")
    changed = _unified_diff("a\n", "b\n", "x.py")
    assert "-a" in changed and "+b" in changed
    assert _unified_diff("same\n", "same\n", "x.py") == ""


def test_agent_without_llm_is_honest(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    workdir = tmp_path / "ws"
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "x.py").write_text("print('hi')\n", encoding="utf-8")
    agent = CodingAgent(cfg, workdir, llm=None, eval_cmd='py -c "print(1)"', max_steps=2)
    outcome = agent.run("改点什么").to_dict()
    assert outcome["status"] == "llm_unavailable"
    assert outcome["steps"] == 0
    assert (workdir / ".agent" / "last_result.json").exists()
    # 没有 LLM 时不得伪造改动
    assert (workdir / "x.py").read_text(encoding="utf-8") == "print('hi')\n"


def test_agent_tree_node_written(tmp_path, monkeypatch):
    monkeypatch.setenv("HARNESS_ROOT", str(tmp_path))
    cfg = load_config()
    tree_path = tmp_path / "agent_tree.json"
    agent = CodingAgent(cfg, tmp_path / "ws", llm=None, eval_cmd=None, tree_path=tree_path)
    agent.run("noop")
    tree = json.loads(Path(tree_path).read_text(encoding="utf-8"))
    assert len(tree["nodes"]) == 1
    assert tree["nodes"][0]["stage"] == "draft"
