"""AIDE 内核的编码 agent：LLM 写代码 → 工具执行 → 评估 → 方案树归档。

PROVENANCE
    upstream: WecoAI/aideml  aide/agent.py（draft/debug/improve 主循环 + max_debug_depth）
    local   : upstream/aideml/aide/agent.py, harness/solution_tree.py, harness/lesson_bank.py

与上游的差异：
    - 执行面收敛到 Workspace 白名单工具（见 tools.py），不做整机 bash；
    - 每次 run 产出方案树上一个节点，指标来自用户给定的 eval_cmd；
    - LLM 不可用时只做一次只读巡检 + 评估，绝不伪造"已改代码"。
"""

from __future__ import annotations

import difflib
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config
from ..lesson_bank import LessonBank
from ..llm import LLMClient
from ..solution_tree import Node, SolutionTree
from .tools import TOOL_PROMPT, ToolResult, Workspace

SYSTEM = (
    "你是工业模型自进化 Harness 里的编码 agent。你在一个受限工作区里工作："
    "只能使用给定工具读写文件、运行测试。先读再改，一次只改一处，改完必须跑评估命令。"
    "不要猜测文件内容，不要访问网络，不要安装依赖。"
    '只输出一个 JSON 对象：{"thought": "...", "action": "工具名", "args": {...}}。'
)

ACTIONS = {"list_dir", "read_file", "write_file", "apply_patch", "run_cmd", "finish"}
TREE_VERSION = 1


@dataclass
class AgentOutcome:
    status: str
    workdir: str
    steps: int
    task: str = ""
    node: dict[str, Any] | None = None
    eval: dict[str, Any] = field(default_factory=dict)
    transcript: list[dict[str, Any]] = field(default_factory=list)
    llm: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "workdir": self.workdir,
            "steps": self.steps,
            "task": self.task,
            "node": self.node,
            "eval": self.eval,
            "llm": self.llm,
            "transcript": self.transcript,
        }


class CodingAgent:
    """单次 run = 方案树上的一个节点（AIDE journal 语义）。"""

    def __init__(
        self,
        cfg: Config,
        workdir: str | Path,
        llm: LLMClient | None,
        lessons: LessonBank | None = None,
        eval_cmd: str | None = None,
        max_steps: int = 6,
        max_debug_depth: int = 2,
        maximize: bool = True,
        seed: int = 7,
        tree_path: str | Path | None = None,
        timeout_s: int = 180,
        knowledge_root: str | Path | None = None,
    ):
        self.cfg = cfg
        self.workspace = Workspace(workdir, timeout_s=timeout_s)
        self.llm = llm
        self.lessons = lessons
        self.eval_cmd = eval_cmd
        self.max_steps = max(1, int(max_steps))
        self.max_debug_depth = max(0, int(max_debug_depth))
        self.maximize = bool(maximize)
        self.rng = random.Random(seed)
        self.tree_path = Path(tree_path or (cfg.paths.state_dir / "agent_tree.json"))
        self.tree = SolutionTree.load(self.tree_path)
        self.tree.maximize = self.maximize
        self._repeat: dict[tuple[str, str], int] = {}
        self._read_paths: set[str] = set()
        self._edited = False
        self.log_dir = self.workspace.root / ".agent"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        default_kb = cfg.paths.root / "knowledge_base"
        self.knowledge_root = Path(knowledge_root) if knowledge_root else (
            default_kb if (default_kb / "manifest.json").is_file() else None
        )

    # ---------- 主循环 ----------

    def run(self, task: str) -> AgentOutcome:
        parent = self.tree.search_target(
            debug_prob=0.3,
            max_debug_depth=self.max_debug_depth,
            num_drafts=1,
            rng=np.random.default_rng(int(self.rng.random() * 2**31)),
        )
        lessons_text = ""
        if self.lessons is not None:
            try:
                lessons_text = self.lessons.ground(cause="agent", top_k=self.cfg.lessons.inject_top_k)["text"]
            except Exception:
                lessons_text = ""

        transcript: list[dict[str, Any]] = []
        status = "step_limit"
        finished_summary = ""
        for step in range(self.max_steps):
            reply = self._ask(task, transcript, lessons_text, parent)
            if reply is None:
                status = "llm_unavailable"
                break
            action = str(reply.get("action") or "").strip()
            args = reply.get("args") if isinstance(reply.get("args"), dict) else {}
            thought = str(reply.get("thought") or "")[:500]
            if action not in ACTIONS:
                transcript.append({"step": step, "action": action, "ok": False,
                                   "output": f"非法动作，只允许 {sorted(ACTIONS)}"})
                continue
            if action == "finish":
                finished_summary = str(args.get("summary") or "")
                transcript.append({"step": step, "action": "finish", "thought": thought,
                                   "summary": finished_summary})
                status = "finished"
                break

            before = (
                self.workspace.snapshot(str(args.get("path") or ""))
                if action in ("write_file", "apply_patch")
                else None
            )
            key = (action, json.dumps(args, sort_keys=True, ensure_ascii=False))
            repeats = self._repeat.get(key, 0)
            path = str(args.get("path") or "")
            if (not self._edited and step >= 1
                    and action not in ("write_file", "apply_patch", "finish")):
                result = ToolResult(
                    False,
                    "已经给过阅读机会。现在只接受 write_file / apply_patch / finish；"
                    "不要再读文件，也不要再跑命令。",
                )
            elif action == "read_file" and path in self._read_paths:
                result = ToolResult(False, "这个文件已经读过，禁止重复读取；下一步必须修改或 finish。")
            elif repeats >= 1 and action in ("read_file", "list_dir"):
                result = ToolResult(
                    False,
                    "重复动作已拦截：同一文件不要反复读。下一步必须 write_file / apply_patch 修改，或 finish。",
                )
            else:
                result = self.workspace.apply(action, args)
            self._repeat[key] = repeats + 1
            if action == "read_file":
                self._read_paths.add(path)
            if result.ok and action in ("write_file", "apply_patch"):
                self._edited = True
            record = self._record(step, action, args, thought, result)
            if action in ("write_file", "apply_patch") and result.ok:
                record["diff"] = _unified_diff(before, self.workspace.snapshot(str(args.get("path") or "")),
                                               str(args.get("path") or ""))
            transcript.append(record)

        evaluation = self._evaluate()
        node = self._commit(task, parent, finished_summary, transcript, evaluation, status)
        outcome = AgentOutcome(
            status=status,
            workdir=str(self.workspace.root),
            steps=len(transcript),
            task=task,
            node=node.to_dict(),
            eval=evaluation,
            transcript=transcript,
            llm=self.llm.stats() if self.llm is not None else {},
        )
        self._persist(outcome)
        return outcome

    # ---------- 提示词 ----------

    def _ask(self, task: str, transcript: list[dict[str, Any]], lessons_text: str,
             parent: Node | None) -> dict[str, Any] | None:
        if self.llm is None or not self.llm.available:
            return None
        parts = [f"任务：{task}", TOOL_PROMPT]
        if lessons_text:
            parts.append("经验库索引（只作参考，不改变输出格式）：\n" + lessons_text)
        kb_text = self._knowledge_brief(task)
        if kb_text:
            parts.append("离线检索到的资料摘录（只作参考）：\n" + kb_text)
        tree_text = self.tree.summary_text(top_k=3)
        parts.append("方案树（历史尝试）：\n" + (tree_text or "(空)"))
        if parent is not None:
            parts.append(f"本次从节点 {parent.id} 继续（stage={parent.stage_name}，metric={parent.metric}）")
        parts.append("工作区顶层：\n" + self.workspace.list_dir(".").output)
        if transcript:
            compact = [
                {"step": t.get("step"), "action": t.get("action"), "ok": t.get("ok"),
                 "args": {k: (v[:160] if isinstance(v, str) else v) for k, v in (t.get("args") or {}).items()},
                 "output": str(t.get("output") or "")[:200]}
                for t in transcript[-6:]
            ]
            parts.append("最近工具调用：\n" + json.dumps(compact, ensure_ascii=False))
            reads = sum(1 for t in transcript if t.get("action") == "read_file")
            edits = sum(1 for t in transcript if t.get("action") in ("write_file", "apply_patch"))
            if reads >= 2 and edits == 0:
                parts.append("你已经读过文件但还没有任何修改。下一步禁止再 read_file，必须 write_file 或 apply_patch。")
            if not self._edited:
                parts.append("当前阶段只接受 write_file / apply_patch / finish；不要再读文件或跑命令。")
        parts.append("请输出下一步动作的 JSON。")
        return self.llm.chat_json(SYSTEM, "\n\n".join(parts))

    def _knowledge_brief(self, task: str) -> str:
        if self.knowledge_root is None:
            return ""
        try:
            from knowledge_base.retriever import KnowledgeBase

            kb = KnowledgeBase.load(self.knowledge_root)
            return kb.brief(task, k=3, max_chars=900)
        except Exception:
            return ""

    # ---------- 评估与归档 ----------
    def _evaluate(self) -> dict[str, Any]:
        if not self.eval_cmd:
            return {"ok": True, "metric": None, "source": "none",
                    "output": "未提供 --eval-cmd，仅记录文件改动"}
        result = self.workspace.run_cmd(self.eval_cmd)
        metric, source = parse_metric(result.output)
        return {
            "ok": result.ok,
            "metric": metric,
            "source": source,
            "command": self.eval_cmd,
            "output": result.output[-2000:],
        }

    def _commit(self, task: str, parent: Node | None, summary: str,
                transcript: list[dict[str, Any]], evaluation: dict[str, Any],
                status: str) -> Node:
        label = json.dumps(
            {
                "task": task,
                "status": status,
                "summary": summary,
                "edits": [t for t in transcript if t.get("action") in ("write_file", "apply_patch")],
                "diffs": [t["diff"][:20000] for t in transcript if t.get("diff")],
            },
            ensure_ascii=False,
        )
        node = self.tree.new_node(label=label, plan=summary or f"agent run: {task}", parent=parent)
        node.metric = evaluation.get("metric")
        node.maximize = self.maximize
        node.term_out = str(evaluation.get("output") or "")[-4000:]
        if not evaluation.get("ok"):
            node.exc_type = "EvalFailed"
        elif node.metric is None and self.eval_cmd:
            node.exc_type = "NoMetric"
        node.analysis = (
            f"eval_source={evaluation.get('source')} metric={evaluation.get('metric')} "
            f"status={status}"
        )
        node.exec_time = time.time() - node.ctime
        self.tree.save(self.tree_path)
        return node

    def _persist(self, outcome: AgentOutcome) -> None:
        log = self.log_dir / "transcript.jsonl"
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **outcome.to_dict()}, ensure_ascii=False) + "\n")
        (self.log_dir / "last_result.json").write_text(
            json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _record(step: int, action: str, args: dict[str, Any], thought: str,
                result: ToolResult) -> dict[str, Any]:
        shown = dict(args)
        if "content" in shown:
            shown["content"] = str(shown["content"])[:200] + "..."
        return {
            "step": step,
            "action": action,
            "args": shown,
            "thought": thought,
            "ok": result.ok,
            "output": result.output[-1500:],
        }


def _unified_diff(before: str | None, after: str | None, path: str) -> str:
    """改动前后 unified diff；文件被新建/删除也如实记录。"""
    if before == after:
        return ""
    old = [] if before is None else before.splitlines(keepends=True)
    new = [] if after is None else after.splitlines(keepends=True)
    diff = difflib.unified_diff(old, new, fromfile=f"a/{path}", tofile=f"b/{path}")
    return "".join(diff)


def parse_metric(output: str) -> tuple[float | None, str]:
    """评估指标：优先取最后一行 JSON 的 metric/score/f1/rmse，其次 pytest 通过率。"""
    for line in reversed((output or "").splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("metric", "score", "f1", "rmse"):
            value = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value), f"json:{key}"
    passed = re.search(r"(\d+) passed", output or "")
    if passed:
        failed = re.search(r"(\d+) failed", output or "")
        p = int(passed.group(1))
        f = int(failed.group(1)) if failed else 0
        return p / max(1, p + f), "pytest"
    return None, "none"
