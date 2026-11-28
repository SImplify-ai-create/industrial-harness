"""AIDE 解决方案树的本地移植（诊断归因层）。

PROVENANCE
    upstream: WecoAI/aideml  aide/journal.py（Node / Journal / search_policy）
    local   : upstream/aideml/aide/journal.py, upstream/aideml/aide/agent.py
    本文件不是 import 上游包（比赛镜像只读且不外网），而是把核心数据结构
    与选择策略重写进 harness 内：一个候选实验 = 树上一个节点，节点带
    指标 / 报错 / 归因结论，父节点决定它是 draft / debug / improve。

用法：
    tree = SolutionTree()
    n = tree.new_node(label=json_spec, plan=hypothesis, parent=tree.best())
    n.metric, n.analysis, n.exc_type = f1, "...", None
    target = tree.search_target(debug_prob=0.3, max_debug_depth=3, num_drafts=2, rng=rng)
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(eq=False)
class Node:
    """一次方案尝试。`label` 等价 AIDE 的 code（这里存候选 spec / 策略 JSON）。"""

    label: str
    plan: str = ""
    step: int | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    ctime: float = field(default_factory=time.time)
    parent: "Node | None" = field(default=None, repr=False)
    children: set["Node"] = field(default_factory=set, repr=False)

    # ---- 执行结果 ----
    term_out: str = ""
    exec_time: float | None = None
    exc_type: str | None = None

    # ---- 评估 ----
    analysis: str = ""          # 归因结论（AIDE 的 review summary）
    metric: float | None = None  # 验证指标（AIDE 的 validation metric）
    maximize: bool = True

    def __post_init__(self) -> None:
        if self.parent is not None:
            self.parent.children.add(self)

    def __hash__(self) -> int:
        return hash(self.id)

    @property
    def is_buggy(self) -> bool:
        """AIDE 口径：跑挂或没有有效指标都算 buggy。"""
        return self.exc_type is not None or self.metric is None

    @property
    def is_leaf(self) -> bool:
        return not self.children

    @property
    def stage_name(self) -> str:
        if self.parent is None:
            return "draft"
        return "debug" if self.parent.is_buggy else "improve"

    @property
    def debug_depth(self) -> int:
        if self.stage_name != "debug" or self.parent is None:
            return 0
        return self.parent.debug_depth + 1

    def rank(self, maximize: bool) -> tuple[bool, float]:
        if self.metric is None:
            return False, 0.0
        value = float(self.metric)
        return True, value if maximize else -value

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "step": self.step,
            "parent_id": self.parent.id if self.parent else None,
            "label": self.label,
            "plan": self.plan,
            "analysis": self.analysis,
            "metric": self.metric,
            "maximize": self.maximize,
            "exc_type": self.exc_type,
            "term_out": self.term_out[-4000:],
            "exec_time": self.exec_time,
            "stage": self.stage_name,
            "ctime": self.ctime,
        }


class SolutionTree:
    """AIDE Journal 的等价物：整棵实验树 + 选择策略（draft/debug/improve）。"""

    def __init__(self) -> None:
        self.nodes: list[Node] = []
        self.by_id: dict[str, Node] = {}
        self.maximize: bool | None = None

    def __len__(self) -> int:
        return len(self.nodes)

    def append(self, node: Node) -> Node:
        node.step = len(self.nodes)
        self.nodes.append(node)
        self.by_id[node.id] = node
        if node.metric is not None and self.maximize is None:
            self.maximize = bool(node.maximize)
        return node

    def new_node(self, label: str, plan: str = "", parent: Node | None = None, **kw: Any) -> Node:
        return self.append(Node(label=label, plan=plan, parent=parent, **kw))

    @property
    def draft_nodes(self) -> list[Node]:
        return [n for n in self.nodes if n.parent is None]

    @property
    def buggy_nodes(self) -> list[Node]:
        return [n for n in self.nodes if n.is_buggy]

    @property
    def good_nodes(self) -> list[Node]:
        return [n for n in self.nodes if not n.is_buggy]

    def _maximize(self) -> bool:
        return True if self.maximize is None else self.maximize

    def best(self) -> Node | None:
        nodes = self.good_nodes
        if not nodes:
            return None
        return max(nodes, key=lambda n: n.rank(self._maximize()))

    def search_target(
        self,
        debug_prob: float = 0.3,
        max_debug_depth: int = 3,
        num_drafts: int = 2,
        rng: Any | None = None,
    ) -> Node | None:
        """AIDE Agent.search_policy 的移植：None 表示"再开一个新草稿"。"""
        rand = (rng.random() if rng is not None else __import__("random").random())

        if len(self.draft_nodes) < num_drafts:
            return None

        if rand < debug_prob:
            debuggable = [n for n in self.buggy_nodes if n.is_leaf and n.debug_depth < max_debug_depth]
            if debuggable:
                if rng is not None:
                    return debuggable[int(rng.integers(0, len(debuggable)))]
                return __import__("random").choice(debuggable)

        return self.best()

    def summary_text(self, top_k: int = 5) -> str:
        """喂给 LLM 的树摘要：好节点在前，buggy 节点只留报错类型。"""
        good = sorted(self.good_nodes, key=lambda n: n.rank(self._maximize()), reverse=True)[:top_k]
        lines = []
        for n in good:
            lines.append(f"[node {n.id} step={n.step} {n.stage_name}] plan={n.plan} metric={n.metric}")
            if n.analysis:
                lines.append(f"  analysis: {n.analysis}")
        for n in self.buggy_nodes[-3:]:
            lines.append(f"[buggy {n.id} step={n.step}] exc={n.exc_type} plan={n.plan}")
        return "\n".join(lines)

    # ---------- 持久化 ----------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {"maximize": self.maximize, "nodes": [n.to_dict() for n in self.nodes]},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "SolutionTree":
        tree = cls()
        p = Path(path)
        if not p.exists():
            return tree
        raw = json.loads(p.read_text(encoding="utf-8"))
        tree.maximize = raw.get("maximize")
        for row in raw.get("nodes", []):
            parent = tree.by_id.get(row.get("parent_id") or "")
            node = Node(
                label=row.get("label", ""),
                plan=row.get("plan", ""),
                step=row.get("step"),
                id=row.get("id", uuid.uuid4().hex[:12]),
                ctime=row.get("ctime", time.time()),
                parent=parent,
                term_out=row.get("term_out", ""),
                exec_time=row.get("exec_time"),
                exc_type=row.get("exc_type"),
                analysis=row.get("analysis", ""),
                metric=row.get("metric"),
                maximize=bool(row.get("maximize", True)),
            )
            tree.nodes.append(node)
            tree.by_id[node.id] = node
        return tree
