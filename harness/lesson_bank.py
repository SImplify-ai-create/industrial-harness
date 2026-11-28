"""Kapso 经验库（lesson bank）的本地移植：带置信度与适用边界、可自改进的策略记忆。

PROVENANCE
    upstream: Leeroo-AI/kapso
      src/kapso/learning/bank.py          卡片模型 / 读取侧 / 一致性检查
      src/kapso/learning/retriever.py     索引 / 卡片渲染 / probe 队列 / pull log
      src/kapso/learning/crews/update/roles/reliability-assessor.md
                                          置信度可推导公式与生命周期规则
    local: upstream/kapso/...（同上路径）
    不改上游一行、也不 import 它：把"卡片 = body + 机器账本"的模型与
    validity/boundary/coverage 的可复算公式重写进 harness，离线可跑。

卡片文件格式（与上游 v2 一致）：
    # 标题
    ...人读的正文（THE FACT）...
    **Confidence:** <plain 一行>
    **Rule:** <一句话规则>
    ---
    ```yaml
    type: insight | procedure
    scope: domain | ["harness:xxx", ...]
    reliability: {state, validity, boundary, coverage, score, plain, rationale}
    evidence: [{verdict, source: {trajectory, dataset, campaign}, effect, note}]
    contradicts: []
    probe: ""
    provenance: {version: 1}
    log: [{version, change}]
    ```
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import yaml

CARD_TYPES = ("insight", "procedure")
RELIABILITY_STATES = ("candidate", "active", "cold", "retired", "superseded")
EVIDENCE_VERDICTS = ("confirm", "weaken", "refine", "refute", "spawn", "exercise", "reported")
SERVABLE_STATES = ("candidate", "active")
EXECUTED_VERDICTS = ("confirm", "weaken", "refute", "refine", "exercise")
OUTCOME_VERDICTS = ("confirm", "weaken", "refute")

_SCOPE_COORD = re.compile(r"^(harness):(.+)$")
_RULE = re.compile(r"\*\*Rule:\*\*\s*(.+?)(?:\n\s*\n|\n#|\Z)", re.S)
_CONFIDENCE = re.compile(r"\*\*Confidence:\*\*\s*(.+)\Z", re.S)


# --------------------------------------------------------------- 文件格式

def split_card_text(text: str) -> tuple[str, str]:
    """body 在前，`---` 之后是 ```yaml 账本（v2 格式）。"""
    lines = text.split("\n")
    for index in range(len(lines) - 1, -1, -1):
        if lines[index].strip() != "---":
            continue
        tail = lines[index + 1:]
        while tail and not tail[0].strip():
            tail.pop(0)
        while tail and not tail[-1].strip():
            tail.pop()
        if tail and tail[0].strip() == "```yaml" and tail[-1].strip() == "```":
            return "\n".join(lines[:index]).strip(), "\n".join(tail[1:-1])
    raise ValueError("卡片缺少 `---` + ```yaml 账本块（v2 格式）")


def render_card_text(body: str, ledger: dict[str, Any]) -> str:
    ledger_yaml = yaml.dump(ledger, sort_keys=False, allow_unicode=True, width=96, default_flow_style=None)
    return f"{body.strip()}\n\n---\n\n```yaml\n{ledger_yaml}```\n"


# ----------------------------------------------------------- 置信度可复算

def derive_reliability(
    evidence: list[dict[str, Any]],
    scope: Any = "domain",
    contradicts: list[str] | None = None,
) -> dict[str, Any]:
    """按可靠性评估员规则从账本直接算出四个维度 —— 同账本两次评估必须落在 0.10 内。

    validity  = confirms / (confirm+weaken+refute)，无结果证据时 0.50
    boundary  = 0.40 起；有已测边界(edge) +0.15；有未解矛盾 -0.15
    coverage  = 账本内不同数据集 / 作用域声称覆盖的数据集（domain 按已见家族 3 个记）
    score     = 0.50*validity + 0.25*boundary + 0.25*coverage
    """
    outcomes = [e for e in evidence if str(e.get("verdict")) in OUTCOME_VERDICTS]
    confirms = sum(1 for e in outcomes if e.get("verdict") == "confirm")
    refutes = sum(1 for e in outcomes if e.get("verdict") == "refute")
    weakens = sum(1 for e in outcomes if e.get("verdict") == "weaken")
    validity = confirms / len(outcomes) if outcomes else 0.50

    datasets = {
        str((e.get("source") or {}).get("dataset") or (e.get("source") or {}).get("trajectory") or "")
        for e in evidence
    }
    datasets.discard("")
    has_edge = any(e.get("verdict") == "refine" for e in evidence) or any(
        "edge" in str(e.get("note", "")).lower() for e in evidence
    )
    boundary = 0.40 + (0.15 if has_edge else 0.0) - (0.15 if contradicts else 0.0)
    boundary = max(0.0, min(1.0, boundary))

    claims = 3 if scope == "domain" else max(1, len(scope) if isinstance(scope, list) else 1)
    coverage = max(0.0, min(1.0, len(datasets) / claims)) if datasets else 0.0

    score = round(0.5 * validity + 0.25 * boundary + 0.25 * coverage, 2)
    return {
        "validity": round(validity, 2),
        "boundary": round(boundary, 2),
        "coverage": round(coverage, 2),
        "score": score,
        "_counts": {"confirm": confirms, "weaken": weakens, "refute": refutes, "datasets": len(datasets)},
    }


def confidence_band(state: str | None, evidence: list[dict[str, Any]], score: float) -> str:
    campaigns = {
        str((e.get("source") or {}).get("campaign") or (e.get("source") or {}).get("trajectory") or "")
        for e in evidence
        if e.get("verdict") == "confirm"
    }
    campaigns.discard("")
    has_unresolved_refute = any(e.get("verdict") == "refute" for e in evidence)
    if state == "active" and len(campaigns) >= 2 and score >= 0.75:
        return "established"
    if score < 0.55 or has_unresolved_refute:
        return "tentative"
    return "promising"


def next_state(state: str | None, evidence: list[dict[str, Any]], validity: float) -> str:
    """生命周期：candidate → active 只认账本事实（≥2 campaign、≥2 条已执行证据、无 refute、validity≥0.60）。"""
    state = state or "candidate"
    if state in ("cold", "retired", "superseded"):
        return state
    campaigns = {
        str((e.get("source") or {}).get("campaign") or (e.get("source") or {}).get("trajectory") or "")
        for e in evidence
        if str(e.get("verdict")) in EXECUTED_VERDICTS
    }
    campaigns.discard("")
    executed = sum(1 for e in evidence if str(e.get("verdict")) in EXECUTED_VERDICTS)
    has_refute = any(e.get("verdict") == "refute" for e in evidence)
    if executed >= 2 and len(campaigns) >= 2 and not has_refute and validity >= 0.60:
        return "active"
    return "candidate"


def _plain_line(band: str, evidence: list[dict[str, Any]], scope: Any) -> str:
    counts = derive_reliability(evidence, scope, None)["_counts"]
    where = "domain 通用" if scope == "domain" else "限本 harness 坐标"
    return (
        f"{band} — 支持 {counts['confirm']} 确认 / {counts['weaken']} 削弱 / "
        f"{counts['refute']} 反证，覆盖 {counts['datasets']} 个数据集（{where}）；"
        f"未测边界不当作已验证。"
    )


# ----------------------------------------------------------------- 卡片

@dataclass
class Card:
    name: str
    kind_dir: str
    ledger: dict[str, Any]
    body: str

    # ---- 解析 / 落盘 ----

    @classmethod
    def parse(cls, path: Path, root: Path) -> "Card":
        body, ledger_text = split_card_text(path.read_text(encoding="utf-8"))
        ledger = yaml.safe_load(ledger_text) or {}
        if not isinstance(ledger, dict):
            raise ValueError(f"{path} 账本不是 mapping")
        rel = path.relative_to(root)
        kind_dir = rel.parts[0]
        name = rel.parts[1] if kind_dir == "procedures" else path.stem
        return cls(name=name, kind_dir=kind_dir, ledger=ledger, body=body)

    def path(self, root: Path) -> Path:
        return root / self.kind_dir / (f"{self.name}/card.md" if self.kind_dir == "procedures" else f"{self.name}.md")

    def save(self, root: Path) -> Path:
        p = self.path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(render_card_text(self.body, self.ledger), encoding="utf-8")
        return p

    # ---- 访问器 ----

    @property
    def type(self) -> str | None:
        return self.ledger.get("type")

    @property
    def scope(self) -> Any:
        return self.ledger.get("scope")

    @property
    def reliability(self) -> dict[str, Any]:
        block = self.ledger.get("reliability")
        return block if isinstance(block, dict) else {}

    @property
    def state(self) -> str | None:
        return self.reliability.get("state")

    @property
    def score(self) -> float:
        value = self.reliability.get("score")
        return float(value) if isinstance(value, (int, float)) else 0.0

    @property
    def evidence(self) -> list[dict[str, Any]]:
        rows = self.ledger.get("evidence")
        return rows if isinstance(rows, list) else []

    @property
    def title(self) -> str:
        first = self.body.split("\n", 1)[0]
        return first[2:].strip() if first.startswith("# ") else self.name.replace("-", " ")

    @property
    def hero(self) -> str:
        m = _RULE.search(self.body)
        if m:
            return " ".join(m.group(1).split())
        for line in self.body.split("\n"):
            s = line.strip()
            if s and not s.startswith("#") and not s.startswith("**"):
                return s
        return ""

    def eligible_for(self, task_coords: dict[str, str]) -> bool:
        scope = self.scope
        if scope == "domain":
            return True
        if not isinstance(scope, list):
            return False
        for coord in scope:
            m = _SCOPE_COORD.match(str(coord))
            if m and task_coords.get(m.group(1)) == m.group(2):
                return True
        return False

    def conformance_findings(self) -> list[str]:
        f = self.ledger
        out: list[str] = []
        if f.get("type") not in CARD_TYPES:
            out.append(f"{self.name}: type 非法")
        if not self.hero:
            out.append(f"{self.name}: hero 为空（正文没有可用句子）")
        for entry in self.evidence:
            if entry.get("verdict") not in EVIDENCE_VERDICTS:
                out.append(f"{self.name}: verdict 非法 {entry.get('verdict')!r}")
        if self.state not in RELIABILITY_STATES:
            out.append(f"{self.name}: reliability state 非法")
        if not str(self.reliability.get("rationale", "")).strip():
            out.append(f"{self.name}: 缺少 rationale（不允许裸分数）")
        version = (f.get("provenance") or {}).get("version")
        log = f.get("log") or []
        if version is not None and len(log) != int(version):
            out.append(f"{self.name}: provenance.version={version} 与 log 条数 {len(log)} 不等")
        return out


# ----------------------------------------------------------------- 经验库

class Bank:
    """只读视图 + 受控写入：insights/*.md、procedures/*/card.md、retired/。"""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.cards: dict[str, Card] = {}
        self.retired: dict[str, Card] = {}
        self._load()

    def _load(self) -> None:
        self.cards.clear()
        self.retired.clear()
        if not self.root.is_dir():
            return
        for p in sorted(self.root.glob("insights/*.md")):
            if p.name != "index.md":
                c = Card.parse(p, self.root)
                self.cards[c.name] = c
        for p in sorted(self.root.glob("procedures/*/card.md")):
            c = Card.parse(p, self.root)
            self.cards[c.name] = c
        for p in sorted(self.root.glob("retired/insights/*.md")):
            if p.name != "index.md":
                c = Card.parse(p, self.root / "retired")
                self.retired[c.name] = c

    # ---- 读 ----

    def servable(self) -> list[Card]:
        return [c for c in self.cards.values() if c.state in SERVABLE_STATES]

    def eligible(self, task_coords: dict[str, str]) -> list[Card]:
        return [c for c in self.servable() if c.eligible_for(task_coords)]

    def render_index(self, task_coords: dict[str, str], top_k: int | None = None) -> dict[str, Any]:
        cards = sorted(self.eligible(task_coords), key=lambda c: (-c.score, c.name))
        if top_k:
            cards = cards[:top_k]
        lines: list[str] = []
        for kind, heading in (("insight", "## Insights"), ("procedure", "## Procedures")):
            group = [c for c in cards if c.type == kind]
            if not group:
                continue
            lines.append(heading)
            for c in group:
                lines.append(f"[card:{c.name}] score {c.reliability.get('score')} state={c.state}")
                lines.append(f"  — {c.hero}")
                cond = c.ledger.get("scope_conditions")
                if cond:
                    lines.append("  applies-when: " + " ".join(str(cond).split()))
        if not cards:
            lines.append("经验库初始为空：本任务尚无可用教训（从零开始学习）。")
        return {"text": "\n".join(lines), "cards": cards}

    def render_card(self, card: Card, with_evidence: bool = False) -> str:
        lines = [f"[card:{card.name}]", card.body]
        if with_evidence:
            rel = card.reliability
            lines.append(
                "### Reliability\n"
                f"- state={card.state} version={(card.ledger.get('provenance') or {}).get('version')} "
                f"validity={rel.get('validity')} boundary={rel.get('boundary')} coverage={rel.get('coverage')} score={rel.get('score')}\n"
                f"- plain: {rel.get('plain')}\n- rationale: {rel.get('rationale')}"
            )
            entries = card.evidence
            lines.append(f"### Evidence ({len(entries)} entries)")
            for e in entries:
                src = e.get("source") or {}
                lines.append(
                    f"- verdict={e.get('verdict')} campaign={src.get('campaign')} dataset={src.get('dataset')} "
                    f"effect={e.get('effect')}"
                )
        return "\n\n".join(lines)

    def compile_probe_queue(self) -> str:
        """按信息价值排序的开放探针队列（uncertainty × exposure）。"""
        probes = [c for c in self.servable() if str(c.ledger.get("probe") or "").strip()]
        contested = {c.name for c in probes if c.ledger.get("contradicts")}

        def uncertainty(c: Card) -> float:
            v = c.reliability.get("validity")
            return 1.0 - float(v) if isinstance(v, (int, float)) else 1.0

        def exposure(c: Card) -> int:
            return sum(1 for e in c.evidence if str(e.get("usage") or "").strip())

        tier1 = sorted((c for c in probes if exposure(c) > 0), key=lambda c: (-(uncertainty(c) * exposure(c)), c.name))
        seen = {c.name for c in tier1}
        tier2 = sorted((c for c in probes if c.name in contested and c.name not in seen), key=lambda c: c.name)
        seen |= {c.name for c in tier2}
        tier3 = sorted((c for c in probes if c.state == "candidate" and c.name not in seen), key=lambda c: c.name)
        seen |= {c.name for c in tier3}
        tail = sorted((c for c in probes if c.name not in seen), key=lambda c: c.name)

        rows = [(c, f"served-unverified voi={uncertainty(c) * exposure(c):.2f}") for c in tier1]
        rows += [(c, "boundary: contradicts unresolved") for c in tier2]
        rows += [(c, "blocked: candidate 无结果证据") for c in tier3]
        rows += [(c, "queued") for c in tail]
        out = ["# Probe queue — 价值信息排序（派生，frame 编译）", ""]
        for i, (c, tier) in enumerate(rows, start=1):
            out.append(f"{i}. [card:{c.name}] ({tier}) — {' '.join(str(c.ledger['probe']).split())}")
        if not rows:
            out.append("(no open probes)")
        return "\n".join(out) + "\n"

    def pull_log_path(self) -> Path:
        return self.root / "index" / "pull-log.jsonl"

    def append_pull_event(self, event: dict[str, Any]) -> None:
        p = self.pull_log_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **event}, ensure_ascii=False) + "\n")

    def exposure_ladder(self) -> dict[str, str]:
        levels = ("indexed", "read", "evidence-read")
        ladder: dict[str, str] = {}
        p = self.pull_log_path()
        if not p.exists():
            return ladder
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            for row in event.get("listed") or []:
                ladder.setdefault(row["card"], "indexed")
            for row in event.get("served") or []:
                card, level = row["card"], row.get("exposure", "read")
                if card not in ladder or levels.index(level) > levels.index(ladder[card]):
                    ladder[card] = level
        return ladder

    # ---- 写（受控：只追加证据 / 重算置信度 / 生命周期） ----

    def add_card(
        self,
        name: str,
        body: str,
        card_type: str = "insight",
        scope: Any = "domain",
        scope_conditions: str = "",
        probe: str = "",
        contradicts: list[str] | None = None,
    ) -> Card:
        if card_type not in CARD_TYPES:
            raise ValueError(f"非法卡片类型 {card_type}")
        ledger = {
            "type": card_type,
            "scope": scope,
            "scope_conditions": scope_conditions,
            "reliability": {
                "state": "candidate",
                "validity": 0.5,
                "boundary": 0.4,
                "coverage": 0.0,
                "score": 0.35,
                "plain": "",
                "rationale": "新建卡片：仅有假设，尚无执行证据。",
            },
            "evidence": [],
            "contradicts": list(contradicts or []),
            "probe": probe,
            "provenance": {"version": 0, "created": datetime.now(timezone.utc).isoformat(timespec="seconds")},
            "log": [],
        }
        card = Card(name=name, kind_dir="insights" if card_type == "insight" else "procedures", ledger=ledger, body=body)
        card.save(self.root)
        self.cards[name] = card
        self._write_indexes()
        return card

    def append_evidence(
        self,
        name: str,
        verdict: str,
        campaign: str = "",
        dataset: str = "",
        effect: str = "",
        note: str = "",
        usage: str = "",
    ) -> Card:
        if verdict not in EVIDENCE_VERDICTS:
            raise ValueError(f"非法 verdict {verdict}")
        card = self.cards.get(name)
        if card is None:
            raise KeyError(f"卡片不存在: {name}")
        card.ledger.setdefault("evidence", []).append(
            {
                "verdict": verdict,
                "source": {"campaign": campaign, "dataset": dataset, "trajectory": campaign},
                "effect": effect,
                "note": note,
                "usage": usage,
            }
        )
        self._reassess(card, reason=f"evidence: {verdict} @ {campaign or dataset or '-'}")
        card.save(self.root)
        self._write_indexes()
        return card

    def retire(self, name: str, reason: str) -> Card:
        card = self.cards.pop(name, None)
        if card is None:
            raise KeyError(name)
        card.ledger["reliability"]["state"] = "retired"
        self._bump(card, f"retired: {reason}")
        card.save(self.root / "retired")
        card.path(self.root).unlink(missing_ok=True)
        self.retired[name] = card
        self._write_indexes()
        return card

    def _bump(self, card: Card, change: str) -> None:
        prov = card.ledger.setdefault("provenance", {})
        prov["version"] = int(prov.get("version") or 0) + 1
        card.ledger.setdefault("log", []).append(
            {"version": prov["version"], "change": change, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        )

    def _reassess(self, card: Card, reason: str) -> None:
        evidence = card.evidence
        contradicts = card.ledger.get("contradicts") or []
        rel = derive_reliability(evidence, card.scope, contradicts)
        counts = rel.pop("_counts")
        state = next_state(card.state, evidence, rel["validity"])
        band = confidence_band(state, evidence, rel["score"])
        plain = _plain_line(band, evidence, card.scope)
        rationale = (
            f"validity={rel['validity']}（确认 {counts['confirm']} / 削弱 {counts['weaken']} / 反证 {counts['refute']}）；"
            f"boundary={rel['boundary']}（基础 0.40{'，+0.15 已测边界' if rel['boundary'] > 0.4 else ''}"
            f"{'，-0.15 存在未解矛盾' if contradicts else ''}）；"
            f"coverage={rel['coverage']}（{counts['datasets']} 个数据集）；score=0.5v+0.25b+0.25c。"
            f"最可能改变分数的是：{'一次直接反证' if not counts['refute'] else '一次修复后复现的确认'}。"
        )
        card.ledger["reliability"] = {**rel, "state": state, "plain": plain, "rationale": rationale}
        # 正文 Confidence 行与账本 plain 保持一字不差（上游 frame 会拒绝发散）
        card.body = _CONFIDENCE.sub(f"**Confidence:** {plain}", card.body) if _CONFIDENCE.search(card.body) else card.body.rstrip() + f"\n\n**Confidence:** {plain}"
        self._bump(card, f"reassessed: {reason}")

    def _write_indexes(self) -> None:
        for section, cards in (("insights", [c for c in self.cards.values() if c.kind_dir == "insights"]),
                               ("procedures", [c for c in self.cards.values() if c.kind_dir == "procedures"])):
            d = self.root / section
            d.mkdir(parents=True, exist_ok=True)
            lines = [f"# {section}", ""]
            for c in sorted(cards, key=lambda x: (-x.score, x.name)):
                lines.append(f"- [card:{c.name}] score {c.reliability.get('score')} — {c.hero}")
            (d / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def conformance_findings(self) -> list[str]:
        out: list[str] = []
        for card in self.cards.values():
            out += card.conformance_findings()
        for section in ("insights", "procedures"):
            if not (self.root / section).is_dir():
                continue
            idx = self.root / section / "index.md"
            if not idx.is_file():
                out.append(f"{section}/index.md 缺失")
            else:
                text = idx.read_text(encoding="utf-8")
                for card in self.cards.values():
                    if card.kind_dir == section and card.name not in text:
                        out.append(f"{section}/index.md 未列出 {card.name}")
        return out


# ------------------------------------------------------- Harness 适配层

class LessonBank:
    """闭环用的薄封装：按 harness 坐标取教训、把门禁结果沉淀成证据。"""

    def __init__(self, root: str | Path, harness_coord: str = "industrial"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "index").mkdir(exist_ok=True)
        self.coord = {"harness": harness_coord}
        self.bank = Bank(self.root)
        self._bootstrap()

    def _bootstrap(self) -> None:
        if self.bank.cards:
            return
        self.bank.add_card(
            name="drift-covariate-vs-concept",
            body=(
                "# 先分清协变量漂移和概念漂移，再决定弃旧还是重训\n\n"
                "## Is this your situation?\n输入分布变了但 P(y|x) 没变（协变量漂移），或者旧标签关系本身失效（概念漂移）。\n\n"
                "## What to do\n协变量漂移：保留旧样本、按新分布加权，窗口不必砍掉；概念漂移：旧样本按 keep_ratio 弃掉，"
                "本次周期内用最近窗口重训。判据用 MMD（结构路）+ KS（单特征路）双路联合，避免单路误报。\n\n"
                "**Rule:** 协变量漂移保留旧数据，概念漂移弃旧数据；判据必须双路联合。"
            ),
            scope="domain",
            scope_conditions="出现分布漂移报警时",
            probe="在标注稀缺的流上，MMD z 与 KS 命中数谁是更早的预警信号？",
        )
        self.bank.add_card(
            name="small-n-no-policy-layer",
            body=(
                "# 决策点不足 650 时不要动策略层\n\n"
                "## Is this your situation?\n当前流样本很少，验证集里正例只有个位数。\n\n"
                "## What to do\n只跑模型层（重训/换特征），不要改策略层参数。样本不足时策略改动会被噪声放大，"
                "实测在 FDI 小批数据上强行上策略层会让指标反而下降约 30%。\n\n"
                "**Rule:** 决策点 <650 只跑模型层，策略层仅做方向性结论。"
            ),
            scope="domain",
            scope_conditions="data_health 判为 unpowered 时",
        )

    # ---- 读 ----

    def ground(self, cause: str = "", top_k: int = 2) -> dict[str, Any]:
        """把索引（不是全文）注入候选生成：廉价、可追溯、可解释。"""
        idx = self.bank.render_index(self.coord, top_k=top_k)
        listed = [
            {"card": c.name, "score": c.reliability.get("score"), "state": c.state}
            for c in idx["cards"]
        ]
        if listed:
            self.bank.append_pull_event({"event": "index", "listed": listed, "cause": cause})
        return {"text": idx["text"], "cards": [c.name for c in idx["cards"]]}

    def read(self, names: Iterable[str], with_evidence: bool = False) -> str:
        parts, served = [], []
        for name in names:
            card = self.bank.cards.get(name)
            if card is None or card.state not in SERVABLE_STATES:
                continue
            parts.append(self.bank.render_card(card, with_evidence))
            served.append({"card": name, "exposure": "evidence-read" if with_evidence else "read"})
        if served:
            self.bank.append_pull_event({"event": "read", "served": served})
        return "\n\n".join(parts)

    # ---- 写 ----

    def record_gate_outcome(self, card: str, accepted: bool, gain: float, campaign: str, dataset: str) -> Card | None:
        if card not in self.bank.cards:
            return None
        verdict = "confirm" if accepted else "weaken"
        return self.bank.append_evidence(
            card,
            verdict,
            campaign=campaign,
            dataset=dataset,
            effect=f"gate {'pass' if accepted else 'reject'} gain={gain:+.4f}",
            note="serving outcome：策略改动经门禁结算后的真实结果。",
            usage=f"served in {campaign}",
        )

    def summary(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "cards": len(self.bank.cards),
            "servable": len(self.bank.servable()),
            "states": {c.name: c.state for c in self.bank.cards.values()},
            "exposure": self.bank.exposure_ladder(),
            "conformance": self.bank.conformance_findings(),
        }
