"""知识流水线：爬虫 → 账本 → 经验卡 → 离线检索问答。

联网时爬虫抓公开资料，并可让千问把长文压成经验卡；离线时 agent 只读本地
BM25 索引综合回答，不依赖任何网络。
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from knowledge_base.retriever import KnowledgeBase, split_chunks

from ..config import Config
from ..lesson_bank import LessonBank
from ..llm import LLMClient
from .ledger import KnowledgeLedger

EXTRACT_SYSTEM = (
    "你是工业设备运维知识抽取器。只依据给定资料，输出 JSON："
    "{title, situation, action, rule, scope}。"
    "situation 是适用场景，action 是可执行动作，rule 是一句话规则，scope 是适用任务/数据。"
    "资料里没有依据就填 unknown，不要编造。"
)
ASK_SYSTEM = (
    "你是工业模型自进化 Harness 的知识助手。只根据给出的资料回答，"
    "每个关键结论后标注 [编号]；资料不足就直说不知道。"
)


def kb_root(cfg: Config) -> Path:
    return cfg.paths.root / "knowledge_base"


def ledger_of(cfg: Config) -> KnowledgeLedger:
    return KnowledgeLedger(cfg.paths.state_dir / "knowledge_ledger.jsonl")


def crawl(cfg: Config, only: list[str] | None = None, delay: float = 0.5,
          timeout: float = 30.0, chain: bool = True, offline: bool = False,
          eval_size: int = 20, max_generations: int = 2) -> dict[str, Any]:
    """调用构建期爬虫抓取公开资料，把每个产物写进账本；随后触发一轮自进化（chain=True）。

    自进化自带触发指纹：语料 / 实验账本 / 基准 / active 都没变时它会直接跳过，不花 token。
    """
    root = kb_root(cfg)
    cmd = [sys.executable, str(cfg.paths.root / "tools" / "crawl_knowledge.py"),
           "--out", str(root), "--delay", str(delay), "--timeout", str(timeout)]
    for source_id in only or []:
        cmd.extend(["--only", source_id])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=str(cfg.paths.root), timeout=1800)

    ledger = ledger_of(cfg)
    manifest = _manifest(root)
    recorded = 0
    for entry in manifest.get("entries", []):
        if only and entry.get("id") not in only:
            continue
        ledger.record(
            "crawl", status="ok" if proc.returncode == 0 else "partial",
            source=entry.get("id"), title=entry.get("title"),
            urls=entry.get("urls"), bytes=entry.get("bytes"),
            chars=entry.get("chars"), sha256=entry.get("sha256"),
        )
        recorded += 1
    out = {
        "status": "ok" if proc.returncode == 0 else "partial",
        "entries": recorded,
        "stdout": (proc.stdout or "")[-2000:],
        "stderr": (proc.stderr or "")[-1000:],
        "ledger": ledger.summary(),
    }
    if chain:
        out["evolve"] = evolve(cfg, reason="crawl", offline=offline,
                               eval_size=eval_size, max_generations=max_generations)
    return out


def evolve(cfg: Config, *, reason: str = "manual", force: bool = False, offline: bool = False,
           eval_size: int = 20, max_generations: int = 2, timeout: float = 3600.0,
           channel: str = "decision") -> dict[str, Any]:
    """触发一轮自进化：规则轨 + 提示词轨 + 末端专业性质检，全部结论写账本。

    以子进程运行 tools/evolve_prompts.py（与爬虫同一隔离方式）。是否真跑由它自己的触发指纹
    决定：检索库 / 实验账本 / 基准 / active 都没变时返回 skipped，不花 token。
    channel="submission" 进化官方提交提示词（prompts/submission/A|B|C/，三线依次各跑一遍）；"all" 两个通道依次跑。
    提交通道不传 --eval-size：每条线只有 8 个 dev 状态，用 evolve_submission.py 自己的缺省切片大小，
    才能留出切片外的 dev 供 L2 挖统计。
    """
    if channel == "all":
        return {name: evolve(cfg, reason=reason, force=force, offline=offline, eval_size=eval_size,
                             max_generations=max_generations, timeout=timeout, channel=name)
                for name in ("decision", "submission")}
    cmd = [sys.executable, str(cfg.paths.root / "tools" / "evolve_prompts.py"),
           "--root", str(cfg.paths.root), "--channel", channel,
           "--max-generations", str(max_generations)]
    if channel != "submission":
        cmd += ["--eval-size", str(eval_size)]
    if force:
        cmd.append("--force")
    if offline:
        cmd.append("--offline")
    ledger = ledger_of(cfg)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=str(cfg.paths.root), timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        ledger.record("evolve_chain", reason=reason, status="error",
                      error="%s: %s" % (type(exc).__name__, exc))
        return {"status": "error", "error": "%s: %s" % (type(exc).__name__, exc)}
    summary = _last_json(proc.stdout)
    out = {"status": summary.get("status", "failed") if summary else "failed",
           "summary": summary, "returncode": proc.returncode,
           "stderr": (proc.stderr or "")[-1000:]}
    ledger.record("evolve_chain", reason=reason, force=force, offline=offline, channel=channel,
                  status=out["status"], active=(summary or {}).get("active"))
    return out


def _last_json(text: str) -> dict[str, Any] | None:
    """取子进程 stdout 最后一行 JSON（evolve_prompts 的收尾摘要）。"""
    for line in reversed((text or "").strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def ingest(cfg: Config) -> dict[str, Any]:
    """清点本地语料并入库（BM25 每次查询时现建索引，这里只做账与体检）。"""
    root = kb_root(cfg)
    manifest = _manifest(root)
    ledger = ledger_of(cfg)
    docs: list[dict[str, Any]] = []
    for entry in manifest.get("entries", []):
        path = root / "corpus" / f"{entry.get('id')}.txt"
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = split_chunks(text)
        docs.append({
            "source": entry.get("id"), "task": entry.get("task"),
            "chars": len(text), "chunks": len(chunks), "sha256": entry.get("sha256"),
        })
    total_chars = sum(d["chars"] for d in docs)
    total_chunks = sum(d["chunks"] for d in docs)
    ledger.record("ingest", status="ok", docs=len(docs), chars=total_chars, chunks=total_chunks)
    return {"status": "ok", "docs": docs, "characters": total_chars,
            "chunks": total_chunks, "ledger": ledger.summary()}


def extract(cfg: Config, llm: LLMClient, limit: int = 3) -> dict[str, Any]:
    """联网时用千问把长文压成经验卡，写入 Kapso 经验库；离线返回 skipped。"""
    if llm is None or not llm.available:
        return {"status": "skipped", "reason": "llm_unavailable"}
    root = kb_root(cfg)
    ledger = ledger_of(cfg)
    done = ledger.extracted()
    bank = LessonBank(cfg.paths.lessons_dir, cfg.lessons.harness_coord)
    made: list[str] = []
    failed: list[str] = []

    for entry in _manifest(root).get("entries", []):
        if len(made) >= limit:
            break
        source = str(entry.get("id") or "")
        path = root / "corpus" / f"{source}.txt"
        if not source or not path.is_file() or done.get(source) == str(entry.get("sha256")):
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:6000]
        before = llm.stats().get("tokens", 0)
        reply = llm.chat_json(EXTRACT_SYSTEM, f"资料标题：{entry.get('title')}\n任务：{entry.get('task')}\n\n{text}")
        spent = max(0, llm.stats().get("tokens", 0) - before)
        if not reply or not reply.get("rule"):
            failed.append(source)
            ledger.record("extract", status="failed", source=source,
                          sha256=entry.get("sha256"), tokens=spent)
            continue
        name = "kb-" + re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")[:48]
        body = (
            f"## 适用场景\n{reply.get('situation', 'unknown')}\n\n"
            f"## 可执行动作\n{reply.get('action', 'unknown')}\n\n"
            f"## 规则\n{reply.get('rule')}\n\n"
            f"## 适用范围\n{reply.get('scope', 'unknown')}\n\n"
            f"> 来源：{entry.get('title')}（{source}），sha256={str(entry.get('sha256'))[:16]}"
        )
        bank.bank.add_card(
            name=name, body=body, card_type="insight",
            scope={"harness": cfg.lessons.harness_coord, "task": entry.get("task")},
            scope_conditions=f"task={entry.get('task')}",
        )
        ledger.record("extract", status="ok", source=source, card=name,
                      sha256=entry.get("sha256"), chars=len(text), tokens=spent)
        made.append(name)

    return {"status": "ok", "cards": made, "failed": failed, "ledger": ledger.summary()}


def ask(cfg: Config, query: str, k: int = 4, task: str | None = None,
        llm: LLMClient | None = None) -> dict[str, Any]:
    """离线优先：检索库取证；有可用模型时再综合成答案。"""
    kb = KnowledgeBase.load(kb_root(cfg))
    notes = kb.search(query, k=k, task=task, max_chars=1200)
    citations = [{"source": n.get("source"), "title": n.get("title"),
                  "chunk": n.get("chunk"), "score": n.get("score")} for n in notes]

    answer = ""
    mode = "retrieval"
    spent = 0
    if llm is not None and llm.available and notes:
        context = "\n\n".join(
            f"[{i + 1}] {n.get('title')} ({n.get('source')})\n{n.get('text')}"
            for i, n in enumerate(notes)
        )
        before = llm.stats().get("tokens", 0)
        answer = llm.chat(ASK_SYSTEM, f"问题：{query}\n\n资料：\n{context}", max_tokens=600) or ""
        spent = max(0, llm.stats().get("tokens", 0) - before)
        if answer:
            mode = "llm"
    if not answer:
        answer = _extractive(notes)

    ledger_of(cfg).record("ask", query=query, task=task, mode=mode,
                          notes=len(notes), tokens=spent)
    return {"mode": mode, "answer": answer, "citations": citations,
            "stats": kb.stats()}


def _extractive(notes: list[dict[str, Any]]) -> str:
    if not notes:
        return "检索库里没有找到相关条目。"
    parts = []
    for i, note in enumerate(notes[:2], 1):
        text = " ".join(str(note.get("text") or "").split())
        parts.append(f"[{i}] {note.get('title')}：{text[:600]}")
    return "\n\n".join(parts)


def _manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    if not path.is_file():
        return {"entries": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"entries": []}
