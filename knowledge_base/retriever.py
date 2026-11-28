"""零依赖 BM25 检索器。

设计约束：
- 比赛容器禁止联网，只读本地 corpus/*.txt；不依赖 numpy / 向量库 / 外部 embedding 服务。
- 结果必须确定性：同一 query 永远返回同样顺序（分数降序 + source id 升序）。
- 只做“证据召回”不做生成，生成交给 rnd.model。

CLI:
    python -m knowledge_base.retriever "sensor drift" --task A --k 3 --max-chars 1200
    python -m knowledge_base.retriever --stats
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_TOKEN = re.compile(r"[a-z][a-z0-9]*|[\u4e00-\u9fff]")
_STOP = frozenset(
    """a an and are as at be been by for from has have in into is it its of on or that the their
    this to was were which will with we our they these those can may not also such using used use
    based than then when where while each other more most some any all both""".split()
)


def tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN.findall(text.lower()) if tok not in _STOP]


def split_chunks(text: str, target: int = 420, hard_cap: int = 900, min_chars: int = 60) -> list[str]:
    """按空行分段并合并到 target 长度附近；单段过长则按句切分。"""
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]
    chunks: list[str] = []
    buffer: list[str] = []
    size = 0
    for para in paragraphs:
        for piece in _split_long(para, hard_cap):
            if size and size + len(piece) > target:
                chunks.append("\n".join(buffer))
                buffer, size = [], 0
            buffer.append(piece)
            size += len(piece) + 1
    if buffer:
        chunks.append("\n".join(buffer))
    return [c for c in chunks if len(c) >= min_chars]


def _split_long(text: str, hard_cap: int) -> list[str]:
    if len(text) <= hard_cap:
        return [text]
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    out: list[str] = []
    buffer = ""
    for sentence in sentences:
        if buffer and len(buffer) + len(sentence) > hard_cap:
            out.append(buffer)
            buffer = ""
        buffer = (buffer + " " + sentence).strip() if buffer else sentence
    if buffer:
        out.append(buffer)
    return out


class KnowledgeBase:
    """只读 BM25 索引。"""

    def __init__(self, entries: list[dict[str, Any]], docs: list[dict[str, Any]]):
        self.entries = entries
        self.docs = docs
        self._tfs = [Counter(d["tokens"]) for d in docs]
        self._lens = [len(d["tokens"]) for d in docs]
        self._avgdl = (sum(self._lens) / len(self._lens)) if self._lens else 0.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = max(1, len(docs))
        self._idf = {
            term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    # ---------- 构建 ----------
    @classmethod
    def load(cls, root: str | Path) -> "KnowledgeBase":
        root = Path(root)
        manifest_path = root / "manifest.json"
        entries: list[dict[str, Any]] = []
        docs: list[dict[str, Any]] = []
        if manifest_path.exists():
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                entries = list(payload.get("entries", []))
            except json.JSONDecodeError:
                entries = []
        seen: set[str] = set()
        for entry in entries:
            source_id = str(entry.get("id", ""))
            path = root / "corpus" / f"{source_id}.txt"
            if not source_id or source_id in seen or not path.exists():
                continue
            seen.add(source_id)
            text = path.read_text(encoding="utf-8", errors="replace")
            for index, chunk in enumerate(split_chunks(text)):
                tokens = tokenize(chunk)
                if len(tokens) < 8:
                    continue
                docs.append(
                    {
                        "source": source_id,
                        "task": str(entry.get("task", "")),
                        "title": str(entry.get("title", source_id)),
                        "chunk": index,
                        "text": chunk,
                        "tokens": tokens,
                    }
                )
        return cls(entries, docs)

    # ---------- 检索 ----------
    def search(
        self,
        query: str,
        k: int = 4,
        task: str | None = None,
        max_chars: int = 1500,
    ) -> list[dict[str, Any]]:
        terms = tokenize(query)
        if not terms or not self.docs:
            return []
        query_tf = Counter(terms)
        scored: list[tuple[float, str, int, dict[str, Any]]] = []
        k1, b = 1.5, 0.75
        for doc, tf, length in zip(self.docs, self._tfs, self._lens):
            score = 0.0
            for term, qtf in query_tf.items():
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + k1 * (1 - b + b * length / (self._avgdl or 1.0))
                score += idf * (freq * (k1 + 1) / denom) * qtf
            if score <= 0:
                continue
            if task:
                # 分库硬隔离：只检本线语料 + method 通用库（B/C 语料的 RUL/degradation 词汇重叠会互窜，
                # 实测 k=6 时对方线语料挤进第 4 位；软加权只是巧合干净，硬过滤才是结构保证）。
                if doc["task"] not in (task, "method"):
                    continue
                if doc["task"] == task:
                    score *= 1.25
            scored.append((score, doc["source"], doc["chunk"], doc))
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))

        picked: list[dict[str, Any]] = []
        used_chars = 0
        seen_sources: set[str] = set()
        per_note = max(200, max_chars // max(1, k))
        for score, source, _chunk, doc in scored:
            # 同一来源最多取两条，保证证据多样性
            if seen_sources and source in seen_sources and len(picked) < k:
                continue
            text = doc["text"]
            remaining = min(max_chars - used_chars, per_note)
            if remaining <= 80:
                break
            if len(text) > remaining:
                text = text[: max(0, remaining - 1)].rstrip() + "…"
            picked.append(
                {
                    "source": source,
                    "title": doc["title"],
                    "task": doc["task"],
                    "score": round(score, 4),
                    "text": text,
                }
            )
            used_chars += len(text)
            seen_sources.add(source)
            if len(picked) >= k:
                break
        return picked

    def notes(self, query: str, k: int = 3, task: str | None = None, max_chars: int = 1200) -> list[dict[str, Any]]:
        """给 LLM 决策用的紧凑证据块（不含分数，省 token）。"""
        try:
            hits = self.search(query, k=k, task=task, max_chars=max_chars)
        except Exception:
            return []
        return [{"source": h["source"], "title": h["title"], "text": h["text"]} for h in hits]

    def brief(self, query: str, k: int = 3, task: str | None = None, max_chars: int = 1200) -> str:
        hits = self.notes(query, k=k, task=task, max_chars=max_chars)
        return "\n\n".join(f"[{h['source']}] {h['title']}\n{h['text']}" for h in hits)

    def stats(self) -> dict[str, Any]:
        per_source = Counter(doc["source"] for doc in self.docs)
        return {
            "sources": len(self.entries),
            "chunks": len(self.docs),
            "chunks_per_source": dict(sorted(per_source.items())),
            "avg_tokens": round(self._avgdl, 1),
        }

    def digest(self) -> str:
        h = hashlib.sha256()
        for doc in sorted(self.docs, key=lambda d: (d["source"], d["chunk"])):
            h.update(doc["text"].encode("utf-8"))
        return "sha256:" + h.hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="本地知识库 BM25 检索")
    parser.add_argument("query", nargs="*", help="检索词")
    parser.add_argument("--corpus", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--task", default=None, help="A/B/C，给对应任务来源加权")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args(argv)

    kb = KnowledgeBase.load(args.corpus)
    if args.stats:
        print(json.dumps(kb.stats(), ensure_ascii=False, indent=2))
        print("digest:", kb.digest())
        return 0
    query = " ".join(args.query)
    if not query:
        parser.error("需要检索词，或使用 --stats")
    if args.json:
        print(json.dumps(kb.notes(query, k=args.k, task=args.task, max_chars=args.max_chars), ensure_ascii=False, indent=2))
    else:
        print(kb.brief(query, k=args.k, task=args.task, max_chars=args.max_chars))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
